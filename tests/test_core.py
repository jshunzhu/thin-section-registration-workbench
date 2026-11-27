from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
import copy
import json

import cv2
import numpy as np
import pytest

from thinreg.engine import (Cancelled, RegistrationEngine, common_region, export_group, fit_transform,
                            checked_candidate, circular_distance, manual_candidate, nudge_candidate,
                            project_points, warp_valid_mask, feature_mask)
from thinreg.model import Candidate, Project, file_hash, read_image, uid, write_png


def run_pair(project, group):
    source = group.frames[1]
    engine = RegistrationEngine(project.root / "cache")
    result = engine.register(group, [source.id], group.parameters)
    assert not result["failures"], result["failures"]
    group.add_candidates(result["candidates"])
    return source, engine, result


def test_known_transform_and_project_roundtrip(image_group):
    project, group, truth = image_group
    source, _, result = run_pair(project, group)
    candidate = group.candidate(source)
    points = np.array([[60, 60], [250, 60], [70, 200], [250, 200]])
    errors = np.linalg.norm(project_points(points, np.array(candidate.matrix)) - project_points(points, truth), axis=1)
    assert errors.max() < .7
    assert source.status == "pending" and not source.locked
    group.accept(source.id)
    project.save()
    loaded = Project.load(project.root)
    assert loaded.groups[0].frames[1].status == "accepted"
    assert loaded.groups[0].current(loaded.groups[0].candidate(loaded.groups[0].frames[1]))
    assert json.loads((project.root / "project.json").read_text("utf-8"))["groups"][0]["frames"][0]["path"].startswith("..")


def test_cache_invalidation_by_stage(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    ratio = replace(group.parameters, ratio=.80)
    engine = RegistrationEngine(project.root / "cache")
    engine.register(group, [source.id], ratio)
    assert engine.stats["features_hit"] == 2 and engine.stats["features_miss"] == 0
    assert engine.stats["matches_miss"] == 1
    threshold = replace(ratio, ransac=2.)
    engine = RegistrationEngine(project.root / "cache")
    engine.register(group, [source.id], threshold)
    assert engine.stats["matches_hit"] == 1 and engine.stats["fits_miss"] == 1
    source.ignores.append([[0, 0], [30, 0], [30, 30], [0, 30]])
    engine = RegistrationEngine(project.root / "cache")
    engine.register(group, [source.id], threshold)
    assert engine.stats["features_miss"] == 1 and engine.stats["features_hit"] == 1


def test_feature_memory_reuse_preserves_parameter_invalidation(image_group):
    project, group, _ = image_group
    source = group.frames[1]
    engine = RegistrationEngine(project.root / "cache")
    first = engine.features(source, group.parameters)
    again = engine.features(source, replace(group.parameters, max_bridge_frames=20, ratio=.8))
    assert again[0] == first[0]
    assert again[1] is first[1] and again[2] is first[2]
    assert engine.stats["features_memory_hit"] == 1
    assert engine.stats["features_hit"] == 0 and engine.stats["features_miss"] == 1
    changed = engine.features(source, replace(group.parameters, contrast=.02))
    assert changed[0] != first[0]
    assert engine.stats["features_miss"] == 2


def test_bridge_limit_change_reuses_low_level_disk_caches(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    engine = RegistrationEngine(project.root / "cache")
    parameters = replace(group.parameters, max_bridge_frames=20)
    result = engine.register(group, [source.id], parameters)
    assert not result["failures"]
    assert result["candidates"][0].parameters["max_bridge_frames"] == 20
    for stage, hits in (("features", 2), ("matches", 1), ("fits", 1)):
        assert engine.stats[stage + "_hit"] == hits
        assert engine.stats[stage + "_miss"] == 0


def test_reference_change_reuses_cached_pair(image_group):
    project, group, truth = image_group
    source, _, _ = run_pair(project, group)
    old_reference = group.reference_id
    group.set_reference(source.id)
    engine = RegistrationEngine(project.root / "cache")
    result = engine.register(group, [old_reference], group.parameters)
    assert engine.stats["features_miss"] == 0
    assert engine.stats["fits_hit"] == 1
    candidate = result["candidates"][0]
    points = np.array([[80, 80], [200, 170]])
    assert np.max(np.linalg.norm(project_points(points, np.array(candidate.matrix))
                                - project_points(points, np.linalg.inv(truth)), axis=1)) < .7


def test_integer_mask_geometry_ignores_and_black_data(image_group):
    project, group, _ = image_group
    source = group.frames[1]
    source.crop = [10, 12, 280, 220]
    matrix = np.array([[1., 0, 7], [0, 1, -3], [0, 0, 1]])
    mask = warp_valid_mask(source, matrix, group.reference)
    yy, xx = np.indices(mask.shape)
    expected = (xx-7 >= 10) & (xx-7 < 290) & (yy+3 >= 12) & (yy+3 < 232)
    assert np.array_equal(mask > 0, expected)
    original = warp_valid_mask(group.reference, np.eye(3), group.reference)
    group.reference.ignores = [[[90, 70], [130, 70], [130, 110], [90, 110]]]
    assert feature_mask(group.reference)[90, 110] == 0
    assert np.array_equal(warp_valid_mask(group.reference, np.eye(3), group.reference), original)
    assert original[90, 110] == 255 and np.all(read_image(group.reference.path)[90, 110] == 0)


def test_reference_crop_offset_and_intersection(image_group):
    project, group, _ = image_group
    group.reference.crop = [20, 30, 200, 150]
    frame = group.frames[1]
    frame.crop = [25, 35, 180, 120]
    candidate = Candidate(uid(), frame.id, group.reference_id, np.eye(3).tolist(), [frame.id, group.reference_id], {}, {},
                          {f.id: f.basis() for f in group.frames})
    group.add_candidates([candidate])
    region = common_region(group)
    assert region["size"] == (200, 150)
    expected = np.zeros((150, 200), np.uint8)
    expected[5:125, 5:185] = 255
    assert np.array_equal(region["common"], expected)
    assert region["offset"][0, 2] == -20 and region["offset"][1, 2] == -30


def test_fractional_mask_excludes_partial_interpolation_support(image_group):
    _, group, _ = image_group
    frame = group.frames[1]
    matrix = np.array([[1., 0, .5], [0, 1, .5], [0, 0, 1]])
    mask = warp_valid_mask(frame, matrix, group.reference)
    assert np.all(mask[0] == 0) and np.all(mask[:, 0] == 0)
    assert mask[1, 1] == 255


def test_export_replays_original_once_and_preserves_sources(image_group):
    project, group, _ = image_group
    hashes = {f.path: file_hash(f.path) for f in group.frames}
    source, _, _ = run_pair(project, group)
    with pytest.raises(ValueError, match="尚未接受"):
        export_group(group, project.export_root, project.root / "cache")
    group.accept(source.id)
    result = export_group(group, project.export_root, project.root / "cache")
    run = Path(result["path"])
    manifest = json.loads((run / "transforms.json").read_text("utf-8"))
    assert manifest["status"] == "complete"
    common = cv2.imdecode(np.fromfile(run / "common_mask.png", np.uint8), 0)
    intersection = np.full_like(common, 255)
    for record in manifest["frames"]:
        if not record["included"]:
            continue
        output = read_image(run / record["output_image"])
        assert not np.any(output[common == 0])
        replay = cv2.warpPerspective(read_image(record["original_path"]),
                                     np.asarray(record["matrix_original_to_output"]), tuple(manifest["output_size"]))
        replay[common == 0] = 0
        assert np.array_equal(output, replay)
        valid = cv2.imdecode(np.fromfile(run / record["valid_mask"], np.uint8), 0)
        intersection &= valid
    assert np.array_equal(intersection, common)
    assert all(file_hash(path) == value for path, value in hashes.items())
    for name, expected in manifest["files"].items():
        assert file_hash(run / name) == expected
    second = export_group(group, project.export_root, project.root / "cache")
    assert second["path"] != result["path"] and run.is_dir()


def test_manual_fit_and_independent_check_points(image_group):
    project, group, matrix = image_group
    source = group.frames[1]
    points = []
    fit_points = [[50, 50], [260, 50], [260, 200], [50, 200]]
    for point in fit_points:
        points.append({"source": point, "target": project_points([point], matrix)[0].tolist(), "kind": "fit"})
    for point in [[100, 90], [190, 170]]:
        target = (project_points([point], matrix)[0] + [8, 0]).tolist()
        points.append({"source": point, "target": target, "kind": "check"})
    candidate = manual_candidate(group, source, points, group.parameters)
    assert np.allclose(candidate.matrix, matrix, atol=1e-4)
    assert candidate.quality["check_count"] == 2
    assert candidate.quality["check_mean_error"] == pytest.approx(8, abs=1e-3)
    assert candidate.quality["inliers"] == 4


def test_manual_degenerate_points_rejected(image_group):
    _, group, _ = image_group
    points = [{"source": [i*10, i*10], "target": [i*10, i*10], "kind": "fit"} for i in range(4)]
    with pytest.raises(ValueError, match="共线"):
        manual_candidate(group, group.frames[1], points, group.parameters)
    with pytest.raises(ValueError, match="4 对"):
        manual_candidate(group, group.frames[1], points[:3], group.parameters)


def test_independent_checks_do_not_refit_sift_transform(image_group):
    project, group, truth = image_group
    source, _, _ = run_pair(project, group)
    previous = group.candidate(source)
    points = [{"source": [120, 110], "target": project_points([[120, 110]], truth)[0].tolist(), "kind": "check"}]
    checked = checked_candidate(group, source, points)
    assert checked.matrix == previous.matrix
    assert checked.quality["check_count"] == 1
    assert checked.quality["check_max_error"] < .7


def test_sift_parameter_change_reuses_preprocessing(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    engine = RegistrationEngine(project.root / "cache")
    engine.register(group, [source.id], replace(group.parameters, contrast=.02))
    assert engine.stats["features_miss"] == 2
    assert engine.stats["preprocess_hit"] == 2


def test_locked_result_and_nudge_metrics(image_group):
    project, group, _ = image_group
    source, _, result = run_pair(project, group)
    group.accept(source.id)
    previous_id = source.active_candidate
    another = copy.deepcopy(result["candidates"][0])
    another.id = uid()
    group.add_candidates([another])
    assert source.active_candidate == previous_id and source.locked
    source.locked, source.status = False, "pending"
    changed = nudge_candidate(group, source, 1, .25, .05)
    assert changed.method == "nudge"
    assert "median_error" not in changed.quality
    assert not np.allclose(changed.matrix, another.matrix)


def test_changed_source_blocks_cached_results_and_export(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    group.accept(source.id)
    image = read_image(source.path)
    image[0, 0] = 255-image[0, 0]
    write_png(source.path, image)
    problems = project.verify_sources()
    assert problems and source.status == "stale" and not source.locked
    with pytest.raises(ValueError, match="无法正式导出"):
        export_group(group, project.export_root, project.root / "cache")


def test_excluding_bridge_invalidates_dependents(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    middle = copy.deepcopy(source)
    middle.id, middle.active_candidate, middle.status, middle.locked = uid(), None, "unprocessed", False
    group.frames.append(middle)
    candidate = group.candidate(source)
    candidate.path.insert(1, middle.id)
    candidate.basis[middle.id] = middle.basis()
    group.accept(source.id)
    group.set_included(middle.id, False)
    assert source.status == "stale" and not source.locked
    assert Path(middle.path).is_file()


def test_cancel_export_never_publishes_half_result(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    group.accept(source.id)
    event = Event()
    def progress(_):
        event.set()
    with pytest.raises(Cancelled):
        export_group(group, project.export_root, project.root / "cache", event, progress)
    folders = list((Path(project.export_root) / group.name).iterdir())
    assert folders and all(p.name.startswith(".incomplete-") for p in folders)
    assert all((p / "INCOMPLETE.txt").is_file() for p in folders)


def test_source_directories_are_not_export_destinations(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    group.accept(source.id)
    for root in [Path(source.path).parent, Path(source.path).parent / "nested", Path(source.path).parent.parent]:
        with pytest.raises(ValueError, match="输出目录"):
            export_group(group, root, project.root / "cache")


def test_empty_common_region_is_blocked(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    candidate = group.candidate(source)
    candidate.matrix[0][2] = 10000
    group.accept(source.id)
    with pytest.raises(ValueError, match="公共区域为空"):
        export_group(group, project.export_root, project.root / "cache")


def test_unsupported_bit_depth_and_project_version(tmp_path):
    path = tmp_path / "16bit.png"
    write_png(path, np.zeros((30, 30, 3), np.uint16))
    with pytest.raises(ValueError, match="8 位"):
        read_image(path)
    with pytest.raises(ValueError, match="项目版本"):
        Project.from_dict({"schema_version": 200})


def test_no_features_returns_actionable_failure(image_group):
    project, group, _ = image_group
    frame = group.frames[1]
    write_png(frame.path, np.zeros((256, 320, 3), np.uint8))
    frame.sha256 = file_hash(frame.path)
    result = RegistrationEngine(project.root / "cache").register(group, [frame.id], group.parameters)
    assert not result["candidates"]
    assert "手动对应点" in result["failures"][frame.id]


def test_identical_trials_reuse_history_candidate(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    previous_id = source.active_candidate
    count = len(group.candidates)
    result = RegistrationEngine(project.root / "cache").register(group, [source.id], group.parameters)
    group.add_candidates(result["candidates"])
    assert len(group.candidates) == count
    assert source.active_candidate == previous_id


@pytest.mark.parametrize("middle_count,limit", [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (5, 5), (1, 20)])
def test_bridge_limit_and_matrix_composition(image_group, monkeypatch, middle_count, limit):
    project, group, _ = image_group
    source = group.frames[1]
    middles = [copy.deepcopy(source) for _ in range(middle_count)]
    for index, middle in enumerate(middles):
        middle.id, middle.angle = uid(), 10 * (index + 1)
    group.frames += middles
    group.parameters.auto_bridge = True
    group.parameters.max_bridge_frames = limit
    transforms = [np.array([[1., 0, 3], [0, 1, 2], [0, 0, 1]]),
                  np.array([[.99, -.02, 2], [.02, .99, 1], [0, 0, 1]]),
                  np.array([[1., 0, -1], [0, 1, 4], [0, 0, 1]])]
    transforms = (transforms * (middle_count + 1))[:middle_count + 1]
    route = [source.id, *(middle.id for middle in middles), group.reference_id]
    mapping = {pair: matrix for pair, matrix in zip(zip(route[:-1], route[1:]), transforms)}
    quality = {"matches": 100, "inliers": 100, "inlier_ratio": 1., "median_error": .1,
               "p95_error": .2, "coverage": .7, "grid_cells": 12, "score": 3.}
    def pair(a, b, parameters, variant):
        matrix = mapping.get((a.id, b.id))
        if matrix is None:
            return None
        return {"source": a.id, "target": b.id, "matrix": matrix.tolist(), "variant": variant,
                "quality": quality.copy(), "source_points": [], "target_points": []}
    engine = RegistrationEngine(project.root / "cache")
    monkeypatch.setattr(engine, "pair", pair)
    monkeypatch.setattr(engine, "make_thumbnail", lambda *args: None)
    result = engine.register(group, [source.id], group.parameters)
    if limit < middle_count:
        assert source.id in result["failures"]
        assert not result["candidates"]
        return
    assert not result["failures"]
    candidate = result["candidates"][0]
    assert candidate.path == route
    expected = np.eye(3)
    for matrix in transforms:
        expected = matrix @ expected
    assert np.allclose(candidate.matrix, expected)


def rotation_group(image_group, source_angle=180):
    """A complete 36-frame acquisition; injected edges control which steps can register."""
    project, group, _ = image_group
    reference, source = group.reference, group.frames[1]
    reference.angle, reference.sequence = 0, 0
    frames = [reference]
    for sequence in range(1, 36):
        frame = source if sequence * 10 == source_angle else copy.deepcopy(source)
        if frame is not source:
            frame.id = uid()
        frame.angle, frame.sequence = sequence * 10, sequence
        frame.active_candidate, frame.status, frame.locked = None, "unprocessed", False
        frames.append(frame)
    group.frames = frames
    group.parameters.auto_bridge = True
    return project, group, source


def injected_edge(source, target, variant):
    quality = {"matches": 100, "inliers": 100, "inlier_ratio": 1., "median_error": .1,
               "p95_error": .2, "coverage": .7, "grid_cells": 12, "score": 3.}
    return {"source": source.id, "target": target.id, "matrix": np.eye(3).tolist(),
            "variant": variant, "quality": quality, "source_points": [], "target_points": []}


@pytest.mark.parametrize("a,b,expected", [(350, 0, 10), (0, 90, 90), (0, 180, 180),
                                           (370, 0, 10), (-10, 0, 10)])
def test_acquisition_angle_distance_uses_full_rotation(a, b, expected):
    assert circular_distance(a, b) == expected


def test_increasing_bridge_limit_retries_all_acquisition_frames(image_group, monkeypatch):
    project, group, source = rotation_group(image_group)
    calls = []

    def adjacent_pair(a, b, parameters, variant):
        calls.append((a.angle, b.angle))
        # Fail promptly if a regression restores factorial path enumeration.
        assert len(calls) <= 36 * 36 * 3
        if abs(a.angle - b.angle) not in (10, 350):
            return None
        return injected_edge(a, b, variant)

    first = RegistrationEngine(project.root / "cache")
    monkeypatch.setattr(first, "pair", adjacent_pair)
    monkeypatch.setattr(first, "make_thumbnail", lambda *args: None)
    short = replace(group.parameters, max_bridge_frames=2)
    result = first.register(group, [source.id], short)
    assert not result["candidates"] and source.id in result["failures"]

    calls.clear()
    second = RegistrationEngine(project.root / "cache")
    monkeypatch.setattr(second, "pair", adjacent_pair)
    monkeypatch.setattr(second, "make_thumbnail", lambda *args: None)
    long = replace(short, max_bridge_frames=17)
    result = second.register(group, [source.id], long)
    assert not result["failures"]
    assert result["candidates"]
    for candidate in result["candidates"]:
        assert candidate.parameters["max_bridge_frames"] == 17
        assert len(candidate.path) - 2 == 17
        assert len(set(candidate.path)) == len(candidate.path)
        assert all(abs(group.frame(a).angle - group.frame(b).angle) in (10, 350)
                   for a, b in zip(candidate.path[:-1], candidate.path[1:]))
    group.add_candidates(result["candidates"])
    assert group.candidate(source).parameters["max_bridge_frames"] == 17


def test_dense_bridge_graph_bounds_pair_work_and_final_image_warps(image_group, monkeypatch):
    project, group, source = rotation_group(image_group)
    engine = RegistrationEngine(project.root / "cache")
    calls, candidates = [], []
    original_candidate = engine._candidate

    def dense_pair(a, b, parameters, variant):
        calls.append((a.id, b.id, variant))
        assert len(calls) <= 36 * 36 * 3
        return injected_edge(a, b, variant)

    def final_candidate(*args):
        candidates.append(args[1])
        assert len(candidates) <= 13  # Direct plus a small final shortlist, never all routes.
        return original_candidate(*args)

    monkeypatch.setattr(engine, "pair", dense_pair)
    monkeypatch.setattr(engine, "_candidate", final_candidate)
    monkeypatch.setattr(engine, "make_thumbnail", lambda *args: None)
    parameters = replace(group.parameters, max_bridge_frames=2147483647)
    result = engine.register(group, [source.id], parameters)
    assert not result["failures"]
    assert 1 <= len(result["candidates"]) <= 4
    assert all(len(candidate.path) <= len(group.frames) for candidate in result["candidates"])
    assert len(candidates) <= 13


def test_bridge_search_prefers_near_angles_and_expands_when_needed(image_group, monkeypatch):
    project, group, source = rotation_group(image_group)
    engine = RegistrationEngine(project.root / "cache")
    calls = []
    middle = next(frame for frame in group.frames if frame.angle == 90)
    allowed = {frozenset((source.id, middle.id)), frozenset((middle.id, group.reference_id))}

    def sparse_pair(a, b, parameters, variant):
        calls.append((a.id, b.id))
        assert len(calls) <= 36 * 36 * 3
        if frozenset((a.id, b.id)) not in allowed:
            return None
        return injected_edge(a, b, variant)

    monkeypatch.setattr(engine, "pair", sparse_pair)
    monkeypatch.setattr(engine, "make_thumbnail", lambda *args: None)
    result = engine.register(group, [source.id], replace(group.parameters, max_bridge_frames=1))
    assert not result["failures"]
    assert any(candidate.path == [source.id, middle.id, group.reference_id]
               for candidate in result["candidates"])
    # The direct reference check is separate; acquisition neighbors precede the 90-degree fallback.
    source_attempts = [group.frame(b if a == source.id else a).angle for a, b in calls
                       if source.id in (a, b) and group.reference_id not in (a, b)]
    assert source_attempts.index(170) < source_attempts.index(90)
    assert source_attempts.index(190) < source_attempts.index(90)


def test_invalid_composed_local_route_uses_wider_angle_fallback(image_group, monkeypatch):
    project, group, source = rotation_group(image_group)
    engine = RegistrationEngine(project.root / "cache")
    nearby = next(frame for frame in group.frames if frame.angle == 170)
    fallback = next(frame for frame in group.frames if frame.angle == 90)
    local_pairs = {(source.id, nearby.id), (nearby.id, group.reference_id)}
    wider_pairs = {(source.id, fallback.id), (fallback.id, group.reference_id)}

    def pair(a, b, parameters, variant):
        if (a.id, b.id) not in local_pairs | wider_pairs:
            return None
        edge = injected_edge(a, b, variant)
        if (a.id, b.id) in local_pairs:
            # Each edge passes the 100x-area check; their composition exceeds it.
            edge["matrix"] = np.diag([4., 4., 1.]).tolist()
        return edge

    monkeypatch.setattr(engine, "pair", pair)
    monkeypatch.setattr(engine, "make_thumbnail", lambda *args: None)
    result = engine.register(group, [source.id], replace(group.parameters, max_bridge_frames=1))
    assert not result["failures"]
    assert any(candidate.path == [source.id, fallback.id, group.reference_id]
               for candidate in result["candidates"])
    assert all(nearby.id not in candidate.path for candidate in result["candidates"])


def test_bridge_search_cancellation_interrupts_cached_edge_work(image_group, monkeypatch):
    project, group, source = rotation_group(image_group)
    cancel = Event()
    engine = RegistrationEngine(project.root / "cache", cancel)
    count = 0

    def pair(a, b, parameters, variant):
        nonlocal count
        count += 1
        if count == 6:
            cancel.set()
        return injected_edge(a, b, variant)

    monkeypatch.setattr(engine, "pair", pair)
    monkeypatch.setattr(engine, "make_thumbnail", lambda *args: None)
    with pytest.raises(Cancelled):
        engine.register(group, [source.id], replace(group.parameters, max_bridge_frames=20))
    assert count <= 8


def test_missing_source_is_flagged_on_reopen(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    group.accept(source.id)
    project.save()
    Path(source.path).unlink()
    loaded = Project.load(project.root)
    frame = loaded.groups[0].frames[1]
    assert frame.source_error and frame.status == "stale" and not frame.locked


@pytest.mark.parametrize("model,matrix", [
    ("similarity", [[1.02, -.03, 8], [.03, 1.02, -4], [0, 0, 1]]),
    ("affine", [[1.03, -.04, 8], [.01, .98, -4], [0, 0, 1]]),
    ("homography", [[1.02, -.03, 8], [.01, .99, -4], [.0001, -.0002, 1]]),
])
def test_geometry_models_recover_known_landmarks(model, matrix):
    source = np.array([[x, y] for x in (30, 130, 240) for y in (30, 110, 210)], np.float32)
    truth = np.asarray(matrix, np.float64)
    target = project_points(source, truth)
    estimated, inliers = fit_transform(source, target, model, 1.)
    assert inliers.all()
    assert np.linalg.norm(project_points(source, estimated)-target, axis=1).max() < .001


def test_enhancement_candidates_keep_original_rgb_export(image_group):
    project, group, _ = image_group
    group.parameters.auto_enhance = True
    source, _, result = run_pair(project, group)
    assert len(result["candidates"]) == 3
    variants = {candidate.edges[0]["variant"] for candidate in result["candidates"]}
    assert variants == {"configured", "gamma", "clahe"}
    gamma_candidate = next(c for c in group.candidates if c.edges[0]["variant"] == "gamma")
    source.active_candidate = gamma_candidate.id
    group.accept(source.id)
    result = export_group(group, project.export_root, project.root / "cache")
    directory = Path(result["path"])
    manifest = json.loads((directory / "transforms.json").read_text("utf-8"))
    record = next(r for r in manifest["frames"] if r["id"] == source.id)
    output = read_image(directory / record["output_image"])
    common = cv2.imdecode(np.fromfile(directory / "common_mask.png", np.uint8), 0)
    original = cv2.warpPerspective(read_image(source.path), np.asarray(record["matrix_original_to_output"]), tuple(manifest["output_size"]))
    original[common == 0] = 0
    assert np.array_equal(output, original)


def test_new_project_ids_do_not_change_pair_matching_direction(image_group):
    project, group, _ = image_group
    source, _, _ = run_pair(project, group)
    original_matrix = group.candidate(source).matrix
    clone = Project("independent import")
    clone.import_files([f.path for f in group.frames])
    clone.save(project.root.parent / "independent.irproj")
    clone_group = clone.groups[0]
    clone_group.parameters.auto_bridge = False
    clone_source, _, _ = run_pair(clone, clone_group)
    assert clone_source.id != source.id
    assert np.array_equal(clone_group.candidate(clone_source).matrix, original_matrix)

from dataclasses import asdict
from threading import Event
import copy

import cv2
import numpy as np
import pytest

from thinreg.engine import Cancelled, RegistrationEngine, export_group, project_points, nudge_candidate
from thinreg.model import Candidate, Frame, Group, Parameters, Project, file_hash, read_image, uid, write_png
from thinreg.smart import (SmartOptions, SmartRegistrationEngine, _simplex, smart_mask,
                           structural_patches, transform_difference)


@pytest.fixture
def cross_modal(tmp_path):
    rng = np.random.default_rng(91)
    source = rng.integers(20, 190, (512, 640, 3), dtype=np.uint8)
    source = cv2.GaussianBlur(source, (5, 5), 1.3)
    for _ in range(220):
        x, y = rng.integers([8, 8], [632, 504])
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(source, (int(x), int(y)), int(rng.integers(3, 15)), color, -1)
    matrix = cv2.getRotationMatrix2D((320, 256), .19, 1.002)
    matrix[:, 2] += [-5.3, 4.7]
    matrix = np.vstack((matrix, [0, 0, 1]))
    lut = np.round((np.arange(256)/255.)**.7*255).astype(np.uint8)
    target = cv2.warpPerspective(cv2.LUT(255-source, lut), matrix, (640, 512))
    project = Project("smart synthetic", export_root=str(tmp_path/"Registered"))
    origin = tmp_path/"Origin"
    origin.mkdir()
    for name, image in (("sample_1.png", source), ("sample_2.png", target)):
        write_png(origin/name, image)
    count, errors = project.import_files([str(origin/f"sample_{n}.png") for n in (1, 2)], 2, 0, 15)
    assert count == 2 and not errors
    group = project.groups[0]
    group.frames[0].angle = 0
    group.set_reference(next(f.id for f in group.frames if f.sequence == 2))
    project.save(tmp_path/"test.irproj")
    return project, group, source, target, matrix


def test_polarity_invariant_structure_and_export(cross_modal):
    project, group, source, target, truth = cross_modal
    frame = next(f for f in group.frames if f.sequence == 1)
    before = {f.path: file_hash(f.path) for f in group.frames}
    candidate, reason = SmartRegistrationEngine(project.root/"cache")._structural(
        group, frame, group.parameters, SmartOptions(ignore_annotation=False), np.eye(3))
    assert candidate is not None, reason
    assert transform_difference(truth, np.array(candidate.matrix), source.shape) < 1.0
    assert candidate.quality["structural_consistency"]["heldout_patch_p95_px"] < 1.5
    assert "check_mean_error" not in candidate.quality  # Image-derived checks are not independent truth.
    group.add_candidates([candidate])
    assert frame.status == "pending" and not frame.locked
    nudged = nudge_candidate(group, frame, 1, -1, 0)
    assert "structural_consistency" not in nudged.quality
    assert "smart_stage" not in nudged.quality
    group.accept(frame.id)
    result = export_group(group, project.export_root, project.root/"cache")
    assert result["frames"] == 2
    assert all(file_hash(p) == h for p, h in before.items())
    project.save()
    reloaded = Project.load(project.root)
    assert reloaded.groups[0].candidate(reloaded.groups[0].frames[0]).method == "smart_structure"


def test_masks_and_no_structure(cross_modal):
    _, group, source, target, _ = cross_modal
    frame = group.frames[0]
    frame.crop = [80, 60, 440, 360]
    frame.ignores = [[[200, 100], [300, 100], [300, 200], [200, 200]]]
    mask = smart_mask(frame, SmartOptions())
    assert not np.any(mask[:60]) and not np.any(mask[:, :80])
    assert not np.any(mask[100:201, 200:301])
    assert structural_patches(source, target, np.zeros(mask.shape, np.uint8), mask, 64, 40, lambda: None) is None
    flat = np.full_like(source, 120)
    assert structural_patches(flat, flat, mask, mask, 64, 40, lambda: None) is None


def test_cancellation_inside_structural_loop(cross_modal):
    _, group, source, target, _ = cross_modal
    calls = 0
    def checkpoint():
        nonlocal calls
        calls += 1
        if calls > 4:
            raise Cancelled()
    mask = np.full(source.shape[:2], 255, np.uint8)
    with pytest.raises(Cancelled):
        structural_patches(source, target, mask, mask, 64, 40, checkpoint)
    calls = 0
    with pytest.raises(Cancelled):
        _simplex(lambda x: float(np.sum((x-[1, 2, 3, 1])**2)), np.zeros(4), checkpoint)


def test_smart_settings_compatibility_and_validation(image_group):
    project, group, _ = image_group
    legacy = project.to_dict()
    for raw in legacy["groups"]: raw.pop("smart_options", None)
    assert Project.from_dict(legacy).groups[0].smart_options == {}
    group.smart_options = asdict(SmartOptions(75, False))
    project.save()
    assert Project.load(project.root).groups[0].smart_options == group.smart_options
    with pytest.raises(ValueError): SmartOptions(0).validate()


def test_corroborating_frame_invalidation(image_group):
    _, group, _ = image_group
    frame = group.frames[1]
    helper = copy.deepcopy(frame); helper.id = uid()
    group.frames.append(helper)
    candidate = Candidate(uid(), frame.id, group.reference_id, np.eye(3).tolist(),
        [frame.id, group.reference_id], {}, {"score": 1},
        {f.id: f.basis() for f in group.frames}, method="smart_structure")
    group.add_candidates([candidate]); group.accept(frame.id)
    group.set_included(helper.id, False, "excluded helper")
    assert frame.status == "stale" and not frame.locked


def test_smart_public_api_and_locked_frames(image_group):
    project, group, truth = image_group
    frame = group.frames[1]
    engine = SmartRegistrationEngine(project.root/"cache")
    result = engine.register_smart(group, [frame.id, group.reference_id], group.parameters)
    assert result["recommendations"].get(frame.id)
    assert group.candidate(frame) is None  # Background snapshots never mutate the live group.
    mapping = group.add_candidates(result["candidates"])
    selected = mapping.get(result["recommendations"][frame.id], result["recommendations"][frame.id])
    frame.active_candidate = selected
    assert transform_difference(truth, np.array(group.candidate(frame).matrix), (frame.height, frame.width)) < 1
    group.accept(frame.id)
    again = engine.register_smart(group, [frame.id], group.parameters)
    assert not again["candidates"] and not again["recommendations"]

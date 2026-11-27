from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Callable
import copy
import csv
import io
import json
import math
import os
import re

import cv2
import numpy as np

from .model import Candidate, Frame, Group, Parameters, digest, file_hash, now, read_image, uid, write_png


class Cancelled(Exception):
    pass


def project_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), np.asarray(matrix, np.float64)).reshape(-1, 2)


def compose_edges(edges: list[dict]) -> np.ndarray:
    matrix = np.eye(3)
    for edge in edges:
        matrix = np.asarray(edge["matrix"]) @ matrix
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("组合变换退化或不可归一化")
    return matrix / matrix[2, 2]


def crop_mask(frame: Frame) -> np.ndarray:
    mask = np.zeros((frame.height, frame.width), np.float32)
    x, y, w, h = frame.roi()
    mask[y:y+h, x:x+w] = 1
    return mask


def feature_mask(frame: Frame) -> np.ndarray:
    mask = (crop_mask(frame) * 255).astype(np.uint8)
    for polygon in frame.ignores:
        if len(polygon) >= 3:
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 0)
    return mask


def preprocess_image(image: np.ndarray, frame: Frame, variant: str = "configured") -> np.ndarray:
    mode = frame.enhancement if variant == "configured" else variant
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "gamma":
        lut = np.round((np.arange(256) / 255.) ** frame.gamma * 255).astype(np.uint8)
        return cv2.LUT(gray, lut)
    if mode == "clahe":
        return cv2.createCLAHE(clipLimit=frame.clahe_clip, tileGridSize=(8, 8)).apply(gray)
    if mode != "gray":
        raise ValueError("未知增强方式")
    return gray


def output_geometry(reference: Frame) -> tuple[np.ndarray, tuple[int, int]]:
    x, y, w, h = reference.roi()
    return np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]]), (w, h)


def warp_valid_mask(frame: Frame, matrix: np.ndarray, reference: Frame) -> np.ndarray:
    offset, size = output_geometry(reference)
    support = cv2.warpPerspective(crop_mask(frame), offset @ matrix, size,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Exactly the same interpolation support as image sampling, including source ROI boundaries.
    return (support >= 1.0 - 1e-6).astype(np.uint8) * 255


def warp_image(image: np.ndarray, matrix: np.ndarray, reference: Frame) -> np.ndarray:
    offset, size = output_geometry(reference)
    return cv2.warpPerspective(image, offset @ matrix, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def spatial_coverage(points: np.ndarray, frame: Frame) -> float:
    if len(points) < 3:
        return 0.
    _, _, w, h = frame.roi()
    return min(1., float(cv2.contourArea(cv2.convexHull(np.float32(points)))) / (w * h))


def validate_matrix(matrix: np.ndarray, frame: Frame) -> None:
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        raise ValueError("几何变换退化或不可逆")
    x, y, w, h = frame.roi()
    corners = np.array([[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1]], np.float64)
    denominators = (np.column_stack([corners, np.ones(4)]) @ matrix[2])
    if np.min(denominators) * np.max(denominators) <= 0:
        raise ValueError("透视变换穿过无穷远平面")
    mapped = project_points(corners, matrix)
    if not np.isfinite(mapped).all() or np.max(np.abs(mapped)) > 1e8:
        raise ValueError("变换后坐标异常")
    signed = float(cv2.contourArea(mapped.astype(np.float32), oriented=True))
    if signed <= 1 or signed > w * h * 100:
        raise ValueError("变换存在镜像、极端缩放或退化")


def fit_transform(source: np.ndarray, target: np.ndarray, model: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    source, target = np.float32(source), np.float32(target)
    minimum = 4 if model == "homography" else 3
    if len(source) < minimum or len(source) != len(target):
        raise ValueError(f"对应点不足，{model} 至少需要 {minimum} 对")
    if spatial_rank(source) < 2 or spatial_rank(target) < 2:
        raise ValueError("对应点过于集中或共线，请在图像不同位置选点")
    cv2.setRNGSeed(42)
    if model == "similarity":
        matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                     ransacReprojThreshold=threshold, maxIters=5000,
                                                     confidence=0.999, refineIters=20)
    elif model == "affine":
        matrix, inliers = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
                                              ransacReprojThreshold=threshold, maxIters=5000,
                                              confidence=0.999, refineIters=20)
    elif model == "homography":
        matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, threshold,
                                            maxIters=5000, confidence=0.999)
    else:
        raise ValueError("未知几何模型")
    if matrix is None or inliers is None:
        raise ValueError("无法估计稳定的几何变换")
    if matrix.shape == (2, 3):
        matrix = np.vstack([matrix, [0, 0, 1]])
    return matrix / matrix[2, 2], inliers.ravel().astype(bool)


def spatial_rank(points: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(points - np.mean(points, axis=0), tol=1e-3))


class RegistrationEngine:
    """Disk caches have separate feature, correspondence and fitted-transform keys."""

    def __init__(self, cache_dir: str | Path, cancel: Event | None = None,
                 progress: Callable[[str], None] | None = None):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.cancel = cancel or Event()
        self.progress = progress or (lambda message: None)
        self.stats = Counter()
        self.images: dict[str, np.ndarray] = {}
        self.pairs: dict[tuple, dict | None] = {}
        self.feature_sets: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}

    def checkpoint(self) -> None:
        if self.cancel.is_set():
            raise Cancelled("已取消；已有项目和方案均保留")

    def image(self, frame: Frame) -> np.ndarray:
        self.checkpoint()
        if frame.id not in self.images:
            if frame.source_error or file_hash(frame.path) != frame.sha256:
                raise ValueError(f"{frame.name} 原图已变化或不可用，请重新定位或重新导入")
            image = read_image(frame.path)
            if image.shape[:2] != (frame.height, frame.width):
                raise ValueError(f"{frame.name} 的图像尺寸已变化")
            self.images[frame.id] = image
        return self.images[frame.id]

    def _cached(self, stage: str, key: str) -> dict[str, np.ndarray] | None:
        path = self.cache / stage / f"{key}.npz"
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    result = {k: data[k] for k in data.files}
                self.stats[f"{stage}_hit"] += 1
                return result
            except (ValueError, OSError, EOFError):
                pass
        self.stats[f"{stage}_miss"] += 1
        return None

    def _save_cache(self, stage: str, key: str, **data) -> None:
        directory = self.cache / stage
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{key}.npz"
        temp = directory / f".{key}-{uid()}.npz"
        try:
            np.savez_compressed(temp, **data)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)

    def features(self, frame: Frame, parameters: Parameters, variant: str = "configured") -> tuple[str, np.ndarray, np.ndarray]:
        image = self.image(frame)
        mode = frame.enhancement if variant == "configured" else variant
        key = digest({"cache_version": 2, "cv": cv2.__version__, "frame": frame.basis(), "mode": mode,
                      "sift": [parameters.nfeatures, parameters.contrast, parameters.edge, parameters.sigma]})
        if key in self.feature_sets:
            self.stats["features_memory_hit"] += 1
            return self.feature_sets[key]
        data = self._cached("features", key)
        if data is None:
            self.progress(f"提取特征 · {frame.name} · {mode}")
            preprocess_key = digest({"cache_version": 1, "cv": cv2.__version__, "sha": frame.sha256,
                                     "mode": mode, "gamma": frame.gamma, "clahe": frame.clahe_clip})
            preprocessed = self._cached("preprocess", preprocess_key)
            if preprocessed is None:
                preprocessed = {"gray": preprocess_image(image, frame, variant)}
                self._save_cache("preprocess", preprocess_key, **preprocessed)
            gray = preprocessed["gray"]
            detector = cv2.SIFT_create(nfeatures=parameters.nfeatures, contrastThreshold=parameters.contrast,
                                      edgeThreshold=parameters.edge, sigma=parameters.sigma)
            kp, descriptors = detector.detectAndCompute(gray, feature_mask(frame))
            points = np.float32([k.pt for k in kp]).reshape(-1, 2)
            if descriptors is None:
                descriptors = np.empty((0, 128), np.float32)
            data = {"points": points, "descriptors": descriptors}
            self.checkpoint()
            self._save_cache("features", key, **data)
        result = key, data["points"], data["descriptors"]
        self.feature_sets[key] = result
        return result

    def pair(self, source: Frame, target: Frame, parameters: Parameters, variant: str) -> dict | None:
        self.checkpoint()
        memory_key = (source.id, target.id, source.basis(), target.basis(), digest(asdict(parameters)), variant)
        if memory_key in self.pairs:
            self.stats["pairs_memory_hit"] += 1
            return self.pairs[memory_key]
        # Canonical direction permits reuse when the reference changes.
        source_order = (source.sha256, source.basis(), source.path.casefold())
        target_order = (target.sha256, target.basis(), target.path.casefold())
        if source_order > target_order:
            edge = self.pair(target, source, parameters, variant)
            if edge is None:
                self.pairs[memory_key] = None
                return None
            edge = copy.deepcopy(edge)
            edge["source"], edge["target"] = source.id, target.id
            edge["matrix"] = np.linalg.inv(np.asarray(edge["matrix"])).tolist()
            edge["source_points"], edge["target_points"] = edge["target_points"], edge["source_points"]
            self.pairs[memory_key] = edge
            return edge
        self.stats["pair_evaluations"] += 1
        key_a, pa, da = self.features(source, parameters, variant)
        key_b, pb, db = self.features(target, parameters, variant)
        match_key = digest({"a": key_a, "b": key_b, "ratio": parameters.ratio})
        matched = self._cached("matches", match_key)
        if matched is None:
            self.progress(f"匹配 · {source.name} → {target.name}")
            good = []
            if len(da) >= 2 and len(db) >= 2:
                good = [pair[0] for pair in cv2.BFMatcher().knnMatch(da, db, k=2)
                        if len(pair) == 2 and pair[0].distance < parameters.ratio * pair[1].distance]
            matched = {"source": np.float32([pa[m.queryIdx] for m in good]).reshape(-1, 2),
                       "target": np.float32([pb[m.trainIdx] for m in good]).reshape(-1, 2)}
            self.checkpoint()
            self._save_cache("matches", match_key, **matched)
        fit_key = digest({"matches": match_key, "model": parameters.model, "ransac": parameters.ransac})
        fit = self._cached("fits", fit_key)
        if fit is None:
            try:
                if len(matched["source"]) < 8:
                    raise ValueError("有效匹配不足 8 对")
                matrix, keep = fit_transform(matched["source"], matched["target"], parameters.model, parameters.ransac)
                validate_matrix(matrix, source)
                if keep.sum() < 8 or keep.mean() < 0.15:
                    raise ValueError("几何内点不足或离群点过多")
                fit = {"matrix": matrix, "keep": keep, "ok": np.array(True)}
            except (ValueError, cv2.error):
                fit = {"ok": np.array(False)}
            self._save_cache("fits", fit_key, **fit)
        self.checkpoint()
        if not bool(fit["ok"]):
            self.pairs[memory_key] = None
            return None
        keep, matrix = fit["keep"].astype(bool), fit["matrix"]
        sp, tp = matched["source"][keep], matched["target"][keep]
        coverage = min(spatial_coverage(sp, source), spatial_coverage(tp, target))
        if coverage < 0.015:
            self.pairs[memory_key] = None
            return None
        errors = np.linalg.norm(project_points(sp, matrix) - tp, axis=1)
        counts, _ = np.histogramdd(sp, bins=(4, 4), range=((0, source.width), (0, source.height)))
        quality = {"matches": len(keep), "inliers": int(keep.sum()), "inlier_ratio": float(keep.mean()),
                   "median_error": float(np.median(errors)), "p95_error": float(np.percentile(errors, 95)),
                   "coverage": coverage, "grid_cells": int((counts > 0).sum())}
        quality["score"] = quality_score(quality)
        indices = np.linspace(0, len(sp)-1, min(200, len(sp)), dtype=int)
        edge = {"source": source.id, "target": target.id, "matrix": matrix.tolist(), "variant": variant,
                "quality": quality, "source_points": sp[indices].tolist(), "target_points": tp[indices].tolist()}
        self.pairs[memory_key] = edge
        return edge

    def _candidate(self, group: Group, path: list[str], edges: list[dict], parameters: Parameters) -> Candidate:
        matrix = compose_edges(edges)
        validate_matrix(matrix, group.frame(path[0]))
        quality = path_quality(edges)
        quality["cross_validation"] = "缺少独立路径验证"
        mask = warp_valid_mask(group.frame(path[0]), matrix, group.reference)
        quality["valid_coverage"] = float((mask > 0).mean())
        quality["warnings"] = quality_warnings(quality, matrix)
        return Candidate(uid(), path[0], group.reference_id, matrix.tolist(), path, asdict(parameters), quality,
                         {fid: group.frame(fid).basis() for fid in path}, edges)

    def _bridge_routes(self, source: Frame, reference: Frame, available: list[Frame], limit: int,
                       best_edge: Callable[[Frame, Frame], dict | None]) -> list[tuple[list[str], list[dict]]]:
        """Bounded graph search: nearest angles first, at most three states per node/depth.

        All frames remain eligible regardless of the hop limit. Only the final
        shortlist is warped; increasing the limit never enumerates permutations.
        This is a bounded search, not a guarantee of the globally best simple path.
        """
        mids = [f for f in available if f.id not in {source.id, reference.id}]
        limit = min(limit, len(mids))
        if not limit:
            return []
        neighbors = {a.id: sorted((b for b in mids if b.id != a.id),
                                 key=lambda b: (circular_distance(a.angle, b.angle), b.sequence, b.id))
                     for a in [source, *mids]}
        # A small local graph normally suffices for a rotation series. If no
        # indirect route succeeds, allow wider jumps, still with bounded states.
        for width in dict.fromkeys((min(4, len(mids)), len(mids))):
            self.checkpoint()
            frontier = [([source], [], 0., math.inf)]
            completed = []
            for depth in range(limit + 1):
                self.checkpoint()
                self.progress(f"中间帧搜索 · {source.name} · {depth}/{limit} 张 · "
                              + ("邻近角度优先" if width <= 4 else "扩大备用配对"))
                next_states = {}
                for nodes, edges, distance, score in frontier:
                    self.checkpoint()
                    # Adding edges cannot improve the bottleneck metrics and
                    # incurs another 0.88 hop penalty. This is an upper bound,
                    # so paths that cannot enter the shortlist can stop early.
                    if len(completed) == 12 and score * .88 < completed[-1][0] * (1 - 1e-12):
                        self.stats["bridge_states_pruned"] += 1
                        continue
                    last = nodes[-1]
                    if edges:
                        final = best_edge(last, reference)
                        if final is not None:
                            route_edges = [*edges, final]
                            try:
                                validate_matrix(compose_edges(route_edges), source)
                            except ValueError:
                                pass
                            else:
                                final_score = path_quality(route_edges)["score"]
                                completed.append((final_score, distance + circular_distance(last.angle, reference.angle),
                                                  [f.id for f in nodes] + [reference.id], route_edges))
                                completed.sort(key=lambda item: (-item[0], item[1], item[2]))
                                del completed[12:]
                    if depth == limit:
                        continue
                    visited = {node.id for node in nodes}
                    for neighbor in neighbors[last.id][:width]:
                        self.checkpoint()
                        if neighbor.id in visited:
                            continue
                        edge = best_edge(last, neighbor)
                        if edge is None:
                            continue
                        extended = [*edges, edge]
                        state = ([*nodes, neighbor], extended,
                                 distance + circular_distance(last.angle, neighbor.angle),
                                 path_quality(extended)["score"])
                        self.stats["bridge_states"] += 1
                        bucket = next_states.setdefault(neighbor.id, [])
                        bucket.append(state)
                        bucket.sort(key=lambda item: (-item[3], item[2],
                                                      [node.id for node in item[0]]))
                        del bucket[3:]
                frontier = [state for bucket in next_states.values() for state in bucket]
                if not frontier:
                    break
            if completed:
                self.stats["bridge_routes_shortlisted"] += len(completed)
                return [(path, edges) for _, _, path, edges in completed]
        return []

    def register(self, group: Group, targets: list[str], parameters: Parameters,
                 forced_bridge: str | None = None) -> dict:
        parameters.validate()
        candidates, failures = [], {}
        available = [f for f in group.frames if f.included and not f.source_error]
        reference = group.reference
        self.image(reference)
        variants = ["configured"]
        if parameters.auto_enhance:
            variants += [mode for mode in ("gray", "gamma", "clahe")
                         if not all(frame.enhancement == mode for frame in available)]
        # A per-frame configured enhancement remains the starting option.
        best_edges = {}
        def best_edge(a: Frame, b: Frame) -> dict | None:
            self.checkpoint()
            key = (a.id, b.id)
            if key not in best_edges:
                choices = [self.pair(a, b, parameters, variant) for variant in variants]
                best_edges[key] = max((e for e in choices if e is not None),
                                      key=lambda e: e["quality"]["score"], default=None)
            return best_edges[key]

        for index, frame_id in enumerate(targets):
            self.checkpoint()
            source = group.frame(frame_id)
            if frame_id == reference.id or not source.included or source.locked:
                continue
            self.progress(f"试配 {index+1}/{len(targets)} · {source.name}")
            found = []
            try:
                for variant in variants:
                    edge = self.pair(source, reference, parameters, variant)
                    if edge:
                        found.append(self._candidate(group, [source.id, reference.id], [edge], parameters))
                if parameters.auto_bridge or forced_bridge:
                    if forced_bridge:
                        middle = group.frame(forced_bridge)
                        if (middle.id in {source.id, reference.id} or not middle.included
                                or middle.source_error):
                            raise ValueError("指定中间帧无效")
                        edges = [best_edge(source, middle), best_edge(middle, reference)]
                        routes = [([source.id, middle.id, reference.id], edges)] if all(edges) else []
                    else:
                        routes = self._bridge_routes(source, reference, available,
                                                     parameters.max_bridge_frames, best_edge)
                    indirect = []
                    for path, edges in routes:
                        self.checkpoint()
                        try:
                            indirect.append(self._candidate(group, path, edges, parameters))
                            if len(indirect) == 3:
                                break
                        except ValueError:
                            continue
                    found += sorted(indirect, key=lambda c: c.quality["score"], reverse=True)[:3]
                if not found:
                    failures[frame_id] = "无法建立稳定匹配；尝试排除比例尺、增强弱纹理、指定中间帧或手动对应点"
                for candidate in found:
                    others = [c for c in found if c.path != candidate.path]
                    if others:
                        edges_used = {frozenset(pair) for pair in zip(candidate.path[:-1], candidate.path[1:])}
                        disjoint = [other for other in others if not edges_used.intersection(
                            {frozenset(pair) for pair in zip(other.path[:-1], other.path[1:])})]
                        alternatives = disjoint or others
                        x, y, w, h = source.roi()
                        points = np.array([[x+u*(w-1), y+v*(h-1)] for u in (0, .5, 1) for v in (0, .5, 1)])
                        errors = [np.linalg.norm(project_points(points, np.array(candidate.matrix))
                                                 - project_points(points, np.array(other.matrix)), axis=1)
                                  for other in alternatives]
                        best = min(errors, key=lambda e: np.percentile(e, 95))
                        candidate.quality["path_disagreement_p95"] = float(np.percentile(best, 95))
                        candidate.quality["path_validation_independent"] = bool(disjoint)
                        label = "独立路径" if disjoint else "替代路径（有共享配对）"
                        candidate.quality["cross_validation"] = label + ("相符（≤2 px）" if np.percentile(best, 95) <= 2 else "存在分歧，请重点检查")
                        if np.percentile(best, 95) > 2:
                            candidate.quality["warnings"].append("独立路径分歧超过 2 px")
                    self.make_thumbnail(group, candidate)
                candidates.extend(found)
            except (ValueError, OSError, cv2.error) as exc:
                failures[frame_id] = str(exc)
        return {"candidates": candidates, "failures": failures, "cache_stats": dict(self.stats)}

    def make_thumbnail(self, group: Group, candidate: Candidate) -> None:
        self.checkpoint()
        warped = warp_image(self.image(group.frame(candidate.frame_id)), np.asarray(candidate.matrix), group.reference)
        x, y, w, h = group.reference.roi()
        reference = self.image(group.reference)[y:y+h, x:x+w]
        preview = cv2.addWeighted(warped, .5, reference, .5, 0)
        scale = min(160 / w, 100 / h)
        preview = cv2.resize(preview, (max(1, round(w*scale)), max(1, round(h*scale))))
        path = self.cache / "thumbnails" / f"{candidate.id}.png"
        write_png(path, preview)
        candidate.thumbnail = str(Path("cache") / "thumbnails" / path.name)


def circular_distance(a: float, b: float) -> float:
    difference = abs(a-b) % 360
    return min(difference, 360-difference)


def path_quality(edges: list[dict]) -> dict:
    qualities = [edge["quality"] for edge in edges]
    quality = {key: min(q[key] for q in qualities)
               for key in ("inliers", "matches", "inlier_ratio", "coverage", "grid_cells")}
    quality.update({key: max(q[key] for q in qualities) for key in ("median_error", "p95_error")})
    quality["hops"] = len(edges)
    quality["score"] = quality_score(quality) * 0.88 ** (len(edges)-1)
    return quality


def quality_score(quality: dict) -> float:
    return (math.log1p(quality["inliers"]) * math.sqrt(max(0., quality["coverage"]))
            * quality["inlier_ratio"] / (1 + quality["median_error"]))


def quality_warnings(quality: dict, matrix: np.ndarray) -> list[str]:
    warnings = []
    if quality["inliers"] < 25:
        warnings.append("内点较少")
    if quality["coverage"] < .2 or quality["grid_cells"] < 6:
        warnings.append("匹配点分布较集中")
    if quality["inlier_ratio"] < .4:
        warnings.append("离群匹配较多")
    if quality["median_error"] > 1:
        warnings.append("拟合残差超过 1 px")
    scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    if not .95 <= scale <= 1.05:
        warnings.append("尺度变化超过 5%，请确认")
    return warnings


def manual_candidate(group: Group, frame: Frame, points: list[dict], parameters: Parameters,
                     cache_dir: str | Path | None = None) -> Candidate:
    fit = [p for p in points if p.get("kind", "fit") == "fit"]
    checks = [p for p in points if p.get("kind") == "check"]
    if len(fit) < 4:
        raise ValueError("请至少选取 4 对分布在不同位置的拟合点；检查点不参与拟合")
    source = np.float32([p["source"] for p in fit])
    target = np.float32([p["target"] for p in fit])
    matrix, keep = fit_transform(source, target, parameters.model, parameters.ransac)
    validate_matrix(matrix, frame)
    if keep.sum() < 4:
        raise ValueError("稳定的手动对应点不足 4 对，请检查配对")
    errors = np.linalg.norm(project_points(source[keep], matrix) - target[keep], axis=1)
    quality = {"matches": len(fit), "inliers": int(keep.sum()), "inlier_ratio": float(keep.mean()),
               "coverage": spatial_coverage(source[keep], frame), "grid_cells": 0,
               "median_error": float(np.median(errors)), "p95_error": float(np.percentile(errors, 95)),
               "hops": 1, "cross_validation": "未设置独立检查点"}
    quality["score"] = quality_score(quality)
    quality["valid_coverage"] = float((warp_valid_mask(frame, matrix, group.reference) > 0).mean())
    quality["warnings"] = quality_warnings(quality, matrix)
    if checks:
        check_errors = np.linalg.norm(project_points(np.array([p["source"] for p in checks]), matrix)
                                      - np.array([p["target"] for p in checks]), axis=1)
        quality["check_mean_error"] = float(check_errors.mean())
        quality["check_max_error"] = float(check_errors.max())
        quality["check_count"] = len(checks)
        quality["cross_validation"] = f"{len(checks)} 对独立检查点"
    candidate = Candidate(uid(), frame.id, group.reference_id, matrix.tolist(), [frame.id, group.reference_id],
                          asdict(parameters), quality, {f.id: f.basis() for f in (frame, group.reference)},
                          [{"source": frame.id, "target": group.reference_id, "matrix": matrix.tolist(),
                            "variant": "manual", "quality": quality,
                            "source_points": source.tolist(), "target_points": target.tolist()}],
                          method="manual", check_points=checks)
    if cache_dir:
        RegistrationEngine(cache_dir).make_thumbnail(group, candidate)
    return candidate


def checked_candidate(group: Group, frame: Frame, checks: list[dict]) -> Candidate:
    previous = group.candidate(frame)
    if not previous or not group.current(previous) or frame.status == "stale":
        raise ValueError("请先选择有效方案，或添加至少 4 对拟合点重新估计")
    if not checks:
        raise ValueError("请添加至少一对独立检查点")
    candidate = copy.deepcopy(previous)
    candidate.id, candidate.method, candidate.created = uid(), "checked", now()
    candidate.thumbnail = ""
    candidate.check_points = copy.deepcopy(checks)
    errors = np.linalg.norm(project_points(np.asarray([p["source"] for p in checks]), np.asarray(candidate.matrix))
                             - np.asarray([p["target"] for p in checks]), axis=1)
    candidate.quality.update({"check_count": len(checks), "check_mean_error": float(errors.mean()),
                              "check_max_error": float(errors.max()),
                              "cross_validation": f"{len(checks)} 对独立检查点（未重新拟合）"})
    return candidate


def nudge_candidate(group: Group, frame: Frame, dx: float, dy: float, angle: float) -> Candidate:
    previous = group.candidate(frame)
    if previous is None or not group.current(previous) or frame.status == "stale":
        raise ValueError("请先选择有效的方案再进行微调")
    candidate = copy.deepcopy(previous)
    candidate.id, candidate.method, candidate.thumbnail, candidate.created = uid(), "nudge", "", now()
    x, y, w, h = group.reference.roi()
    rotation = cv2.getRotationMatrix2D((x+(w-1)/2, y+(h-1)/2), angle, 1.)
    rotation[:, 2] += [dx, dy]
    candidate.matrix = (np.vstack([rotation, [0, 0, 1]]) @ np.asarray(previous.matrix)).tolist()
    validate_matrix(np.asarray(candidate.matrix), frame)
    candidate.quality = copy.deepcopy(previous.quality)
    candidate.quality.update({"cross_validation": "人工微调后需重新检查", "score": previous.quality.get("score", 0),
                              "nudge": {"dx": dx, "dy": dy, "angle": angle},
                              "post_transform": np.vstack([rotation, [0, 0, 1]]).tolist(),
                              "previous_candidate": previous.id,
                              "valid_coverage": float((warp_valid_mask(frame, np.asarray(candidate.matrix), group.reference) > 0).mean())})
    # An old fit residual or check-point error must not be presented as a measurement of the adjusted transform.
    for key in ("median_error", "p95_error", "check_mean_error", "check_max_error", "path_disagreement_p95",
                "structural_consistency", "smart_stage", "smart_status"):
        candidate.quality.pop(key, None)
    return candidate


def common_region(group: Group, require_accepted: bool = False, cancel: Event | None = None) -> dict:
    offset, size = output_geometry(group.reference)
    common = np.full((size[1], size[0]), 255, np.uint8)
    masks, matrices, problems = {}, {}, []
    included = [f for f in group.frames if f.included]
    for frame in included:
        if cancel and cancel.is_set():
            raise Cancelled()
        if frame.source_error:
            problems.append(f"{frame.name}：{frame.source_error}")
            continue
        if frame.id == group.reference_id:
            matrix = np.eye(3)
        else:
            candidate = group.candidate(frame)
            if candidate is None or not group.current(candidate) or frame.status == "stale":
                problems.append(f"{frame.name}：尚无有效方案或需要复核")
                continue
            if require_accepted and frame.status != "accepted":
                problems.append(f"{frame.name}：尚未接受")
                continue
            matrix = np.asarray(candidate.matrix, np.float64)
        validate_matrix(matrix, frame)
        mask = warp_valid_mask(frame, matrix, group.reference)
        masks[frame.id], matrices[frame.id] = mask, matrix
        common = cv2.bitwise_and(common, mask)
    if not masks:
        common[:] = 0
    if not np.any(common):
        problems.append("公共区域为空，请检查裁剪、变换方向或剔除异常帧")
    return {"common": common, "masks": masks, "matrices": matrices, "problems": problems,
            "included": len(included), "ready": len(masks), "fraction": float((common > 0).mean()),
            "size": size, "offset": offset}


def safe_component(name: str) -> str:
    result = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:100] or "group"
    if result.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]}:
        result = "_" + result
    return result


def export_group(group: Group, output_root: str | Path, cache_dir: str | Path,
                 cancel: Event | None = None, progress: Callable[[str], None] | None = None) -> dict:
    engine = RegistrationEngine(cache_dir, cancel, progress)
    region = common_region(group, require_accepted=True, cancel=engine.cancel)
    if region["problems"]:
        raise ValueError("无法正式导出：\n" + "\n".join(region["problems"]))
    root = Path(output_root).resolve()
    for frame in group.frames:
        source_dir = Path(frame.path).parent.resolve()
        if root == source_dir or root in source_dir.parents or source_dir in root.parents:
            # Exports may share a dataset parent, but cannot be placed inside an original-image directory.
            raise ValueError("输出目录不能是原图目录或其父目录，请选择独立的 Registered 目录")
    group_dir = root / safe_component(group.name)
    group_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uid()[:8]
    staging = group_dir / (".incomplete-" + run_id)
    staging.mkdir(exist_ok=False)
    (staging / "INCOMPLETE.txt").write_text("导出尚未完成；请勿作为最终数据使用。", encoding="utf-8")
    common = region["common"]
    manifest = {"schema_version": 1, "status": "incomplete", "group": group.name, "group_id": group.id,
                "run_id": run_id, "reference_id": group.reference_id, "reference_path": group.reference.path,
                "coordinate_convention": "column vectors; original source pixel (x,y) -> original reference; top-left pixel center=(0,0)",
                "output_offset_matrix": region["offset"].tolist(), "output_size": list(region["size"]),
                "common_fraction": region["fraction"], "interpolation": "OpenCV INTER_LINEAR; constant black border; full-support validity",
                "opencv_version": cv2.__version__, "frames": [], "files": {}}
    used = set()
    rows = []
    try:
        write_png(staging / "common_mask.png", common)
        for index, frame in enumerate(group.frames):
            engine.checkpoint()
            engine.progress(f"导出 {index+1}/{len(group.frames)} · {frame.name}")
            record = asdict(frame)
            record["original_path"] = frame.path
            record["included"] = frame.included
            row = {"file": frame.name, "angle_deg": frame.angle, "included": frame.included,
                   "status": frame.status, "reason": frame.exclusion_reason, "method": "reference",
                   "path": "", "inliers": "", "fit_median_px": "", "check_max_px": "", "valid_fraction": ""}
            if frame.included:
                image = engine.image(frame)
                matrix = region["matrices"][frame.id]
                result = warp_image(image, matrix, group.reference)
                result[common == 0] = 0
                stem = safe_component(Path(frame.name).stem)
                if stem.casefold() in used:
                    stem += "_" + frame.id[:8]
                used.add(stem.casefold())
                image_path = Path("images") / (stem + ".png")
                mask_path = Path("valid_masks") / (stem + ".png")
                write_png(staging / image_path, result)
                write_png(staging / mask_path, region["masks"][frame.id])
                check = read_image(staging / image_path)
                if check.shape[:2] != common.shape or np.any(check[common == 0]):
                    raise ValueError(f"{frame.name} 输出像素校验失败")
                candidate = group.candidate(frame) if frame.id != group.reference_id else None
                record.update({"matrix_original_to_reference": matrix.tolist(),
                               "matrix_original_to_output": (region["offset"] @ matrix).tolist(),
                               "output_image": image_path.as_posix(), "valid_mask": mask_path.as_posix(),
                               "candidate": asdict(candidate) if candidate else None})
                row.update({"method": candidate.method if candidate else "reference",
                            "path": " -> ".join(group.frame(fid).name for fid in candidate.path) if candidate else frame.name,
                            "inliers": candidate.quality.get("inliers", "") if candidate else "",
                            "fit_median_px": candidate.quality.get("median_error", "") if candidate else "",
                            "check_max_px": candidate.quality.get("check_max_error", "") if candidate else "",
                            "valid_fraction": float((region["masks"][frame.id] > 0).mean())})
            rows.append(row)
            manifest["frames"].append(record)
        with open(staging / "quality.csv", "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        # A source edit during export invalidates the entire run.
        for frame in group.frames:
            if frame.included and file_hash(frame.path) != frame.sha256:
                raise ValueError(f"{frame.name} 在导出过程中发生变化，导出已中止")
        engine.checkpoint()
        for path in staging.rglob("*"):
            if path.is_file() and path.name != "INCOMPLETE.txt":
                manifest["files"][path.relative_to(staging).as_posix()] = file_hash(path)
        manifest["status"] = "complete"
        (staging / "transforms.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / "INCOMPLETE.txt").unlink()
        destination = group_dir / run_id
        staging.rename(destination)
        return {"path": str(destination), "run_id": run_id, "group_id": group.id,
                "frames": region["included"], "common_fraction": region["fraction"]}
    except Exception:
        # Preserve diagnostic artifacts in a conspicuously incomplete, unpublished folder.
        (staging / "INCOMPLETE.txt").write_text("导出失败或已取消。此目录不是最终结果，请重新导出。", encoding="utf-8")
        raise

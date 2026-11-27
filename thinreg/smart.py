"""Local, staged registration with polarity-invariant structural corroboration.

All coordinates and residuals are original pixels. Diagnostic agreement is not
independent registration accuracy. This module has no dataset or SciPy dependency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import copy
import math

import cv2
import numpy as np

from .engine import (RegistrationEngine, circular_distance, feature_mask, preprocess_image,
                     project_points, quality_score, validate_matrix, warp_valid_mask)
from .model import Candidate, Frame, Group, Parameters, digest, uid


@dataclass(frozen=True)
class SmartOptions:
    search_radius: int = 40
    ignore_annotation: bool = True

    def validate(self):
        if type(self.search_radius) is not int or not 8 <= self.search_radius <= 400:
            raise ValueError("智能结构搜索范围应为 8–400 个原图像素")


def gradient_channels(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (0, 0), 1.)
    x, y = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    eta = max(float(np.percentile(cv2.magnitude(x, y), 60)), .003)
    norm = np.sqrt(x*x + y*y + eta*eta)
    x, y = x/norm, y/norm
    return np.dstack((x*x-y*y, 2*x*y, x*x+y*y)).astype(np.float32)


def smart_mask(frame, options):
    mask = feature_mask(frame)
    # Matching-only guard; respect the user's crop/ignore polygons as well.
    border = max(2, round(min(frame.width, frame.height) * 48/1024))
    mask[:border] = mask[-border:] = 0
    mask[:, :border] = mask[:, -border:] = 0
    if options.ignore_annotation:
        mask[round(frame.height*.84):, round(frame.width*.82):] = 0
    return mask


def transform_difference(a, b, shape):
    h, w = shape[:2]
    points = np.float32([[x*(w-1), y*(h-1)] for x in (0, .25, .5, .75, 1) for y in (0, .25, .5, .75, 1)])
    return float(np.percentile(np.linalg.norm(project_points(points, a)-project_points(points, b), axis=1), 95))


def _subpixel(a, b, c):
    denominator = float(a-2*b+c)
    return float(np.clip(.5*(a-c)/denominator, -.75, .75)) if denominator < -1e-8 else 0.


def structural_patches(source, target, source_mask, target_mask, patch, radius, checkpoint):
    """Forward/reverse local correlation on contrast-polarity-invariant gradients."""
    checkpoint()
    h, w = target.shape[:2]
    scale = min(.5, 640/max(h, w)) if min(h, w) >= 512 else 1.
    size = (round(w*scale), round(h*scale))
    sx, sy = size[0]/w, size[1]/h
    small_s = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    small_t = cv2.resize(target, size, interpolation=cv2.INTER_AREA)
    sd, td = gradient_channels(small_s), gradient_channels(small_t)
    sm = cv2.resize(source_mask, size, interpolation=cv2.INTER_NEAREST) == 255
    tm = cv2.resize(target_mask, size, interpolation=cv2.INTER_NEAREST) == 255
    patch = max(16, round(patch * min(size)/512))
    patch += patch % 2
    r = max(2, math.ceil(radius*max(sx, sy)))
    half = patch//2
    if 2*(half+r+2) >= min(size):
        return None
    matches = []
    for cy in np.linspace(half+r+2, size[1]-half-r-2, 6).astype(int):
        for cx in np.linspace(half+r+2, size[0]-half-r-2, 8).astype(int):
            checkpoint()
            x, y = cx-half, cy-half
            if not sm[y:y+patch, x:x+patch].all() or not tm[y:y+patch, x:x+patch].all():
                continue
            query = sd[y:y+patch, x:x+patch]
            region = td[y-r:y+patch+r, x-r:x+patch+r]
            response = cv2.matchTemplate(region, query, cv2.TM_CCOEFF_NORMED)
            _, peak, _, position = cv2.minMaxLoc(response)
            dx, dy = position[0]-r, position[1]-r
            if abs(dx) >= r-1 or abs(dy) >= r-1:
                continue
            px, py = position
            subx = _subpixel(response[py, px-1], response[py, px], response[py, px+1])
            suby = _subpixel(response[py-1, px], response[py, px], response[py+1, px])
            second = response.copy()
            cv2.circle(second, position, min(4, max(1, r//3)), -1, -1)
            margin = peak-float(second.max())
            if peak <= .08 or margin <= .001:
                continue
            tx, ty = x+dx, y+dy
            # The entire reverse search must also be within the usable source.
            if tx-r < 0 or ty-r < 0 or tx+patch+r > size[0] or ty+patch+r > size[1]:
                continue
            if not tm[ty:ty+patch, tx:tx+patch].all():
                continue
            if not sm[ty-r:ty+patch+r, tx-r:tx+patch+r].all():
                continue
            reverse = cv2.matchTemplate(sd[ty-r:ty+patch+r, tx-r:tx+patch+r],
                                        td[ty:ty+patch, tx:tx+patch], cv2.TM_CCOEFF_NORMED)
            _, _, _, rp = cv2.minMaxLoc(reverse)
            reverse_error = math.hypot(dx+rp[0]-r, dy+rp[1]-r)/max(sx, sy)
            if reverse_error > 6:
                continue
            # OpenCV resize maps pixel centres: original=(proxy+.5)/scale-.5.
            a = [(cx+.5)/sx-.5, (cy+.5)/sy-.5]
            b = [(cx+dx+subx+.5)/sx-.5, (cy+dy+suby+.5)/sy-.5]
            matches.append((a, b, float(peak), float(margin)))
    if len(matches) < 6:
        return None
    a = np.float32([m[0] for m in matches]); b = np.float32([m[1] for m in matches])
    cv2.setRNGSeed(42)
    matrix, keep = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.,
                                             maxIters=20000, confidence=.999, refineIters=30)
    if matrix is None or keep is None:
        return None
    keep = keep.ravel().astype(bool)
    if keep.sum() < 6:
        return None
    return {"matrix": np.vstack((matrix, [0, 0, 1])), "source": a[keep], "target": b[keep],
            "matches": len(a), "count": int(keep.sum()), "patch_work_px": patch,
            "proxy_size": list(size), "scale": [sx, sy]}


def _simplex(function, initial, checkpoint, max_iterations=800):
    """Bounded-cost Nelder–Mead; keep numerical optimization self-contained."""
    points = np.tile(initial, (5, 1))
    points[1:] += np.diag([.08, .5, .5, .001])
    values = np.array([function(p) for p in points])
    for _ in range(max_iterations):
        checkpoint()
        order = np.argsort(values); points, values = points[order], values[order]
        if np.max(np.abs(points[1:]-points[0])) < 1e-5 and np.max(np.abs(values[1:]-values[0])) < 1e-9:
            break
        center = points[:-1].mean(axis=0)
        reflected = center+(center-points[-1]); fr = function(reflected)
        if fr < values[0]:
            expanded = center+2*(reflected-center); fe = function(expanded)
            points[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            points[-1], values[-1] = reflected, fr
        else:
            outside = fr < values[-1]
            contracted = center+.5*((reflected if outside else points[-1])-center)
            fc = function(contracted)
            if fc < (fr if outside else values[-1]):
                points[-1], values[-1] = contracted, fc
            else:
                points[1:] = points[0]+.5*(points[1:]-points[0])
                values[1:] = [function(p) for p in points[1:]]
    return points[np.argmin(values)], float(np.min(values))


def _similarity(p, shape):
    h, w = shape[:2]
    m = cv2.getRotationMatrix2D((w/2, h/2), p[0], p[3]); m[:, 2] += p[1:3]
    return np.vstack((m, [0, 0, 1]))


def _parameters(matrix, shape):
    h, w = shape[:2]
    center = np.array([[w/2, h/2]], np.float64)
    shift = (project_points(center, matrix)-center)[0]
    return np.array([-math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])), *shift,
                     math.hypot(matrix[0, 0], matrix[1, 0])])


def regional_information(source, target, initial, source_mask, target_mask, checkpoint):
    h, w = target.shape[:2]
    factor = min(.5, 640/max(h, w)); size = (round(w*factor), round(h*factor))
    factor_x, factor_y = size[0]/w, size[1]/h
    if abs(factor_x-factor_y) > .002:
        return {"passed": False, "reason": "互信息副本尺寸比例不一致"}
    s = cv2.resize(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), size).astype(np.float32)/255
    t = cv2.resize(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), size).astype(np.float32)/255
    s, t = cv2.GaussianBlur(s, (0, 0), .7), cv2.GaussianBlur(t, (0, 0), .7)
    sm = cv2.resize(source_mask, size, interpolation=cv2.INTER_NEAREST) == 255
    tm = cv2.resize(target_mask, size, interpolation=cv2.INTER_NEAREST) == 255
    mask = sm & tm
    # Conservative margin so sampled source pixels remain usable during refinement.
    mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    yy, xx = np.indices(mask.shape)
    mask &= (xx % 2 == 0) & (yy % 2 == 0)
    seed = _parameters(initial, target.shape) * [1, factor_x, factor_y, 1]
    reports = []
    for region in ("all", "left", "right"):
        selected = mask.copy()
        if region == "left": selected &= xx < size[0]/2
        if region == "right": selected &= xx >= size[0]/2
        y, x = np.where(selected)
        if len(x) < 500:
            return {"passed": False, "reason": "有效区域不足以分别检查左右分区"}
        tb = t[y, x]*31; ti = tb.astype(int); tf = tb-ti
        def cost(p):
            checkpoint()
            if abs(p[0]-seed[0]) > 2 or np.max(np.abs(p[1:3]-seed[1:3])) > 12 or not .94 < p[3] < 1.06:
                return 0.
            inverse = np.linalg.inv(_similarity(p, s.shape))
            mx = inverse[0, 0]*x+inverse[0, 1]*y+inverse[0, 2]
            my = inverse[1, 0]*x+inverse[1, 1]*y+inverse[1, 2]
            ix, iy = np.floor(mx).astype(int), np.floor(my).astype(int)
            valid = (ix >= 0) & (iy >= 0) & (ix+1 < size[0]) & (iy+1 < size[1])
            if valid.mean() < .99:
                return 0.
            ix = np.clip(ix, 0, size[0]-2); iy = np.clip(iy, 0, size[1]-2)
            if (sm[iy, ix] & sm[iy+1, ix+1]).mean() < .98:
                return 0.
            fx, fy = mx-ix, my-iy
            sb = ((1-fx)*(1-fy)*s[iy, ix] + fx*(1-fy)*s[iy, ix+1]
                  + (1-fx)*fy*s[iy+1, ix] + fx*fy*s[iy+1, ix+1])*31
            sb = np.clip(sb, 0, 31); si = sb.astype(int); sf = sb-si
            joint = np.zeros(33*33, float)
            for ds in (0, 1):
                for dt in (0, 1):
                    weights = (sf if ds else 1-sf)*(tf if dt else 1-tf)
                    joint += np.bincount((si+ds)*33+ti+dt, weights=weights, minlength=33*33)
            pxy = joint.reshape(33, 33); pxy /= pxy.sum()
            def entropy(a):
                a = a[a > 0]
                return -np.sum(a*np.log(a))
            hxy = entropy(pxy)
            return -float((entropy(pxy.sum(0))+entropy(pxy.sum(1)))/hxy) if hxy > 1e-8 else 0.
        baseline = cost([0, 0, 0, 1])
        fitted, value = _simplex(cost, seed, checkpoint)
        controls = []
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            shifted = fitted.copy(); shifted[1:3] += [dx, dy]
            control = -cost(shifted)
            if control > 0: controls.append(control)
        matrix = _similarity(fitted * [1, 1/factor_x, 1/factor_y, 1], target.shape)
        reports.append({"region": region, "matrix": matrix.tolist(), "baseline_nmi": -baseline,
                        "fit_nmi": -value, "shifted_control_nmi": controls,
                        "difference_p95_px": transform_difference(initial, matrix, target.shape)})
    return {"passed": all(r["difference_p95_px"] < 2 and
                          (r["fit_nmi"]-r["baseline_nmi"] > .001 or
                           (len(r["shifted_control_nmi"]) >= 2 and r["fit_nmi"]-max(r["shifted_control_nmi"]) > .0005))
                          for r in reports),
            "regions": reports, "bins": 32, "note": "分区互信息一致性，不是独立真值精度"}


class ProxyEngine(RegistrationEngine):
    """Scale/RootSIFT fallback; all fitted points remain in original coordinates."""
    def __init__(self, *args, options=None, rootsift=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.options = options or SmartOptions()
        self.rootsift = rootsift

    def features(self, frame, parameters, variant="configured"):
        self.checkpoint()
        key = digest({"smart_features_v": 1, "basis": frame.basis(), "cv": cv2.__version__,
                      "parameters": asdict(parameters), "variant": variant, "proxy": 1280,
                      "options": asdict(self.options), "rootsift": self.rootsift})
        if key in self.feature_sets:
            return self.feature_sets[key]
        data = self._cached("smart_features", key)
        if data is None:
            factor = min(1., 1280/max(frame.width, frame.height))
            size = (round(frame.width*factor), round(frame.height*factor))
            gray = preprocess_image(cv2.resize(self.image(frame), size, interpolation=cv2.INTER_AREA), frame, variant)
            mask = cv2.resize(smart_mask(frame, self.options), size, interpolation=cv2.INTER_NEAREST)
            detector = cv2.SIFT_create(nfeatures=parameters.nfeatures, contrastThreshold=parameters.contrast,
                                      edgeThreshold=parameters.edge, sigma=parameters.sigma)
            kp, descriptors = detector.detectAndCompute(gray, mask)
            points = np.float32([k.pt for k in kp]).reshape(-1, 2)
            points = (points+.5)*np.array([frame.width/size[0], frame.height/size[1]])-.5
            if descriptors is None: descriptors = np.empty((0, 128), np.float32)
            if self.rootsift:
                descriptors = np.sqrt(descriptors/(descriptors.sum(axis=1, keepdims=True)+1e-8)).astype(np.float32)
            data = {"points": points.astype(np.float32), "descriptors": descriptors}
            self.checkpoint(); self._save_cache("smart_features", key, **data)
        result = key, data["points"], data["descriptors"]
        self.feature_sets[key] = result
        return result


class SmartRegistrationEngine(RegistrationEngine):
    def _structural(self, group, frame, parameters, options, seed):
        reference = group.reference
        size = (reference.width, reference.height)
        source = cv2.warpPerspective(self.image(frame), seed, size)
        target = self.image(reference)
        sm = cv2.warpPerspective(smart_mask(frame, options), seed, size, flags=cv2.INTER_NEAREST)
        tm = smart_mask(reference, options)
        trials = []
        for patch in (64, 96, 128):
            self.progress(f"智能结构匹配 · {frame.name} · {patch} 级结构块")
            trial = structural_patches(source, target, sm, tm, patch, options.search_radius, self.checkpoint)
            if trial is None:
                return None, "可用的正反向结构块不足；可扩大搜索范围、调整忽略区或手动选点"
            trials.append(trial)
        a = np.vstack([trials[i]["source"] for i in (0, 2)])
        b = np.vstack([trials[i]["target"] for i in (0, 2)])
        cv2.setRNGSeed(42)
        mat, keep = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                              maxIters=20000, confidence=.999, refineIters=30)
        if mat is None or keep is None: return None, "结构变换拟合失败"
        keep = keep.ravel().astype(bool); a, b = a[keep], b[keep]
        delta = np.vstack((mat, [0, 0, 1])); final = delta @ seed
        validate_matrix(final, frame)
        p = _parameters(delta, target.shape)
        if not .94 < p[3] < 1.06 or abs(p[0]) > 6 or np.linalg.norm(p[1:3]) > options.search_radius*1.5:
            return None, "结构补救超出小位移/小旋转范围，需要更可靠的初始特征或手动对应点"
        errors = np.linalg.norm(project_points(a, delta)-b, axis=1)
        check = trials[1]
        heldout = np.linalg.norm(project_points(check["source"], delta)-check["target"], axis=1)
        multi = max(transform_difference(delta, t["matrix"], target.shape) for t in trials)
        self.progress(f"智能核验 · {frame.name} · 反向配准")
        reverse = structural_patches(target, source, tm, sm, 128, options.search_radius, self.checkpoint)
        reverse_gap = transform_difference(delta, np.linalg.inv(reverse["matrix"]), target.shape) if reverse else None
        original_a = project_points(a, np.linalg.inv(seed))
        coverage = min(cv2.contourArea(cv2.convexHull(np.float32(original_a)))/(frame.roi()[2]*frame.roi()[3]),
                       cv2.contourArea(cv2.convexHull(np.float32(b)))/(reference.roi()[2]*reference.roi()[3]))
        grid = np.histogramdd(original_a, bins=(4, 4), range=((0, frame.width), (0, frame.height)))[0]
        alternatives, basis = [], {frame.id: frame.basis(), reference.id: reference.basis()}
        # Only existing current, included results may be used; never reuse a path through this source.
        helpers = []
        for other in group.frames:
            c = group.candidate(other)
            if (other.id not in {frame.id, reference.id} and other.included and not other.source_error and c
                    and other.status != "stale" and group.current(c) and frame.id not in c.path):
                helpers.append((other, c))
        helpers.sort(key=lambda item: (circular_distance(item[0].angle, reference.angle), item[0].sequence))
        if len(helpers) > 1: helpers = [helpers[0], helpers[-1]]
        for other, c in helpers[:2]:
            self.checkpoint(); self.progress(f"智能核验 · {frame.name} · 借助 {other.name}")
            matrix = np.asarray(c.matrix)
            aligned = cv2.warpPerspective(self.image(other), matrix, size)
            mask = cv2.warpPerspective(smart_mask(other, options), matrix, size, flags=cv2.INTER_NEAREST)
            alternative = structural_patches(source, aligned, sm, mask, 96, options.search_radius, self.checkpoint)
            if alternative:
                gap = transform_difference(delta, alternative["matrix"], target.shape)
                alternatives.append({"frame_id": other.id, "candidate_id": c.id, "basis": c.basis,
                                     "matrix": c.matrix, "difference_p95_px": gap})
                basis.update(c.basis)
        metrics = {"training_patch_count": len(a), "heldout_patch_count": len(heldout),
                   "heldout_patch_p95_px": float(np.percentile(heldout, 95)),
                   "multiscale_difference_p95_px": multi, "reverse_difference_p95_px": reverse_gap,
                   "coverage": float(coverage), "grid_cells": int((grid > 0).sum()),
                   "alternate_xpl": alternatives}
        consistent = (len(heldout) >= 6 and metrics["heldout_patch_p95_px"] < 3 and multi < 2.5
                      and reverse_gap is not None and reverse_gap < 2.5)
        if alternatives: consistent &= min(c["difference_p95_px"] for c in alternatives) < 3
        if not consistent:
            return None, "多尺度、反向或替代路径存在分歧，未自动推荐结构结果"
        warnings = []
        if coverage <= .15 or metrics["grid_cells"] < 5:
            self.progress(f"智能核验 · {frame.name} · 全图及左右分区互信息")
            mi = regional_information(source, target, delta, sm, tm, self.checkpoint)
            metrics["regional_information"] = mi
            if not mi["passed"]:
                return None, "结构分布集中，分区互信息未能进一步证实；请手动检查或选点"
            warnings.append("结构匹配分布集中；已补充分区互信息检查，仍需重点目视复核")
        if not alternatives:
            warnings.append("没有可用的其他角度结果辅助检查；一致性依据多尺度及反向匹配")
        quality = {"matches": len(a), "inliers": len(a), "inlier_ratio": 1., "coverage": float(coverage),
                   "grid_cells": metrics["grid_cells"], "median_error": float(np.median(errors)),
                   "p95_error": float(np.percentile(errors, 95)), "hops": 1, "warnings": warnings,
                   "cross_validation": "结构块、多尺度与反向一致性；不是独立真值精度",
                   "path_validation_independent": False, "smart_stage": "structure",
                   "smart_status": "ready_with_warning" if warnings else "ready", "structural_consistency": metrics,
                   "residual_kind": "重叠结构块中心的图像推导残差；非独立物理地标精度",
                   "valid_coverage": float((warp_valid_mask(frame, final, reference) > 0).mean())}
        quality["score"] = quality_score(quality)
        record = {**asdict(parameters), "smart_options": asdict(options), "smart_method": "polarity_invariant_ngf_patch",
                  "seed_matrix": seed.tolist(), "proxy_size": trials[0]["proxy_size"],
                  "patch_sizes_work_px": [t["patch_work_px"] for t in trials],
                  "heldout_source_points": project_points(check["source"], np.linalg.inv(seed)).tolist(),
                  "heldout_target_points": check["target"].tolist()}
        edge = {"source": frame.id, "target": reference.id, "matrix": final.tolist(), "variant": "smart_structure",
                "quality": quality, "source_points": original_a.tolist(), "target_points": b.tolist()}
        candidate = Candidate(uid(), frame.id, reference.id, final.tolist(), [frame.id, reference.id],
                              record, quality, basis, [edge], method="smart_structure")
        self.make_thumbnail(group, candidate)
        return candidate, ""

    def register_smart(self, group, targets, parameters, options=None):
        options = options or SmartOptions()
        options.validate(); parameters.validate(); self.checkpoint()
        snapshot = copy.deepcopy(group)
        targets = [fid for fid in targets if fid != group.reference_id and group.frame(fid).included and not group.frame(fid).locked]
        self.progress("智能配准 · 第一步：常规匹配与中间帧路径")
        regular = self.register(snapshot, targets, parameters)
        snapshot.add_candidates(regular["candidates"])
        candidates, failures, recommendations, review = list(regular["candidates"]), {}, {}, {}
        # Reliable support frames first, then difficult frames; no frame is auto-accepted.
        for fid in targets:
            self.checkpoint(); frame = snapshot.frame(fid)
            best = snapshot.candidate(frame)
            reliable = best and not best.quality.get("warnings") and snapshot.current(best) and frame.status != "stale"
            if reliable:
                recommendations[fid] = best.id
                best.quality["smart_stage"] = "standard"
                continue
            for stage, root in (("缩放特征与增强", False), ("低对比 RootSIFT", True)):
                self.progress(f"智能配准 · {frame.name} · {stage}")
                proxy = ProxyEngine(self.cache, self.cancel, self.progress, options=options, rootsift=root)
                p = replace(parameters, auto_enhance=True)
                if root: p = replace(p, nfeatures=max(p.nfeatures, 8000), contrast=min(p.contrast, .008), ratio=max(p.ratio, .85))
                result = proxy.register(snapshot, [fid], p)
                for c in result["candidates"]:
                    c.method = "smart_rootsift" if root else "smart_proxy_sift"
                    c.parameters.update(smart_options=asdict(options), matching_proxy_max_dimension=1280)
                    c.quality["smart_stage"] = stage
                candidates.extend(result["candidates"]); snapshot.add_candidates(result["candidates"])
                choices = [c for c in result["candidates"] if not c.quality.get("warnings")]
                if choices:
                    best = max(choices, key=lambda c: c.quality["score"])
                    recommendations[fid] = best.id
                    frame.active_candidate, frame.status = best.id, "pending"
                    break
            if fid in recommendations: continue
            choices = [c for c in candidates if c.frame_id == fid and snapshot.current(c)]
            # An unconstrained global gradient optimum was unreliable in the experiments.
            # Structural matching is local around a measured feature transform, or identity.
            seeds = [np.eye(3)] if (frame.width, frame.height) == (group.reference.width, group.reference.height) else []
            if choices: seeds.insert(0, np.array(max(choices, key=lambda c: c.quality["score"]).matrix))
            error = "尺寸或大位移缺少初始特征，请手动选点提供初始结果"
            for seed in seeds[:2]:
                try:
                    candidate, error = self._structural(snapshot, frame, parameters, options, seed)
                except (ValueError, cv2.error) as exc:
                    candidate, error = None, str(exc)
                if candidate:
                    candidates.append(candidate); snapshot.add_candidates([candidate])
                    frame.active_candidate, frame.status = candidate.id, "pending"
                    recommendations[fid] = candidate.id
                    break
            if fid not in recommendations:
                if choices:
                    chosen = max(choices, key=lambda c: c.quality["score"])
                    chosen.quality["smart_status"] = "review"
                    chosen.quality["warnings"] = list(dict.fromkeys([*chosen.quality.get("warnings", []), error]))
                    recommendations[fid] = chosen.id
                    review[fid] = error
                else:
                    failures[fid] = error
        return {"candidates": candidates, "failures": failures, "cache_stats": dict(self.stats),
                "recommendations": recommendations, "review": review, "smart_options": asdict(options)}

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import copy
import hashlib
import json
import os
import re
import uuid

import cv2
import numpy as np


def uid() -> str:
    return uuid.uuid4().hex


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"仅支持 8 位 JPG / PNG：{path.name}")
    if not path.is_file():
        raise ValueError(f"找不到原图：{path}")
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"图像无法读取：{path.name}")
    if image.dtype != np.uint8:
        raise ValueError(f"第一版仅支持 8 位图像：{path.name}（{image.dtype}）")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"请将带透明度或特殊通道的图像转换为不透明 RGB：{path.name}")
    return image


def write_png(path: str | Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"PNG 编码失败：{path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))


@dataclass
class Parameters:
    nfeatures: int = 4000
    contrast: float = 0.04
    edge: float = 10.0
    sigma: float = 1.6
    ratio: float = 0.75
    ransac: float = 3.0
    model: str = "similarity"
    auto_enhance: bool = False
    auto_bridge: bool = True
    max_bridge_frames: int = 2

    def validate(self) -> None:
        if not 100 <= self.nfeatures <= 50000:
            raise ValueError("特征数应为 100–50000")
        if not 0 < self.contrast <= 1 or self.edge <= 0 or self.sigma <= 0:
            raise ValueError("SIFT 阈值及 sigma 必须为正数")
        if not 0.1 <= self.ratio < 1 or self.ransac <= 0:
            raise ValueError("匹配比值应小于 1，RANSAC 阈值必须为正数")
        if self.model not in {"similarity", "affine", "homography"}:
            raise ValueError("未知几何模型")
        if type(self.max_bridge_frames) is not int or not 1 <= self.max_bridge_frames <= 2147483647:
            raise ValueError("中间帧数量必须为正整数")


@dataclass
class Frame:
    id: str
    path: str
    width: int
    height: int
    sha256: str
    angle: float = 0.0
    sequence: int = 0
    crop: list[int] | None = None
    ignores: list[list[list[float]]] = field(default_factory=list)
    enhancement: str = "gray"
    gamma: float = 0.7
    clahe_clip: float = 2.0
    included: bool = True
    exclusion_reason: str = ""
    status: str = "unprocessed"
    active_candidate: str | None = None
    locked: bool = False
    note: str = ""
    manual_points: list[dict] = field(default_factory=list)
    source_error: str = ""

    @property
    def name(self) -> str:
        return Path(self.path).name

    def basis(self) -> str:
        return digest({k: getattr(self, k) for k in (
            "sha256", "width", "height", "crop", "ignores", "enhancement", "gamma", "clahe_clip"
        )})

    def roi(self) -> tuple[int, int, int, int]:
        if self.crop is None:
            return 0, 0, self.width, self.height
        x, y, w, h = map(int, self.crop)
        x, y = max(0, x), max(0, y)
        w, h = min(w, self.width - x), min(h, self.height - y)
        if w < 2 or h < 2:
            raise ValueError(f"{self.name} 的裁剪区域无效")
        return x, y, w, h


@dataclass
class Candidate:
    id: str
    frame_id: str
    reference_id: str
    matrix: list[list[float]]
    path: list[str]
    parameters: dict
    quality: dict
    basis: dict[str, str]
    edges: list[dict] = field(default_factory=list)
    method: str = "sift"
    created: str = field(default_factory=now)
    thumbnail: str = ""
    check_points: list[dict] = field(default_factory=list)


@dataclass
class Group:
    id: str
    name: str
    frames: list[Frame]
    reference_id: str
    candidates: list[Candidate] = field(default_factory=list)
    parameters: Parameters = field(default_factory=Parameters)
    smart_options: dict = field(default_factory=dict)

    def frame(self, frame_id: str) -> Frame:
        return next(f for f in self.frames if f.id == frame_id)

    @property
    def reference(self) -> Frame:
        return self.frame(self.reference_id)

    def candidate(self, frame: Frame) -> Candidate | None:
        return next((c for c in self.candidates if c.id == frame.active_candidate), None)

    def current(self, candidate: Candidate) -> bool:
        ids = {f.id for f in self.frames}
        return (candidate.reference_id == self.reference_id
                and candidate.frame_id in candidate.basis and self.reference_id in candidate.basis
                and all(fid in candidate.basis for fid in candidate.path)
                and all(fid in ids and self.frame(fid).basis() == basis
                        and not self.frame(fid).source_error for fid, basis in candidate.basis.items()))

    def invalidate(self, changed_ids: set[str]) -> None:
        for frame in self.frames:
            candidate = self.candidate(frame)
            if frame.id != self.reference_id and candidate and changed_ids.intersection(candidate.basis):
                frame.status = "stale"
                frame.locked = False

    def set_reference(self, frame_id: str) -> None:
        frame = self.frame(frame_id)
        if frame.source_error:
            raise ValueError("原图不可用，无法设为参考帧")
        if frame_id == self.reference_id:
            return
        old = next((f for f in self.frames if f.id == self.reference_id), None)
        if old:
            old.status = "unprocessed"
            old.locked = False
            old.active_candidate = None
        self.reference_id = frame_id
        frame.included, frame.status, frame.locked = True, "reference", True
        for other in self.frames:
            if other.id != frame_id and other.active_candidate:
                other.status, other.locked = "stale", False

    def set_included(self, frame_id: str, included: bool, reason: str = "") -> None:
        frame = self.frame(frame_id)
        if not included and frame_id == self.reference_id:
            raise ValueError("参考帧不能剔除，请先选择其他参考帧")
        frame.included = included
        frame.exclusion_reason = "" if included else reason or "用户剔除"
        frame.locked = False
        if included:
            candidate = self.candidate(frame)
            frame.status = "pending" if candidate and self.current(candidate) else "unprocessed"
        else:
            self.invalidate({frame_id})

    def add_candidates(self, candidates: list[Candidate]) -> dict[str, str]:
        def identity(candidate):
            return digest({"source": candidate.frame_id, "reference": candidate.reference_id,
                           "matrix": candidate.matrix, "path": candidate.path, "parameters": candidate.parameters,
                           "basis": candidate.basis, "quality": candidate.quality,
                           "variants": [edge.get("variant") for edge in candidate.edges]})
        existing = {identity(c): c for c in self.candidates if c.method == "sift"}
        resolved, id_map = [], {}
        for candidate in candidates:
            key = identity(candidate) if candidate.method == "sift" else None
            if key in existing:
                resolved.append(existing[key])
                id_map[candidate.id] = existing[key].id
                continue
            if all(c.id != candidate.id for c in self.candidates):
                self.candidates.append(candidate)
            if key:
                existing[key] = candidate
            resolved.append(candidate)
            id_map[candidate.id] = candidate.id
        targets = {c.frame_id for c in resolved}
        for frame_id in targets:
            frame = self.frame(frame_id)
            if frame.locked:
                continue
            choices = [c for c in resolved if c.frame_id == frame_id and self.current(c)]
            if choices:
                best = max(choices, key=lambda c: c.quality.get("score", 0))
                frame.active_candidate, frame.status = best.id, "pending"
        return id_map

    def accept(self, frame_id: str) -> None:
        frame = self.frame(frame_id)
        if frame_id == self.reference_id:
            return
        candidate = self.candidate(frame)
        if frame.source_error or candidate is None or not self.current(candidate) or frame.status == "stale":
            raise ValueError("请先选择有效的新方案并完成检查，再接受此帧")
        frame.status, frame.locked = "accepted", True


@dataclass
class Project:
    name: str = "薄片配准项目"
    groups: list[Group] = field(default_factory=list)
    presets: dict[str, dict] = field(default_factory=dict)
    export_root: str = ""
    exports: list[dict] = field(default_factory=list)
    schema_version: int = 1
    directory: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("directory", None)
        return data

    @classmethod
    def from_dict(cls, data: dict, directory: str = "") -> Project:
        data = copy.deepcopy(data)
        if data.get("schema_version", 1) != 1:
            raise ValueError("项目版本不受支持，请使用匹配的软件版本")
        groups = []
        for raw in data.pop("groups", []):
            raw["frames"] = [Frame(**f) for f in raw["frames"]]
            raw["candidates"] = [Candidate(**c) for c in raw.get("candidates", [])]
            raw["parameters"] = Parameters(**raw.get("parameters", {}))
            groups.append(Group(**raw))
        data.pop("directory", None)
        allowed = {f.name for f in fields(cls)}
        return cls(groups=groups, directory=directory, **{k: v for k, v in data.items() if k in allowed})

    @property
    def root(self) -> Path:
        if not self.directory:
            raise ValueError("请先建立项目目录")
        return Path(self.directory)

    def save(self, directory: str | Path | None = None) -> None:
        if directory is not None:
            self.directory = str(Path(directory).resolve())
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        for group in data["groups"]:
            for frame in group["frames"]:
                try:
                    frame["path"] = os.path.relpath(frame["path"], root)
                except ValueError:  # Different Windows drive.
                    pass
        target = root / "project.json"
        temp = root / f".project-{uid()}.tmp"
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, directory: str | Path, verify: bool = True) -> Project:
        root = Path(directory).resolve()
        if root.is_file():
            root = root.parent
        data = json.loads((root / "project.json").read_text(encoding="utf-8"))
        for group in data.get("groups", []):
            for frame in group["frames"]:
                frame["path"] = str((root / frame["path"]).resolve())
        project = cls.from_dict(data, str(root))
        if verify:
            project.verify_sources()
        return project

    def verify_sources(self) -> list[str]:
        problems = []
        for group in self.groups:
            changed = set()
            for frame in group.frames:
                frame.source_error = ""
                try:
                    if file_hash(frame.path) != frame.sha256:
                        frame.source_error = "原图内容已变化；请重新导入或恢复原文件"
                except OSError:
                    frame.source_error = "原图缺失或不可访问；请重新定位"
                if frame.source_error:
                    changed.add(frame.id)
                    frame.status, frame.locked = "stale", False
                    problems.append(f"{frame.name}：{frame.source_error}")
            group.invalidate(changed)
        return problems

    def import_files(self, paths: list[str], start_sequence: int = 2,
                     start_angle: float = 0, step: float = 15) -> tuple[int, list[str]]:
        known = {str(Path(f.path).resolve()).casefold() for g in self.groups for f in g.frames}
        groups = {g.name: g for g in self.groups}
        errors, count = [], 0
        for path in sorted(set(paths), key=lambda p: (str(Path(p).parent), natural_key(Path(p).name))):
            resolved = str(Path(path).resolve())
            if resolved.casefold() in known:
                continue
            try:
                image = read_image(resolved)
                match = re.match(r"^(.*)[_-](\d+)$", Path(path).stem)
                name = match.group(1) if match else Path(path).parent.name or "图像组"
                sequence = int(match.group(2)) if match else count + start_sequence
                frame = Frame(uid(), resolved, image.shape[1], image.shape[0], file_hash(resolved),
                              start_angle + (sequence - start_sequence) * step, sequence)
                if name not in groups:
                    groups[name] = Group(uid(), name, [], frame.id)
                    self.groups.append(groups[name])
                groups[name].frames.append(frame)
                known.add(resolved.casefold())
                count += 1
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
        for group in self.groups:
            group.frames.sort(key=lambda f: (f.angle, natural_key(f.name)))
            if not group.candidates and group.frames:
                group.reference_id = min(group.frames, key=lambda f: abs(f.angle)).id
            group.reference.status = "reference"
            group.reference.locked = True
        return count, errors


def natural_key(name: str) -> list:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", name)]


STATUS_LABELS = {
    "unprocessed": "未处理", "pending": "待检查", "accepted": "已接受 · 锁定",
    "stale": "待复核", "failed": "失败", "reference": "参考帧", "problem": "已标记问题",
}

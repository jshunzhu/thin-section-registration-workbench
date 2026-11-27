"""Register complete 36-frame / 10-degree series using the workbench engine.

Batch mode automatically accepts the recommended registration for each frame.
Each group has a resumable project, a log, and the normal versioned export.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import csv
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from thinreg.engine import RegistrationEngine, common_region, export_group
from thinreg.model import Parameters, Project, file_hash, now, read_image

PARAMETERS = Parameters(max_bridge_frames=10)
ACCEPTANCE = "批量自动采用推荐方案，尚待逐帧人工检查。"


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def inventory(source: Path) -> tuple[list[Path], list[dict]]:
    eligible, skipped = [], []
    for directory in sorted(source.iterdir()):
        if not directory.is_dir():
            continue
        files = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        sequences = []
        for path in files:
            match = re.fullmatch(re.escape(directory.name) + r"(\d+)", path.stem)
            sequences.append(int(match[1]) if match else None)
        if len(files) != 36 or sorted(n for n in sequences if n is not None) != list(range(1, 37)):
            skipped.append({"group": directory.name, "count": len(files),
                            "reason": "不是序号 001–036 的完整 36 张组，已跳过"})
        else:
            eligible.append(directory)
    return eligible, skipped


def audit_export(destination: Path) -> dict:
    """Check all hashes, matrix replay, masks, angles, and source preservation."""
    manifest = json.loads((destination / "transforms.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or len(manifest["frames"]) != 36:
        raise ValueError("Export is incomplete or has the wrong frame count")
    if sorted(f["angle"] for f in manifest["frames"]) != list(range(0, 360, 10)):
        raise ValueError("Unexpected angle mapping")
    for relative, expected in manifest["files"].items():
        if file_hash(destination / relative) != expected:
            raise ValueError(f"Output hash mismatch: {relative}")
    common = cv2.imdecode(np.fromfile(destination / "common_mask.png", dtype=np.uint8), 0)
    if common is None or not np.any(common) or not set(np.unique(common)).issubset({0, 255}):
        raise ValueError("Invalid common mask")
    intersection = np.full_like(common, 255)
    diagnostics = []
    for frame in manifest["frames"]:
        source = frame["original_path"]
        if file_hash(source) != frame["sha256"]:
            raise ValueError(f"Source changed: {source}")
        original = read_image(source)
        output = read_image(destination / frame["output_image"])
        replay = cv2.warpPerspective(original, np.asarray(frame["matrix_original_to_output"]),
                                     tuple(manifest["output_size"]))
        replay[common == 0] = 0
        if not np.array_equal(replay, output):
            raise ValueError(f"Matrix replay mismatch: {source}")
        mask = cv2.imdecode(np.fromfile(destination / frame["valid_mask"], dtype=np.uint8), 0)
        if mask is None or mask.shape != common.shape or not set(np.unique(mask)).issubset({0, 255}):
            raise ValueError(f"Invalid frame mask: {source}")
        intersection &= mask
        candidate = frame.get("candidate")
        if candidate:
            if candidate["parameters"] != asdict(PARAMETERS) or len(candidate["path"]) - 2 > 10:
                raise ValueError("Export parameters or intermediate-frame limit mismatch")
            quality = candidate["quality"]
            diagnostics.append({"group": manifest["group"], "file": Path(source).name,
                                "angle": frame["angle"], "intermediate_frames": len(candidate["path"]) - 2,
                                "warnings": "；".join(quality.get("warnings", [])),
                                "fit_median_px": quality.get("median_error"),
                                "path_disagreement_p95_px": quality.get("path_disagreement_p95"),
                                "score": quality.get("score")})
    if not np.array_equal(common, intersection):
        raise ValueError("Common mask is not the intersection of the frame masks")
    return {"verified_images": 36, "source_hashes_unchanged": True,
            "output_hashes_verified": True, "matrix_replay_exact": True,
            "mask_intersection_exact": True, "diagnostics": diagnostics}


def process_group(source_string: str, run_string: str, output_string: str) -> dict:
    cv2.setNumThreads(1)
    source, run, output = map(Path, (source_string, run_string, output_string))
    project_path = run / "projects" / (source.name + ".irproj")
    result_path = run / "groups" / (source.name + ".json")
    start = time.perf_counter()
    record = {"group": source.name, "status": "running", "project": str(project_path), "started": now()}
    save_json(result_path, record)
    with (run / "logs" / (source.name + ".log")).open("a", encoding="utf-8", buffering=1) as log:
        def progress(message: str) -> None:
            log.write(f"{now()} {message}\n")
        try:
            if (project_path / "project.json").exists():
                project = Project.load(project_path)
                if project.verify_sources():
                    raise ValueError("Source verification failed while resuming")
                if len(project.groups) != 1 or project.groups[0].parameters != PARAMETERS:
                    raise ValueError("Resumed project settings mismatch")
            else:
                project = Project(source.name + " · 批量自动配准", export_root=str(output))
                paths = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
                count, errors = project.import_files([str(p) for p in paths], 1, 0, 10)
                if count != 36 or errors or len(project.groups) != 1:
                    raise ValueError(f"Import error: count={count}, errors={errors}")
                project.groups[0].parameters = Parameters(**asdict(PARAMETERS))
                project.save(project_path)
            group = project.groups[0]
            if [f.angle for f in group.frames] != list(range(0, 360, 10)):
                raise ValueError("Incorrect angle mapping")
            # Reuse an already exported version if interrupted after export publication.
            if project.exports:
                result = project.exports[-1]
            else:
                targets = [f.id for f in group.frames if f.id != group.reference_id and not f.locked]
                engine = RegistrationEngine(project.root / "cache", progress=progress)
                registration = engine.register(group, targets, group.parameters)
                group.add_candidates(registration["candidates"])
                project.save()
                if registration["failures"]:
                    raise ValueError(f"Registration failures: {registration['failures']}")
                for frame in group.frames:
                    frame.note = ACCEPTANCE
                    if frame.id != group.reference_id:
                        group.accept(frame.id)
                project.save()
                region = common_region(group, require_accepted=True)
                if region["problems"]:
                    raise ValueError(str(region["problems"]))
                result = export_group(group, output, project.root / "cache", progress=progress)
                project.exports.append(result)
                project.save()
            progress("Verifying hashes, matrix replay, and masks for all 36 images")
            audit = audit_export(Path(result["path"]))
            record.update(status="complete", export=result, audit=audit,
                          warning_frames=sum(bool(d["warnings"]) for d in audit["diagnostics"]))
        except Exception as exc:
            record.update(status="failed", error=str(exc), traceback=traceback.format_exc())
            progress(record["traceback"])
    record.update(finished=now(), seconds=round(time.perf_counter() - start, 3))
    save_json(result_path, record)
    return record


def write_summary(run: Path, summary: dict) -> None:
    records = summary["groups"]
    summary["completed_groups"] = sum(r["status"] == "complete" for r in records.values())
    summary["failed_groups"] = sum(r["status"] == "failed" for r in records.values())
    summary["completed_images"] = 36 * summary["completed_groups"]
    summary["updated"] = now()
    save_json(run / "summary.json", summary)
    fields = ["group", "status", "frames", "common_fraction", "warning_frames", "seconds", "export", "project", "error"]
    with (run / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, record in sorted(records.items()):
            export = record.get("export", {})
            writer.writerow({"group": name, "status": record["status"], "frames": export.get("frames", ""),
                             "common_fraction": export.get("common_fraction", ""),
                             "warning_frames": record.get("warning_frames", ""), "seconds": record.get("seconds", ""),
                             "export": export.get("path", ""), "project": record.get("project", ""),
                             "error": record.get("error", "")})
    diagnostics = [d for record in records.values() for d in record.get("audit", {}).get("diagnostics", [])]
    if diagnostics:
        with (run / "frame_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "Dataset" / "Registered")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Process only this many eligible groups for a pilot")
    args = parser.parse_args()
    source, output, run = args.source.resolve(), args.output.resolve(), args.run_dir.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("Source and output directories must be separate")
    if args.workers < 1:
        parser.error("Workers must be positive")
    for subdirectory in ("projects", "groups", "logs"):
        (run / subdirectory).mkdir(parents=True, exist_ok=True)
    eligible, skipped = inventory(source)
    selected = eligible[:args.limit] if args.limit else eligible
    summary = {"started": now(), "status": "running", "source": str(source), "output": str(output),
               "parameters": asdict(PARAMETERS), "reference": "001 / 0 degrees", "angle_step": 10,
               "acceptance": ACCEPTANCE, "eligible_groups": len(eligible), "selected_groups": len(selected),
               "skipped": skipped, "groups": {},
               "engine_sha256": file_hash(ROOT / "thinreg" / "engine.py"),
               "model_sha256": file_hash(ROOT / "thinreg" / "model.py")}
    todo = []
    for directory in selected:
        result_path = run / "groups" / (directory.name + ".json")
        previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        if previous.get("status") == "complete":
            previous["audit"] = audit_export(Path(previous["export"]["path"]))
            summary["groups"][directory.name] = previous
        else:
            todo.append(directory)
    write_summary(run, summary)
    print(json.dumps({"eligible": len(eligible), "selected": len(selected), "remaining": len(todo),
                      "skipped": skipped, "run": str(run)}, ensure_ascii=False), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_group, str(directory), str(run), str(output)): directory.name for directory in todo}
        for future in as_completed(futures):
            name = futures[future]
            try:
                record = future.result()
            except Exception:
                record = {"group": name, "status": "failed", "error": traceback.format_exc()}
                save_json(run / "groups" / (name + ".json"), record)
            summary["groups"][name] = record
            write_summary(run, summary)
            print(json.dumps({"group": name, "status": record["status"],
                              "complete": summary["completed_groups"], "failed": summary["failed_groups"],
                              "selected": len(selected), "seconds": record.get("seconds"),
                              "error": record.get("error", "")}, ensure_ascii=False), flush=True)
    summary["status"] = "complete" if not summary["failed_groups"] else "completed_with_failures"
    summary["finished"] = now()
    write_summary(run, summary)
    return int(bool(summary["failed_groups"]))


if __name__ == "__main__":
    raise SystemExit(main())

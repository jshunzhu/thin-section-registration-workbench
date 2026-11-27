"""Resume registration of flat, numbered XPL/PPL ten-degree image sequences.

Existing exports are matched by original basename and their output integrity.
Source SHA-256 differences are reported without rerunning completed groups.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import csv
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from thinreg.engine import RegistrationEngine, export_group
from thinreg.model import Frame, Group, Parameters, Project, file_hash, now, read_image, uid
from tools.batch_series import save_json

PARAMETERS = Parameters(max_bridge_frames=10)
ACCEPTANCE = "批量自动采用当前参数的推荐结果并导出，尚待逐帧人工检查。"
NAME = re.compile(r"(?P<group>.+_(?P<mode>xpl|ppl))(?P<sequence>\d{3})", re.I)


def inventory(source: Path) -> tuple[dict[str, list[str]], list[dict]]:
    groups = defaultdict(list)
    ignored = []
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        match = NAME.fullmatch(path.stem)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not match:
            ignored.append({"file": path.name, "reason": "文件类型或 XPL/PPL 序号格式不符"})
            continue
        groups[match['group']].append(str(path.resolve()))
    for name, paths in list(groups.items()):
        sequences = [int(NAME.fullmatch(Path(p).stem)['sequence']) for p in paths]
        if len(set(sequences)) != len(sequences) or 1 not in sequences or not all(1 <= n <= 36 for n in sequences):
            ignored.append({"group": name, "frames": len(paths),
                            "reason": "序号重复、缺少 001 参考图或序号不在 001–036；需核对角度"})
            del groups[name]
    return dict(groups), ignored


def audit_export(destination: Path, paths: list[str], replay: bool = False) -> dict:
    manifest = json.loads((destination / 'transforms.json').read_text(encoding='utf-8'))
    frames = manifest['frames']
    sources = {Path(p).name.casefold(): Path(p) for p in paths}
    if manifest.get('status') != 'complete' or len(frames) != len(sources):
        raise ValueError('导出状态或帧数不完整')
    names = [Path(f['original_path']).name.casefold() for f in frames]
    if len(set(names)) != len(names) or set(names) != set(sources):
        raise ValueError('已配准文件集合与当前原图不一致')
    if not manifest.get('files'):
        raise ValueError('导出缺少文件校验记录')
    required = {'common_mask.png', 'quality.csv'}
    required.update(f[key] for f in frames for key in ('output_image', 'valid_mask') if key in f)
    if not required.issubset(manifest['files']):
        raise ValueError('导出文件校验清单不完整')
    for relative, expected in manifest['files'].items():
        target = (destination / relative).resolve()
        if not target.is_relative_to(destination.resolve()) or file_hash(target) != expected:
            raise ValueError(f'输出校验不通过：{relative}')
    common = cv2.imdecode(np.fromfile(destination / 'common_mask.png', dtype=np.uint8), 0)
    if common is None or not np.any(common) or not set(np.unique(common)).issubset({0, 255}):
        raise ValueError('公共区域掩膜无效')
    if list(common.shape[::-1]) != manifest['output_size']:
        raise ValueError('公共区域尺寸不符')
    intersection = np.full_like(common, 255) if replay else None
    diagnostics = []
    changed_sources = []
    for frame in frames:
        path = sources[Path(frame['original_path']).name.casefold()]
        match = NAME.fullmatch(path.stem)
        if not frame.get('included') or frame.get('angle') != (int(match['sequence']) - 1) * 10:
            raise ValueError(f'帧未包含或角度不符：{path.name}')
        current_hash = file_hash(path)
        if current_hash != frame['sha256']:
            if replay:
                raise ValueError(f'当前原图与本次配准版本内容不同：{path.name}')
            changed_sources.append({'file': path.name, 'export_source_sha256': frame['sha256'],
                                    'current_source_sha256': current_hash})
        if 'output_image' not in frame or 'valid_mask' not in frame:
            raise ValueError(f'缺少输出图像或掩膜：{path.name}')
        if replay:
            original = read_image(path)
            output = read_image(destination / frame['output_image'])
            reconstructed = cv2.warpPerspective(original, np.asarray(frame['matrix_original_to_output']),
                                                tuple(manifest['output_size']))
            reconstructed[common == 0] = 0
            if not np.array_equal(reconstructed, output):
                raise ValueError(f'变换矩阵重放不符：{path.name}')
            mask = cv2.imdecode(np.fromfile(destination / frame['valid_mask'], dtype=np.uint8), 0)
            if mask is None or mask.shape != common.shape or not set(np.unique(mask)).issubset({0, 255}):
                raise ValueError(f'有效区域掩膜不符：{path.name}')
            intersection &= mask
        candidate = frame.get('candidate')
        if candidate:
            if replay and candidate['parameters'] != asdict(PARAMETERS):
                raise ValueError('本次导出参数不符')
            quality = candidate['quality']
            diagnostics.append({'group': manifest['group'], 'file': path.name, 'angle': frame['angle'],
                                'intermediate_frames': len(candidate['path']) - 2,
                                'warnings': '；'.join(quality.get('warnings', [])),
                                'fit_median_px': quality.get('median_error'),
                                'path_disagreement_p95_px': quality.get('path_disagreement_p95'),
                                'score': quality.get('score')})
    if replay and not np.array_equal(common, intersection):
        raise ValueError('公共掩膜不等于逐帧有效掩膜的交集')
    return {'verified_images': len(frames), 'source_hashes_verified': not changed_sources,
            'changed_sources': changed_sources,
            'output_hashes_verified': True, 'matrix_replay_exact': replay,
            'common_fraction': manifest['common_fraction'], 'diagnostics': diagnostics}


def find_existing(output: Path, name: str, paths: list[str]) -> tuple[dict | None, list[dict]]:
    rejected = []
    for manifest in sorted((output / name).glob('*/transforms.json'), reverse=True):
        if manifest.parent.name.startswith('.'):
            continue
        try:
            audit = audit_export(manifest.parent, paths)
            return {'group': name, 'mode': name[-3:].lower(), 'status': 'existing',
                    'input_frames': len(paths), 'export': {'path': str(manifest.parent),
                    'frames': len(paths), 'common_fraction': audit['common_fraction']},
                    'audit': audit, 'warning_frames': sum(bool(d['warnings']) for d in audit['diagnostics'])}, rejected
        except (ValueError, KeyError, OSError, TypeError, cv2.error) as exc:
            rejected.append({'export': str(manifest.parent), 'reason': str(exc)})
    return None, rejected


def process_group(name: str, paths: list[str], run_string: str, output_string: str) -> dict:
    cv2.setNumThreads(1)
    run, output = Path(run_string), Path(output_string)
    project_path = run / 'projects' / (name + '.irproj')
    record_path = run / 'groups' / (name + '.json')
    start = time.perf_counter()
    record = {'group': name, 'mode': name[-3:].lower(), 'status': 'running',
              'input_frames': len(paths), 'project': str(project_path), 'started': now()}
    save_json(record_path, record)
    with (run / 'logs' / (name + '.log')).open('a', encoding='utf-8', buffering=1) as log:
        def progress(message):
            log.write(f'{now()} {message}\n')
        try:
            if (project_path / 'project.json').exists():
                project = Project.load(project_path)
                if project.verify_sources():
                    raise ValueError('续跑项目原图已变化')
                group = project.groups[0]
                if (len(project.groups) != 1 or group.parameters != PARAMETERS
                        or {f.path for f in group.frames} != set(paths)):
                    raise ValueError('续跑项目参数或文件集合不符')
            else:
                frames = []
                for path in paths:
                    sequence = int(NAME.fullmatch(Path(path).stem)['sequence'])
                    image = read_image(path)
                    frames.append(Frame(uid(), path, image.shape[1], image.shape[0], file_hash(path),
                                        angle=(sequence - 1) * 10, sequence=sequence, note=ACCEPTANCE))
                frames.sort(key=lambda f: f.sequence)
                group = Group(uid(), name, frames, frames[0].id, parameters=Parameters(**asdict(PARAMETERS)))
                group.reference.status, group.reference.locked = 'reference', True
                project = Project(name + ' · 10° 批量自动配准', export_root=str(output), groups=[group])
                project.save(project_path)
            # Recover a publication made before the project/record was saved.
            previous, _ = find_existing(output, name, paths)
            if previous:
                result = previous['export']
            else:
                targets = [f.id for f in group.frames if f.id != group.reference_id and not f.locked
                           and (not group.candidate(f) or not group.current(group.candidate(f)))]
                engine = RegistrationEngine(project.root / 'cache', progress=progress)
                registration = engine.register(group, targets, group.parameters)
                group.add_candidates(registration['candidates'])
                project.save()
                if registration['failures']:
                    record['failure_files'] = {group.frame(fid).name: reason
                                               for fid, reason in registration['failures'].items()}
                    raise ValueError(str(record['failure_files']))
                for frame in group.frames:
                    if frame.id != group.reference_id and not frame.locked:
                        group.accept(frame.id)
                project.save()
                result = export_group(group, output, project.root / 'cache', progress=progress)
                project.exports.append(result)
                project.save()
            progress('校验当前原图、输出哈希、矩阵重放和公共掩膜交集')
            audit = audit_export(Path(result['path']), paths, replay=True)
            record.update(status='complete', export=result, audit=audit,
                          warning_frames=sum(bool(d['warnings']) for d in audit['diagnostics']))
            # Remove only this batch's reproducible cache; retain projects and results.
            cache = (project.root / 'cache').resolve()
            project_root = (run / 'projects').resolve()
            if cache.exists() and cache.name == 'cache' and cache.parent.parent == project_root:
                for stage in ('features', 'preprocess', 'matches', 'fits'):
                    stage_path = (cache / stage).resolve()
                    if stage_path.is_dir() and stage_path.parent == cache:
                        shutil.rmtree(stage_path)
            record['reproducible_cache_removed'] = True
        except Exception as exc:
            record.update(status='failed', error=str(exc), traceback=traceback.format_exc())
            progress(record['traceback'])
    record.update(finished=now(), seconds=round(time.perf_counter() - start, 3))
    save_json(record_path, record)
    return record


def write_summary(run: Path, summary: dict) -> None:
    records = summary['groups']
    counts = Counter(r['status'] for r in records.values())
    summary.update(updated=now(), existing_groups=counts['existing'],
                   completed_groups=counts['complete'], failed_groups=counts['failed'],
                   remaining_groups=summary['selected_groups'] - sum(counts.values()),
                   saved_images=sum(r['input_frames'] for r in records.values()
                                    if r['status'] in {'existing', 'complete'}))
    summary['existing_groups_with_source_hash_differences'] = sum(
        bool(r.get('audit', {}).get('changed_sources')) for r in records.values() if r['status'] == 'existing')
    save_json(run / 'summary.json', summary)
    fields = ['group', 'mode', 'status', 'input_frames', 'common_fraction', 'warning_frames',
              'seconds', 'export', 'project', 'error']
    with (run / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, record in sorted(records.items()):
            export = record.get('export', {})
            row = {field: record.get(field, '') for field in fields}
            row.update(export=export.get('path', ''), common_fraction=export.get('common_fraction', ''))
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--xpl-output', type=Path, required=True)
    parser.add_argument('--ppl-output', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--group', action='append', help='Restrict to a named group; repeat for a pilot.')
    parser.add_argument('--limit', type=int, help='Only process this many remaining groups (pilot).')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source, run = args.source.resolve(), args.run_dir.resolve()
    outputs = {'xpl': args.xpl_output.resolve(), 'ppl': args.ppl_output.resolve()}
    for output in [*outputs.values(), run]:
        if output == source or source in output.parents or output in source.parents:
            parser.error('原图、输出及运行目录不能互相包含')
    if outputs['xpl'] == outputs['ppl'] or args.workers < 1:
        parser.error('XPL/PPL 输出需分开，工作进程数量需为正数')
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'batch.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.error('同一批次已在运行，不能重复启动')
        for sub in ('projects', 'groups', 'logs'):
            (run / sub).mkdir(exist_ok=True)
        groups, ignored = inventory(source)
        if args.group:
            missing = set(args.group) - set(groups)
            if missing:
                parser.error(f'找不到图像组：{sorted(missing)}')
            groups = {name: paths for name, paths in groups.items() if name in args.group}
        summary = {'started': now(), 'status': 'inventory', 'pid': os.getpid(), 'source': str(source),
                   'outputs': {k: str(v) for k, v in outputs.items()}, 'parameters': asdict(PARAMETERS),
                   'angle_mapping': '(sequence - 1) * 10 degrees; 001 is reference',
                   'acceptance': ACCEPTANCE, 'selected_groups': len(groups), 'input_images': sum(map(len, groups.values())),
                   'incomplete_rotations': [{'group': name, 'frames': len(paths)} for name, paths in groups.items() if len(paths) != 36],
                   'ignored': ignored, 'groups': {}, 'invalid_existing': [],
                   'engine_sha256': file_hash(ROOT / 'thinreg' / 'engine.py'),
                   'script_sha256': file_hash(Path(__file__))}
        todo = []
        for index, (name, paths) in enumerate(groups.items(), 1):
            output = outputs[name[-3:].lower()]
            previous, rejected = find_existing(output, name, paths)
            summary['invalid_existing'].extend(rejected)
            if previous:
                record_path = run / 'groups' / (name + '.json')
                if record_path.exists():
                    record = json.loads(record_path.read_text(encoding='utf-8'))
                    if record.get('status') == 'complete' and record.get('export', {}).get('path') == previous['export']['path']:
                        previous['status'] = 'complete'
                        previous['project'] = record.get('project', '')
                        previous['seconds'] = record.get('seconds', '')
                summary['groups'][name] = previous
            else:
                todo.append((name, paths, output))
            if index % 100 == 0:
                print(json.dumps({'stage': 'inventory', 'checked': index, 'total': len(groups),
                                  'existing': len(summary['groups'])}), flush=True)
                write_summary(run, summary)
        if args.limit:
            todo = todo[:args.limit]
            summary['selected_groups'] = len(summary['groups']) + len(todo)
        summary['status'] = 'dry_run' if args.dry_run else 'running'
        write_summary(run, summary)
        print(json.dumps({key: summary[key] for key in ('status', 'selected_groups', 'existing_groups',
                                                       'completed_groups', 'remaining_groups', 'input_images', 'incomplete_rotations')},
                         ensure_ascii=False), flush=True)
        if args.dry_run:
            return 0
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_group, name, paths, str(run), str(output)): name
                       for name, paths, output in todo}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    record = future.result()
                except Exception:
                    record = {'group': name, 'mode': name[-3:].lower(), 'status': 'failed',
                              'input_frames': len(groups[name]), 'error': traceback.format_exc()}
                    save_json(run / 'groups' / (name + '.json'), record)
                summary['groups'][name] = record
                write_summary(run, summary)
                print(json.dumps({'group': name, 'status': record['status'], 'seconds': record.get('seconds'),
                                  'complete': summary['completed_groups'], 'existing': summary['existing_groups'],
                                  'failed': summary['failed_groups'], 'remaining': summary['remaining_groups'],
                                  'error': record.get('error', '')}, ensure_ascii=False), flush=True)
        summary['status'] = 'complete' if not summary['failed_groups'] else 'completed_with_failures'
        summary['finished'] = now()
        write_summary(run, summary)
        return int(bool(summary['failed_groups']))


if __name__ == '__main__':
    raise SystemExit(main())

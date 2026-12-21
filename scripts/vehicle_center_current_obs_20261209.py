"""Evaluate post-tracking car XY compensation combined with current-frame output filtering on Selected99."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np

from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory
from conceptgraph.scenegraph import vehicle_center
from conceptgraph.slam.multiview_20261123_fusion import in_view
from scripts.vehicle_center_geometry_20261208 import rows
from scripts.vehicle_center_replay_20261203 import read_json, sha
from scripts.vehicle_center_selected99_20261208 import (
    DATA,
    METADATA,
    METHOD,
    NEAR,
    SOURCE,
    dump,
    lidar_origins,
    match,
)


ARMS = ('current_only_baseline', 'current_only_compensated')


def evaluate_pair(original, corrected, truth, offsets):
    results = [match(objects, truth) for objects in (original, corrected)]
    before_err, before_pairs, before_dup, _ = results[0]
    after_err, after_pairs, after_dup, _ = results[1]
    before_by_gt = {j: i for i, j in before_pairs.items()}
    after_by_gt = {j: i for i, j in after_pairs.items()}
    car_ids = {obj['node_id'] for obj in [*original, *corrected] if obj['category'] == 'car'}
    car_gt = {j for j, obj in enumerate(truth) if obj['category'] == 'car'}
    subjects = {
        'all': set(range(len(truth))),
        'car': car_gt,
        'dynamic': {j for j in car_gt if truth[j]['attribute_motion'] == 'dynamic'},
        'static': {j for j in car_gt if truth[j]['attribute_motion'] == 'static'},
    }
    out = {}
    for subject, indices in subjects.items():
        common = indices.intersection(before_by_gt, after_by_gt)
        deltas = [after_err[after_by_gt[j], j] - before_err[before_by_gt[j], j] for j in sorted(common)]
        out[subject] = {
            'paired': dict(
                common=len(common),
                gained=len((set(after_by_gt) - set(before_by_gt)) & indices),
                lost=len((set(before_by_gt) - set(after_by_gt)) & indices),
                paired_error_before_m=sum(float(before_err[before_by_gt[j], j]) for j in sorted(common)),
                paired_error_after_m=sum(float(after_err[after_by_gt[j], j]) for j in sorted(common)),
                paired_better=sum(bool(d < -1e-8) for d in deltas),
                paired_worse=sum(bool(d > 1e-8) for d in deltas),
            )
        }
        for arm, objects, (errors, pairs, dup_ids, one_m) in zip(ARMS, (original, corrected), results, strict=True):
            selected = [(i, j) for i, j in pairs.items() if j in indices]
            counts = dict(
                gt=len(indices),
                tp=len(selected),
                within_1m=len(one_m & indices),
                error_m=sum(float(errors[i, j]) for i, j in selected),
            )
            if subject in ('all', 'car'):
                counts['pred'] = len(objects) if subject == 'all' else sum(o['category'] == 'car' for o in objects)
                counts['duplicates'] = len(dup_ids if subject == 'all' else dup_ids & car_ids)
            out[subject][arm] = counts
    return out


def summarize(counters):
    result = {}
    for key, n in counters.items():
        arm = key[-1]
        if arm == 'paired':
            scores = {}
            if n['common']:
                scores = dict(
                    mean_paired_error_before_m=n['paired_error_before_m'] / n['common'],
                    mean_paired_error_after_m=n['paired_error_after_m'] / n['common'],
                )
        else:
            scores = dict(
                recall=n['tp'] / n['gt'] if n['gt'] else None,
                mean_error_m=n['error_m'] / n['tp'] if n['tp'] else None,
            )
            if n['pred']:
                scores['precision'] = n['tp'] / n['pred']
                scores['F1'] = 2 * n['tp'] / (n['pred'] + n['gt'])
        dest = result
        for name in key[:-1]:
            dest = dest.setdefault(name, {})
        dest[arm] = dict(counts=dict(n), **scores)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()

    start = monotonic()
    disk_floor = 20 * 2**30
    if shutil.disk_usage(SOURCE).free < disk_floor:
        raise OSError('Less than 20 GiB available')

    source_manifest = DATA / 'manifest.json'
    manifest = read_json(source_manifest)
    assert manifest['expected_scenes'] == 99 and manifest['expected_frames'] == 3943

    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    sources = [Path(__file__), Path(vehicle_center.__file__)]
    for path in sources:
        shutil.copy2(path, snapshot / path.name)

    requests = {}
    for scene in manifest['scenes']:
        path = Path(scene['request'])
        assert sha(path) == scene['request_sha256']
        requests[scene['scene']] = next(rows(path))
    origins = lidar_origins(requests)

    dump(
        out / 'protocol.json',
        dict(
            scenes=99,
            frames=3943,
            rule='Keep sealed node motion_time.current_update==True, then compare original vs post-tracking car XY compensation',
            matching='same category, one-to-one, XY distance <= 3m; separately diagnose <= 1m',
            scopes=['union6_full', 'union6_near20'],
            budget_s=300,
            storage_budget_bytes=16 * 2**20,
            source_sha256={str(p): sha(p) for p in sources},
            input_sha256={
                str(source_manifest): sha(source_manifest),
                str(METADATA / 'ego_pose.json'): sha(METADATA / 'ego_pose.json'),
                str(METADATA / 'calibrated_sensor.json'): sha(METADATA / 'calibrated_sensor.json'),
            },
        ),
    )

    totals = defaultdict(Counter)
    by_scene = {}
    nframes = corrected_count = 0

    for scene in manifest['scenes']:
        if monotonic() - start > 300 or shutil.disk_usage(out).free < disk_floor:
            raise RuntimeError('Budget reached')
        name = scene['scene']
        scene_root = SOURCE / name
        frame_path = scene_root / 'frames.jsonl.xz'
        if not frame_path.is_file():
            frame_path = scene_root / 'frames.jsonl.gz'
        label_path = SOURCE / 'evaluation' / f'{name}.jsonl.gz'

        scene_counts = defaultdict(Counter)
        for frame, official in zip(rows(frame_path), rows(label_path), strict=True):
            assert frame['sample_token'] == official['sample_token']
            payload = frame['methods'][METHOD]
            current_ids = {
                node['node_id']
                for node in payload['nodes']
                if node['motion_time']['current_update']
            }
            original_all = payload['predictions']
            corrected_all, offsets = vehicle_center.compensate_predictions(payload, frame['views'], origins)
            corrected_count += len(offsets)

            original = [p for p in original_all if p['node_id'] in current_ids]
            corrected = [p for p in corrected_all if p['node_id'] in current_ids]

            cameras = tuple(frame['views'])
            origin = np.asarray(frame['views']['CAM_FRONT']['camera_pose'])[:2, 3]
            visible_full = [
                [p for p in objects if any(in_view(p['center'], frame['views'][c]) for c in cameras)]
                for objects in (original, corrected)
            ]
            truth_full = [
                obj for obj in official['evaluation_only_official'] if set(cameras).intersection(obj['visible_cameras'])
            ]

            for distance in ('full', 'near20'):
                group = f'union6_{distance}'
                if distance == 'near20':
                    truth = [obj for obj in truth_full if np.linalg.norm(obj['center'][:2] - origin) <= 20.0]
                    visible = [
                        [p for p in arm if np.linalg.norm(p['center'][:2] - origin) <= 20.0]
                        for arm in visible_full
                    ]
                else:
                    truth = truth_full
                    visible = visible_full
                metrics = evaluate_pair(visible[0], visible[1], truth, offsets)
                for subject, variants in metrics.items():
                    for arm, mcounts in variants.items():
                        scene_counts[group, subject, arm].update(mcounts)
            nframes += 1

        by_scene[name] = summarize(scene_counts)
        for key, vals in scene_counts.items():
            totals[key].update(vals)
        if len(by_scene) % 20 == 0 or len(by_scene) == 99:
            print(f'{len(by_scene)}/99 scenes, {nframes}/3943 frames', flush=True)

    summary = dict(
        scenes=len(by_scene),
        frames=nframes,
        corrected_predictions=corrected_count,
        elapsed_s=monotonic() - start,
        metrics=summarize(totals),
    )
    dump(out / 'by_scene.json', by_scene)
    dump(out / 'summary.json', summary)
    print('DONE:', out)
    print(json.dumps(summary['metrics'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

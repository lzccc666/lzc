"""Evaluate post-tracking car centers over the complete frozen Selected99 run."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from conceptgraph.completion.association import gated_assignment
from conceptgraph.completion.temporal_identity_evaluation import identity_counts, prepare_sequence, return_diagnostics
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory
from conceptgraph.scenegraph import vehicle_center
from conceptgraph.slam.multiview_20261123_fusion import in_view
from scripts.vehicle_center_geometry_20261208 import rows
from scripts.vehicle_center_replay_20261203 import read_json, sha


SOURCE_ID = 'nuscenes_selected99_single8_local_v1'
DATA = PROJECT_ROOT / 'dataset/processed' / SOURCE_ID
METADATA = PROJECT_ROOT / 'dataset/raw/nuscenes_trainval/v1.0-trainval'
SOURCE = experiment_directory('nuscenes', 'validation', SOURCE_ID)
NEAR = experiment_directory('nuscenes', 'validation', 'nuscenes_selected99_near20_cpu_20261127_v1')
METHOD = 'S2_6'
ARMS = ('baseline', 'compensated')


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def lidar_origins(requests):
    sensors = {}
    for request in requests.values():
        for group in request['groups']:
            for view in group['views'].values():
                token = view['lidar']
                if token is not None:
                    sensors[token] = request['sensors'][token]
    pending = {sensor['ego_pose_token'] for sensor in sensors.values()}
    poses = {}
    for pose in iter_records(METADATA / 'ego_pose.json'):
        token = pose['token']
        if token in pending:
            poses[token] = pose
            pending.remove(token)
            if not pending:
                break
    if pending:
        raise ValueError(f'Missing LiDAR poses: {len(pending)}')
    calibrations = {row['token']: row for row in iter_records(METADATA / 'calibrated_sensor.json')}
    origins = {}
    for token, sensor in sensors.items():
        pose = poses[sensor['ego_pose_token']]
        calibration = calibrations[sensor['calibrated_sensor_token']]
        rotation = Rotation.from_quat(np.roll(pose['rotation'], -1))
        origins[token] = (rotation.apply(calibration['translation']) + pose['translation'])[:2]
    return origins


def array_xy(objects):
    return np.asarray([obj['center'][:2] for obj in objects], dtype=float).reshape(-1, 2)


def match(predictions, truth):
    errors = cdist(array_xy(predictions), array_xy(truth))
    pred_types = np.array([obj['category'] for obj in predictions], dtype=str)
    truth_types = np.array([obj['category'] for obj in truth], dtype=str)
    eligible = np.equal.outer(pred_types, truth_types)
    gate = eligible & (errors <= 3.0)
    pairs = gated_assignment(np.where(gate, -errors, -np.inf))
    duplicates = {obj['node_id'] for i, obj in enumerate(predictions) if i not in pairs and gate[i].any()}
    pairs_1m = gated_assignment(np.where(eligible & (errors <= 1.0), -errors, -np.inf))
    return errors, pairs, duplicates, set(pairs_1m.values())


def evaluate_frame(original, corrected, truth, historical, offsets):
    predictions = (original, corrected)
    results = [match(objects, truth) for objects in predictions]
    before_error, before, before_dup, _ = results[0]
    after_error, after, after_dup, _ = results[1]
    assert before == {m['prediction_index']: m['truth_index'] for m in historical['metrics']['matches']}
    assert [obj['node_id'] for obj in original] == historical['prediction_node_ids']
    assert len(before_dup) == historical['metrics']['duplicate_nodes']
    before_by_gt, after_by_gt = ({j: i for i, j in pair.items()} for pair in (before, after))
    car_ids = {obj['node_id'] for obj in [*original, *corrected] if obj['category'] == 'car'}
    car_gt = {j for j, obj in enumerate(truth) if obj['category'] == 'car'}
    subjects = {'all': set(range(len(truth))), 'car': car_gt}
    for motion in ('static', 'dynamic', 'unknown'):
        subjects[motion] = {j for j in car_gt if truth[j]['attribute_motion'] == motion}
    metrics = {}
    for subject, indices in subjects.items():
        common = indices.intersection(before_by_gt, after_by_gt)
        moved = [j for j in indices.intersection(before_by_gt) if original[before_by_gt[j]]['node_id'] in offsets]
        change = [after_error[after_by_gt[j], j] - before_error[before_by_gt[j], j]
                  for j in sorted(common)]
        metrics[subject] = {'paired': dict(common=len(common),
            gained=len((set(after_by_gt) - set(before_by_gt)) & indices),
            lost=len((set(before_by_gt) - set(after_by_gt)) & indices),
            paired_error_before_m=sum(float(before_error[before_by_gt[j], j]) for j in sorted(common)),
            paired_error_after_m=sum(float(after_error[after_by_gt[j], j]) for j in sorted(common)),
            paired_better=sum(bool(delta < -1e-8) for delta in change),
            paired_worse=sum(bool(delta > 1e-8) for delta in change),
            corrected_baseline_matches=len(moved))}
        for arm, objects, values in zip(ARMS, predictions, results, strict=True):
            errors, pairs, duplicate_ids, one_meter = values
            selected = [(i, j) for i, j in pairs.items() if j in indices]
            counts = dict(gt=len(indices), tp=len(selected), within_1m=len(one_meter & indices),
                          error_m=sum(float(errors[i, j]) for i, j in selected))
            if subject in ('all', 'car'):
                counts['pred'] = len(objects) if subject == 'all' else sum(obj['category'] == 'car' for obj in objects)
                counts['duplicates'] = len(duplicate_ids if subject == 'all' else duplicate_ids & car_ids)
            metrics[subject][arm] = counts
    duplicate_changes = {'added': sorted(after_dup - before_dup), 'removed': sorted(before_dup - after_dup)}
    sequence = []
    for objects, (_, pairs, _, _) in zip(predictions, results, strict=True):
        sequence.append(dict(predictions={METHOD: objects}, evaluation_only_official=truth,
                             metrics={METHOD: {'matches': [dict(prediction_index=i, truth_index=j) for i, j in pairs.items()]}}))
    return metrics, duplicate_changes, sequence


def summarize(counters):
    result = {}
    for key, n in counters.items():
        arm = key[-1]
        scores = {}
        if arm == 'paired':
            if n['common']:
                scores = dict(mean_paired_error_before_m=n['paired_error_before_m'] / n['common'],
                              mean_paired_error_after_m=n['paired_error_after_m'] / n['common'])
        else:
            scores = dict(recall=n['tp'] / n['gt'] if n['gt'] else None,
                          mean_error_m=n['error_m'] / n['tp'] if n['tp'] else None)
            if n['pred']:
                scores['precision'] = n['tp'] / n['pred']
                scores['F1'] = 2 * n['tp'] / (n['pred'] + n['gt'])
            if n['GT_observations'] + n['prediction_observations']:
                scores['IDF1'] = 2 * n['IDTP'] / (n['GT_observations'] + n['prediction_observations'])
        dest = result
        for name in key[:-1]:
            dest = dest.setdefault(name, {})
        dest[arm] = dict(counts=dict(n), **scores)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    source_manifest = DATA / 'manifest.json'
    manifest = read_json(source_manifest)
    comparison = SOURCE / 'comparison_complete.json'
    baseline = read_json(comparison)
    assert baseline['complete'] and manifest['expected_scenes'] == baseline['scenes'] == 99
    assert manifest['expected_frames'] == baseline['frames'] == 3943
    start = monotonic()
    disk_floor = 20 * 2**30
    if shutil.disk_usage(SOURCE).free < disk_floor:
        raise OSError('Less than 20 GiB available for experiment output')
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    sources = [Path(__file__), Path(vehicle_center.__file__)]
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    for path in sources:
        shutil.copy2(path, snapshot / path.name)
    requests = {}
    for scene in manifest['scenes']:
        path = Path(scene['request'])
        assert sha(path) == scene['request_sha256']
        requests[scene['scene']] = next(rows(path))
    origins = lidar_origins(requests)
    dump(out / 'protocol.json', dict(scenes=manifest['expected_scenes'], frames=manifest['expected_frames'],
        matching='same category, one-to-one, XY distance ≤3m; separately diagnose ≤1m',
        duplicate='unmatched predictions within 3m of any same-category labeled object',
        optimization='car XY compensation applied to completed S2_6 tracks; stored tracking and frontend replayed',
        evaluation_selection='recalculate original camera and distance gates independently after correction',
        seed=None, budget_s=300, storage_budget_bytes=64*2**20,
        input_sha256={str(path): sha(path) for path in (source_manifest, comparison, METADATA/'ego_pose.json',
                       METADATA/'calibrated_sensor.json', NEAR/'input_hashes.json')},
        source_sha256={str(path): sha(path) for path in sources}))
    totals, by_role, by_log = (defaultdict(Counter) for _ in range(3))
    by_scene, input_hashes = {}, {}
    near_hashes = read_json(NEAR / 'input_hashes.json')
    nframes = corrected_count = 0
    with gzip.open(out / 'by_frame.jsonl.gz', 'wt', encoding='utf-8') as output:
        for scene in manifest['scenes']:
            if monotonic() - start > 300 or shutil.disk_usage(out).free < disk_floor:
                raise RuntimeError('Experiment time or disk budget reached')
            name, log, role = scene['scene'], scene['log_token'], scene['role']['access_role']
            scene_root = SOURCE / name
            frame_path = scene_root / 'frames.jsonl.xz'
            if not frame_path.is_file():
                frame_path = scene_root / 'frames.jsonl.gz'
            label_path = SOURCE / 'evaluation' / f'{name}.jsonl.gz'
            near_path = NEAR / f'{name}.jsonl.gz'
            input_hashes[name] = {str(path): sha(path) for path in (frame_path, label_path, near_path)}
            assert input_hashes[name][str(frame_path)] == read_json(scene_root/'complete.json')['frames_sha256']
            assert input_hashes[name][str(label_path)] == read_json(SOURCE/'evaluation'/f'{name}_complete.json')['evaluation_sha256']
            assert all(input_hashes[name][path] == digest for path, digest in near_hashes[name].items()
                       if path in input_hashes[name])
            counts, sequences = defaultdict(Counter), defaultdict(list)
            frame_count = 0
            for frame, official, near in zip(rows(frame_path), rows(label_path), rows(near_path), strict=True):
                token = frame['sample_token']
                assert token == official['sample_token'] == near['sample_token']
                payload = frame['methods'][METHOD]
                original = payload['predictions']
                corrected, offsets = vehicle_center.compensate_predictions(payload, frame['views'], origins)
                for old, new in zip(original, corrected, strict=True):
                    assert {**new, 'center': old['center']} == old and new['center'][2:] == old['center'][2:]
                corrected_count += len(offsets)
                frame_output = dict(scene=name, token=token, frame=frame['frame_idx'],
                                    offsets={k: v.tolist() for k, v in offsets.items()}, ranges={})
                origin = np.asarray(frame['views']['CAM_FRONT']['camera_pose'])[:2, 3]
                for scope in ('front', 'front3', 'union6'):
                    cameras = {'front': ('CAM_FRONT',), 'front3': ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'),
                               'union6': tuple(frame['views'])}[scope]
                    visible = [[p for p in objects if any(in_view(p['center'], frame['views'][c]) for c in cameras)]
                               for objects in (original, corrected)]
                    truth = [obj for obj in official['evaluation_only_official'] if set(cameras).intersection(obj['visible_cameras'])]
                    for distance, receipt in (('full', official), ('near20', near)):
                        group = f'{scope}_{distance}'
                        if distance == 'near20':
                            truth = [obj for obj in truth if np.linalg.norm(obj['center'][:2] - origin) <= 20.0]
                            visible = [[p for p in arm if np.linalg.norm(p['center'][:2] - origin) <= 20.0] for arm in visible]
                        previous = receipt['result'][scope][METHOD]
                        metrics, duplicate_changes, seq = evaluate_frame(*visible, truth, previous, offsets)
                        frame_output['ranges'][group] = dict(metrics=metrics, duplicate_changes=duplicate_changes)
                        for subject, variants in metrics.items():
                            for arm, metrics_counts in variants.items():
                                counts[group, subject, arm].update(metrics_counts)
                        for arm, record in zip(ARMS, seq, strict=True):
                            sequences[group, arm].append(dict(record, frame_idx=frame['frame_idx'],
                                                              camera_timestamp_s=frame['render_timestamp_s']))
                output.write(json.dumps(frame_output, separators=(',', ':')) + '\n')
                frame_count += 1
            assert frame_count == scene['frames']
            for (group, arm), sequence in sequences.items():
                prepared = prepare_sequence(sequence, METHOD)
                counts[group, 'all', arm].update(identity_counts(prepared, 'all_gated')['counts'])
                counts[group, 'all', arm].update(return_diagnostics(prepared)['counts'])
            by_scene[name] = summarize(counts)
            for key, values in counts.items():
                totals[key].update(values)
                by_role[(role, *key)].update(values)
                by_log[(log, *key)].update(values)
            nframes += frame_count
            if len(by_scene) % 10 == 0 or len(by_scene) == 99:
                print(f'{len(by_scene)}/99 scenes, {nframes}/3943 frames', flush=True)
    assert nframes == 3943 and len(by_scene) == 99
    dump(out / 'scene_inputs.json', input_hashes)
    dump(out / 'by_scene.json', by_scene)
    dump(out / 'by_log.json', summarize(by_log))
    dump(out / 'summary.json', dict(scenes=len(by_scene), frames=nframes, logs=len({s['log_token'] for s in manifest['scenes']}),
        output_ids_equal_frames=nframes, corrected_predictions=corrected_count, elapsed_s=monotonic()-start,
        metrics=summarize(totals), by_role=summarize(by_role)))
    print(out)


if __name__ == '__main__':
    main()

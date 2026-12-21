"""Compare the optional vehicle center correction on the frozen nuScenes replay."""

import argparse
import gzip
import json
import lzma
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

import scripts.vehicle_center_replay_20261203 as previous
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scenegraph import vehicle_center


def rows(path):
    opener = lzma.open if path.suffix == '.xz' else gzip.open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def lidar_origins(request_path, geometry_path):
    request = next(rows(request_path))
    geometry = previous.read_json(geometry_path)
    tokens = {view['lidar'] for group in request['groups'] for view in group['views'].values()}
    origins = {}
    for token in tokens - {None}:
        sensor = request['sensors'][token]
        pose = geometry['poses'][sensor['ego_pose_token']]
        calibration = geometry['calibrations'][sensor['calibrated_sensor_token']]
        rotation = Rotation.from_quat(np.roll(pose['rotation'], -1))
        origins[token] = (rotation.apply(calibration['translation']) + pose['translation'])[:2]
    return origins


def score(frozen, original, corrected, annotations, offsets):
    ids = frozen['prediction_node_ids']
    predictions = [original[key] for key in ids]
    truth = [annotations[key] for key in frozen['GT_instance_tokens']]
    truth_xy = previous.array_xy(truth)
    before = cdist(previous.array_xy(predictions), truth_xy)
    after = cdist(previous.array_xy([corrected[key] for key in ids]), truth_xy)
    predicted_categories = np.asarray([item['category'] for item in predictions], dtype=str)
    truth_categories = np.asarray([item['category'] for item in truth], dtype=str)
    compatible = np.equal.outer(predicted_categories, truth_categories)
    before_pairs = previous.match(before, compatible, 3.0)
    after_pairs = previous.match(after, compatible, 3.0)
    assert before_pairs == {row['prediction_index']: row['truth_index'] for row in frozen['metrics']['matches']}
    before_targets, after_targets = set(before_pairs.values()), set(after_pairs.values())
    before_1m = set(previous.match(before, compatible, 1.0).values())
    after_1m = set(previous.match(after, compatible, 1.0).values())
    cars = {j for j, item in enumerate(truth) if item['category'] == 'car'}
    subjects = {'all_classes': set(range(len(truth))), 'car': cars}
    for state in ('static', 'dynamic', 'unknown'):
        subjects[f'{state}_car'] = {j for j in cars if truth[j]['attribute_motion'] == state}
    metrics = {}
    for name, targets in subjects.items():
        pairs = [(i, j) for i, j in before_pairs.items() if j in targets]
        moved = [(i, j) for i, j in pairs if ids[i] in offsets]
        metrics[name] = dict(
            gt=len(targets), matched_before=len(before_targets & targets), matched_after=len(after_targets & targets),
            gained=len((after_targets - before_targets) & targets), lost=len((before_targets - after_targets) & targets),
            matched_1m_before=len(before_1m & targets), matched_1m_after=len(after_1m & targets),
            paired=len(pairs), error_before_m=sum(float(before[i, j]) for i, j in pairs),
            error_after_m=sum(float(after[i, j]) for i, j in pairs), corrected_pairs=len(moved),
            corrected_error_before_m=sum(float(before[i, j]) for i, j in moved),
            corrected_error_after_m=sum(float(after[i, j]) for i, j in moved),
            better=sum(bool(after[i, j] < before[i, j] - 1e-8) for i, j in moved),
            worse=sum(bool(after[i, j] > before[i, j] + 1e-8) for i, j in moved),
        )
    metrics['all_classes'].update(predictions=len(ids), corrected_predictions=sum(key in offsets for key in ids))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--compensate', action='store_true', help='Apply visible-face compensation before scoring')
    args = parser.parse_args()
    frozen_run = experiment_directory('nuscenes', 'validation', previous.RUN_ID)
    frozen_protocol = frozen_run / 'protocol.json'
    scenes = previous.read_json(frozen_protocol)['scene_inputs']
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    sources = [Path(__file__), Path(previous.__file__), Path(vehicle_center.__file__)]
    for source in sources:
        shutil.copy2(source, snapshot / source.name)
    protocol = dict(compensation_enabled=args.compensate, threshold_m=3.0, diagnostic_threshold_m=1.0,
                    inputs=dict(path=str(frozen_protocol), sha256=previous.sha(frozen_protocol)),
                    scene_inputs=scenes, fixed_membership=True, random_seed=None,
                    source_sha256={source.name: previous.sha(snapshot / source.name) for source in sources})
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    totals = defaultdict(Counter)
    frame_count = 0
    with gzip.open(out / 'by_frame.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for scene in scenes:
            paths = {name: Path(entry['path']) for name, entry in scene['paths'].items()}
            for name, path in paths.items():
                if previous.sha(path) != scene['paths'][name]['sha256']:
                    raise ValueError(f'Frozen input changed: {path}')
            origins = lidar_origins(paths['request'], paths['geometry'])
            inputs = zip(rows(paths['frames']), rows(paths['evaluation']), rows(paths['near']), strict=True)
            for frame, official, near in inputs:
                assert frame['sample_token'] == official['sample_token'] == near['sample_token']
                payload = frame['methods']['S2_6']
                original = {item['node_id']: item for item in payload['predictions']}
                corrected, offsets = original, {}
                if args.compensate:
                    predictions, offsets = vehicle_center.compensate_predictions(payload, frame['views'], origins)
                    corrected = {item['node_id']: item for item in predictions}
                annotations = {item['instance_token']: item for item in official['evaluation_only_official']}
                scopes = {
                    'near20': near['result']['union6']['S2_6'],
                    'full_distance': dict(official['result']['union6']['S2_6'], GT_instance_tokens=list(annotations)),
                }
                evidence = {}
                for scope, frozen in scopes.items():
                    metrics = score(frozen, original, corrected, annotations, offsets)
                    evidence[scope] = metrics
                    for subject, counts in metrics.items():
                        for group in ('all', scene['role']):
                            totals[scope, group, subject].update(counts)
                stream.write(json.dumps(dict(scene=scene['scene'], sample_token=frame['sample_token'],
                                             offsets_xy_m={key: value.tolist() for key, value in offsets.items()},
                                             scopes=evidence), separators=(',', ':')) + '\n')
                frame_count += 1
            print(f"{scene['scene']}: {frame_count} frames evaluated", flush=True)
    scopes = {}
    for (scope, group, subject), metrics in totals.items():
        scopes.setdefault(scope, {}).setdefault(group, {})[subject] = dict(metrics)
    summary = dict(scenes=len(scenes), logs=len({item['log'] for item in scenes}), frames=frame_count, scopes=scopes)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()

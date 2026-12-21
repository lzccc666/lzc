"""Run the frozen following tasks on causal S2_6 histories and compare offsets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from conceptgraph.completion import follow_rule_20261124_experiment as follow
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory, resolve_project_path
from scripts.vehicle_center_geometry_20261208 import rows
from scripts.vehicle_center_navigation_20261208 import ARMS, OFFSETS, dump, jsonl, moved_center
from scripts.vehicle_center_replay_20261203 import read_json, sha


def histories(tasks, inputs, offsets):
    by_scene = defaultdict(list)
    for task in tasks:
        by_scene[task['scene']].append(task)
    for scene, queries in by_scene.items():
        source = inputs[scene]['paths']['frames']
        path = Path(source['path'])
        assert sha(path) == source['sha256']
        last_frame = max(task['issue_frame_idx'] for task in queries)
        frames = [frame for frame in rows(path) if frame['frame_idx'] <= last_frame]
        for task in queries:
            variants = {arm: [] for arm in ARMS}
            measurement_offsets = {}
            for frame in frames:
                stamp = frame['render_timestamp_s']
                if frame['frame_idx'] > task['issue_frame_idx'] or stamp > task['issue_time_s']:
                    continue
                raw = []
                corrected = []
                shifts = offsets[scene, frame['sample_token']]
                for obj in frame['methods']['S2_6']['predictions']:
                    timestamp = obj.get('state_last_measurement_timestamp_s', obj.get('timestamp_s'))
                    if timestamp is None or timestamp > task['issue_time_s']:
                        continue
                    record = {field: obj[field] for field in ('node_id', 'category', 'center')}
                    record['extent'] = obj.get('extent')
                    record['measurement_timestamp_s'] = timestamp
                    raw.append(record)
                    key = (obj['node_id'], timestamp)
                    if obj['node_id'] in shifts:
                        measurement_offsets[key] = shifts[obj['node_id']]
                    offset = measurement_offsets.get(key)
                    corrected.append(dict(record, center=moved_center(record['center'], offset)) if offset is not None else record)
                for arm, objects in zip(ARMS, (raw, corrected), strict=True):
                    variants[arm].append(dict(frame_idx=frame['frame_idx'], timestamp_s=stamp, objects=objects))
            yield {arm: dict(task, prediction_history=history) for arm, history in variants.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if shutil.disk_usage(PROJECT_ROOT).free < 20 * 1024**3:
        raise OSError('Less than 20 GiB available')
    source = follow.DATA / 'method_inputs.jsonl'
    tasks = list(jsonl(source))
    offsets_path = OFFSETS / 'by_frame.jsonl.gz'
    offsets = {(item['scene'], item['sample_token']): item['offsets_xy_m'] for item in rows(offsets_path)}
    input_protocol = OFFSETS / 'protocol.json'
    scenes = {item['scene']: item for item in read_json(input_protocol)['scene_inputs']}
    evidence = list(histories(tasks, scenes, offsets))
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    local_sources = [Path(__file__), Path(follow.__file__), PROJECT_ROOT / 'conceptgraph/navigation/follow_rule_20261124.py']
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    for path in local_sources:
        shutil.copy2(path, snapshot / path.name)
    labels = follow.REFERENCE / 'evaluation_only/task_candidates.jsonl'
    truth = follow.REFERENCE / 'evaluation_only/official_selected_frames.jsonl'
    witnesses = [resolve_project_path(row['witness']['path']) for row in jsonl(labels) if 'witness' in row]
    maps = [PROJECT_ROOT / 'dataset/nuscenes_map_expansion/expansion' / f'{location}.json'
            for location in sorted({task['map_location'] for task in tasks})]
    metadata = PROJECT_ROOT / 'dataset/raw/nuscenes_trainval/v1.0-trainval'
    dump(out / 'protocol.json', dict(tasks=len(tasks), arms=ARMS, random_seed=None,
        sources={str(path): sha(path) for path in local_sources},
        inputs={str(path): sha(path) for path in [source, offsets_path, input_protocol, labels, truth, *witnesses, *maps,
                                                metadata / 'category.json', metadata / 'instance.json']},
        frames={name: scenes[name]['paths']['frames'] for name in sorted({task['scene'] for task in tasks})},
        policy=follow.POLICY, arms_difference='causal center offsets keyed by node and measurement timestamp'))
    results = {}
    for arm in ARMS:
        arm_out = out / arm
        arm_out.mkdir()
        inputs = [item[arm] for item in evidence]
        predictions = [follow.infer(task) for task in inputs]
        follow.jsonl(arm_out / 'predictions.jsonl', predictions)
        with TemporaryDirectory() as tmp:
            storage = Path(tmp)
            report = storage / 'report'
            report.mkdir()
            follow.jsonl(storage / 'method_inputs.jsonl', inputs)
            # Keep the frozen evaluator and route all writes to this arm's outputs.
            with patch.multiple(follow, DATA=storage, REPORT=report, read=lambda path: read_json(resolve_project_path(path)),
                                experiment_directory=lambda *_: arm_out):
                follow.evaluate()
        results[arm] = dict(predictions={item['task_id']: item for item in predictions},
                            evaluation=read_json(arm_out / 'summary.json'))
    changes = Counter()
    for item in evidence:
        a, b = (results[arm]['predictions'][item[arm]['task_id']] for arm in ARMS)
        changes.update(adjusted_history=item['baseline']['prediction_history'] != item['compensated']['prediction_history'],
                       target_changed=a['selected_node_id'] != b['selected_node_id'],
                       status_changed=a['status'] != b['status'],
                       trajectory_changed=a['predicted_states'] != b['predicted_states'])
    dump(out / 'summary.json', dict(tasks=len(tasks), changes=changes,
         results={arm: results[arm]['evaluation'] for arm in ARMS}))
    print(dict(changes))


if __name__ == '__main__':
    main()

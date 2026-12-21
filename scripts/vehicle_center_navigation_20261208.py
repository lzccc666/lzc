"""Replay navigation with and without the frozen visible-surface offsets."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np

from conceptgraph.completion import nu_task_replay_20261125 as task_replay
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.navigation.single8_task_20261125 import select
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory, resolve_project_path
from scripts.vehicle_center_geometry_20261208 import rows
from scripts.vehicle_center_replay_20261203 import read_json, sha


VALIDATION = experiment_directory('nuscenes', 'validation', 'nuscenes_selected99_single8_local_v1').parent
OFFSETS = VALIDATION / 'vehicle_center_geometry_motion_groups_20261208_v1'
TASKS = PROJECT_ROOT / 'dataset/processed/nu_task_single8_20261125_v1'
PLANNER = PROJECT_ROOT / 'dataset/processed/navstage2_20261124_v2'
NAVBENCH = PROJECT_ROOT / 'dataset/processed/navbench_stage1_20261124_v1'
ARMS = ('baseline', 'compensated')


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_frames(tasks, inputs):
    required = defaultdict(set)
    for task in tasks:
        required[task['scene']].add(task['sample_token'])
    for scene, tokens in required.items():
        source = inputs[scene]['paths']['frames']
        path = Path(source['path'])
        assert sha(path) == source['sha256'], path
        seen = set()
        for frame in rows(path):
            token = frame['sample_token']
            if token in tokens:
                assert frame['scene'] == scene and token not in seen
                seen.add(token)
                yield frame
        assert seen == tokens


def moved_center(center, offset):
    return (np.asarray(center[:2]) + offset).tolist() + list(center[2:])


def adjusted_payload(payload, offsets):
    predictions = [dict(p, center=moved_center(p['center'], offsets[p['node_id']]))
                   if p['node_id'] in offsets else p for p in payload['predictions']]
    nodes = [dict(n, center_world_m=moved_center(n['center_world_m'], offsets[n['node_id']]))
             if n['node_id'] in offsets else n for n in payload['nodes']]
    return predictions, nodes


def selection(tasks, frames, offsets, out):
    by_sample = defaultdict(list)
    for task in tasks:
        by_sample[task['scene'], task['sample_token']].append(task)
    answer_file = TASKS / 'evaluation_only/task_labels.jsonl'
    truth_file = TASKS / 'evaluation_only/frame_truth.jsonl'
    answers = {r['task_id']: r for r in jsonl(answer_file)}
    truth = {(r['protocol'], r['scene'], r['original_frame_idx']): r['objects'] for r in jsonl(truth_file)}
    historical = {}
    for channel in ('retrieval', 'confirmation'):
        directory = VALIDATION / f'nu_task_selected99_20261126_{channel}_local_v1'
        for scene in {task['scene'] for task in tasks}:
            for row in jsonl(directory / scene / 'evaluation.jsonl'):
                if row['method'] == 'S2_6':
                    historical[channel, row['task_id']] = row
    totals, paired = defaultdict(Counter), defaultdict(Counter)
    with gzip.open(out / 'selection_by_task.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for frame in frames:
            key = frame['scene'], frame['sample_token']
            payload = frame['methods']['S2_6']
            variants = dict(baseline=(payload['predictions'], payload['nodes']),
                            compensated=adjusted_payload(payload, offsets[key]))
            front = frame['views']['CAM_FRONT']
            pose = np.asarray(front['camera_pose'])
            for task in by_sample[key]:
                assert abs(task['camera_timestamp_s'] - front['camera_timestamp_s']) <= 1e-6
                protocol, task_id = task['protocol'], task['task_id']
                objects = truth[protocol, frame['scene'], task['original_frame_idx']]
                answer = answers[task_id]
                record = dict(task_id=task_id, scene=key[0], sample_token=key[1],
                              protocol=protocol, has_offset=bool(offsets[key]), channels={})
                for arm, (predictions, nodes) in variants.items():
                    scopes = task_replay.POLICY['scopes'][protocol]
                    records = [node for node in nodes if any(task_replay.visible(node['center_world_m'], frame['views'][camera])
                                                             for camera in scopes)]
                    positions = [dict(category=node['category'], center=node['center_world_m']) for node in records]
                    matches = object_frame_metrics(positions, objects, threshold_m=3.0)['matches']
                    identities = {records[m['prediction_index']]['original_index']: objects[m['truth_index']]['instance_token']
                                  for m in matches}
                    positive = answer['label_status'] == 'scorable' and answer['positive']
                    negative = answer['label_status'] == 'scorable' and not answer['positive']
                    accepted = set(answer['acceptable_instances'])
                    for channel in ('retrieval', 'confirmation'):
                        result = select(protocol, task['query_text'], records, predictions, pose,
                                        frame['frame_idx'], frame['render_timestamp_s'], confirmed=channel == 'confirmation')
                        index = result['selected_original_index']
                        identity = identities.get(index)
                        correct = identity in accepted if positive else None
                        covered = bool(accepted.intersection(identities.values())) if positive else None
                        if arm == 'baseline':
                            previous = historical[channel, task_id]
                            assert (index, identity, correct, covered) == (previous['selected_original_index'],
                                previous['selected_identity'], previous['selected_correct'], previous['target_in_visible_map']), task_id
                        record['channels'].setdefault(channel, {})[arm] = dict(
                            selected_node_id=result['selected_source_node_id'], selected_identity=identity,
                            status=result['status'], correct=correct, covered=covered,
                            false_selection=bool(negative and index is not None))
                        totals[channel, arm].update(tasks=1, positive=int(positive), negative=int(negative),
                            pending=int(not positive and not negative), selected=int(index is not None),
                            correct=int(bool(correct)), covered=int(bool(covered)), false_selection=int(negative and index is not None))
                for channel, arms in record['channels'].items():
                    a, b = (arms[name] for name in ARMS)
                    paired[channel].update(node_changed=int(a['selected_node_id'] != b['selected_node_id']),
                        identity_changed=int(a['selected_identity'] != b['selected_identity']),
                        correct_gain=int(bool(b['correct']) and not a['correct']),
                        correct_loss=int(bool(a['correct']) and not b['correct']),
                        false_gain=int(b['false_selection'] and not a['false_selection']),
                        false_loss=int(a['false_selection'] and not b['false_selection']))
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    summary = {channel: {**{arm: dict(totals[channel, arm]) for arm in ARMS}, 'paired': dict(counts)}
               for channel, counts in paired.items()}
    assert all(item[arm]['tasks'] == len(tasks) for item in summary.values() for arm in ARMS)
    return summary


def prepare_planning_tasks(tasks, frames):
    by_sample = {(frame['scene'], frame['sample_token']): frame for frame in frames}
    for task in tasks:
        frame = by_sample[task['scene'], task['sample_token']]
        front = frame['views']['CAM_FRONT']
        assert task['camera_token'] == front['camera_token'] and task['issue_frame_idx'] == frame['frame_idx']
        assert abs(task['prediction_frame']['camera_timestamp_s'] - front['camera_timestamp_s']) <= 1e-6
        # The approach benchmark defines front-camera targets. The planner's
        # obstacle polygons require a measured, positive 3D extent.
        objects = [p for p in frame['methods']['S2_6']['predictions'] if p.get('extent') is not None
                   and np.isfinite(p['extent']).all() and np.all(np.asarray(p['extent']) > 0)
                   and task_replay.visible(p['center'], front)]
        yield dict(task, prediction_frame=dict(task['prediction_frame'], objects=objects, edges=[]))


def planning(tasks, frames, offsets, out):
    from shapely.geometry import Point, shape
    from shapely.ops import unary_union

    from conceptgraph.completion.reference_reachability_audit import audit_body_rows, audit_control_rows
    from conceptgraph.navigation.navstage2_20261124 import MethodMap, run_task
    from conceptgraph.nuscenes.benchmark_ground_truth import associate_nodes

    manifest = read_json(PLANNER / 'manifest.json')
    for path, digest in manifest['evaluation_only_sha256'].items():
        assert sha(resolve_project_path(path)) == digest
    labels = {r['task_id']: r for r in jsonl(NAVBENCH / 'evaluation_only/conditional_reference_labels.jsonl')}
    certs = {r['certificate_id']: r for r in jsonl(NAVBENCH / 'evaluation_only/certificates.jsonl')}
    official_path = next(resolve_project_path(p) for p in manifest['evaluation_only_sha256']
                         if p.endswith('evaluation_only_frames.jsonl'))
    official = {(r['scene'], r['frame_idx']): r['objects'] for r in jsonl(official_path)}
    maps, contexts = {}, {}
    totals, paired = defaultdict(Counter), Counter()
    with gzip.open(out / 'planning_by_task.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for i, task in enumerate(prepare_planning_tasks(tasks, frames)):
            location, task_id = task['map_location'], task['task_id']
            if location not in maps:
                maps[location] = MethodMap(location)
            key = task['scene'], task['sample_token']
            shifts = offsets[key]
            objects = task['prediction_frame']['objects']
            adjusted = [dict(p, center=moved_center(p['center'], shifts[p['node_id']]))
                        if p['node_id'] in shifts else p for p in objects]
            variants = dict(baseline=objects, compensated=adjusted)
            arms = {}
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                prediction_frame = dict(task['prediction_frame'], objects=variants[arm])
                arms[arm] = run_task(dict(task, prediction_frame=prediction_frame), maps[location])
            label = labels[task_id]
            accepted = set(label['source_query']['accepted_instance_tokens'])
            subject = task['scene'], task['issue_frame_idx']
            evidence = {}
            for arm in ARMS:
                result = arms[arm]
                matches = associate_nodes(variants[arm], official[subject], maximum_distance_m=3.0,
                                          ambiguity_margin_m=.5)['matches']
                identities = {m['node_id']: m['instance_token'] for m in matches}
                identity = identities.get(result['selected_node_id'])
                states = result['predicted_rows']
                correct = identity in accepted
                body_clear = control_valid = terminal_near = False
                if states:
                    context_path = resolve_project_path(certs[label['certificate_ids'][0]]['artifacts']['static_context']['path'])
                    if context_path not in contexts:
                        context = read_json(context_path)
                        road, lanes = shape(context['drivable_geojson']), shape(context['lane_union_geojson'])
                        footprints = {o['instance_token']: shape(o['polygon_geojson']) for o in context['objects']}
                        contexts[context_path] = (road, lanes, footprints, unary_union(list(footprints.values())))
                    road, lanes, footprints, obstacles = contexts[context_path]
                    body_clear = not audit_body_rows(states, manifest['vehicle'], road, lanes, obstacles)
                    control_valid = not audit_control_rows(states, manifest['vehicle'], np.asarray(task['rear_axle_reference_world_pose']))
                    hold = states[-21:]
                    points = [Point(row['state']['x'], row['state']['y']) for row in hold]
                    terminal_near = len(hold) == 21 and any(all(2.0 <= footprints[k].distance(p) <= 8.0 for p in points)
                                                             for k in accepted.intersection(footprints))
                evidence[arm] = dict(assigned_identity=identity, correct_target=correct, body_clear=body_clear,
                    control_valid=control_valid, terminal_2_to_8_m=terminal_near,
                    correct_clear_near_route=bool(correct and body_clear and control_valid and terminal_near), **result)
                totals[arm].update(tasks=1, route=int(bool(states)), correct_target=int(correct),
                    body_clear=int(body_clear), control_valid=int(control_valid), terminal_2_to_8_m=int(terminal_near),
                    correct_clear_near_route=int(evidence[arm]['correct_clear_near_route']),
                    candidate_target_covered=int(any(identities.get(c['node_id']) in accepted for c in result['semantic_candidates'])))
            a, b = (evidence[name] for name in ARMS)
            paired.update(adjusted_input=int(objects != adjusted), selection_changed=int(a['selected_node_id'] != b['selected_node_id']),
                status_changed=int(a['status'] != b['status']), route_changed=int(a['predicted_rows'] != b['predicted_rows']))
            stream.write(json.dumps(dict(task_id=task_id, scene=key[0], arms=evidence), ensure_ascii=False, allow_nan=False) + '\n')
            if (i + 1) % 10 == 0:
                print(f'Planning {i + 1}/{len(tasks)}', flush=True)
    return {**{arm: dict(totals[arm]) for arm in ARMS}, 'paired': dict(paired)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selection', 'planning'))
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if shutil.disk_usage(PROJECT_ROOT).free < 20 * 1024**3:
        raise OSError('Less than 20 GiB available')
    start = monotonic()
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    offsets_path = OFFSETS / 'by_frame.jsonl.gz'
    protocol_path = OFFSETS / 'protocol.json'
    inputs = {item['scene']: item for item in read_json(protocol_path)['scene_inputs']}
    offsets = {(item['scene'], item['sample_token']): item['offsets_xy_m'] for item in rows(offsets_path)}
    task_path = TASKS / 'method_tasks.jsonl' if args.stage == 'selection' else PLANNER / 'method_inputs.jsonl'
    tasks = list(jsonl(task_path))
    local_sources = [Path(__file__), PROJECT_ROOT / 'conceptgraph/navigation/single8_task_20261125.py',
                     PROJECT_ROOT / 'conceptgraph/navigation/navstage2_20261124.py']
    dependent_inputs = [TASKS / 'evaluation_only/task_labels.jsonl', TASKS / 'evaluation_only/frame_truth.jsonl']
    if args.stage == 'planning':
        dependent_inputs = [PLANNER / 'manifest.json', *[resolve_project_path(p)
                            for p in read_json(PLANNER / 'manifest.json')['evaluation_only_sha256']]]
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    for source in local_sources:
        shutil.copy2(source, snapshot / source.name)
    dump(out / 'protocol.json', dict(stage=args.stage, tasks=len(tasks), arms=ARMS, random_seed=None,
        input_sha256={str(path): sha(path) for path in [offsets_path, protocol_path, task_path, *dependent_inputs]},
        source_sha256={str(path): sha(path) for path in local_sources},
        scenes={name: inputs[name]['paths']['frames'] for name in sorted({task['scene'] for task in tasks})},
        evaluation='offline recorded-frame replay', arms_difference='frozen car XY offsets', GPU_calls=0, Qwen_calls=0))
    execute = selection if args.stage == 'selection' else planning
    result = execute(tasks, load_frames(tasks, inputs), offsets, out)
    dump(out / 'summary.json', dict(tasks=len(tasks), scenes=len({task['scene'] for task in tasks}),
                                   seconds=monotonic() - start, metrics=result))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

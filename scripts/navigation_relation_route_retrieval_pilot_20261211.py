"""Run the paired relation ablation on three prespecified retrieval scenes."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from shapely.geometry import shape

from conceptgraph.completion.reference_regions import RegionPolicy, load_reference_prior, make_context
from conceptgraph.nuscenes.benchmark_ground_truth import associate_nodes, official_category
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scripts.preprocess_nuscenes_to_minimal import build_transform
from scripts import navigation_relation_route_ablation_20261211 as evaluation
from scripts.vehicle_center_navigation_20261208 import (
    OFFSETS, PLANNER, TASKS, VALIDATION, dump, jsonl, load_frames, prepare_planning_tasks, read_json, sha,
)
from scripts.vehicle_center_selected99_20261208 import DATA, METADATA, rows


def retained_tasks(cohort, source_path, labels):
    all_positives = [t for t in jsonl(source_path) if t['scene'] in cohort
                     and labels[t['task_id']]['label_status'] == 'scorable' and labels[t['task_id']]['positive']
                     and evaluation.single8.parse_query(t['query_text'])['relation'] in evaluation.single8.INCLUDES]
    assert len(all_positives) == 215
    scenes = sorted({t['scene'] for t in all_positives})[:3]
    selected = [t for t in all_positives if t['scene'] in scenes]
    assert scenes == ['scene-0012', 'scene-0013', 'scene-0016'] and len(selected) == 26
    return scenes, sorted(selected, key=lambda t: (t['scene'], t['original_frame_idx'], t['task_id']))


def build_provenance(tasks, frames, requests):
    needed = {(t['scene'], t['sample_token']) for t in tasks}
    bindings = {}
    all_reqs = {name: next(rows(path)) for name, path in requests.items()}
    for name, req in all_reqs.items():
        for group in req['groups']:
            key = name, group['sample_token']
            if key in needed:
                token = group['views']['CAM_FRONT']['camera']
                bindings[key] = (group, req['sensors'][token])
    assert set(bindings) == needed
    ego_tokens = {s['ego_pose_token'] for _, s in bindings.values()}
    poses = {}
    for p in iter_records(METADATA / 'ego_pose.json'):
        if p['token'] in ego_tokens:
            poses[p['token']] = p
            if len(poses) == len(ego_tokens):
                break
    assert set(poses) == ego_tokens
    calibrations = {p['token']: p for p in iter_records(METADATA / 'calibrated_sensor.json')}
    logs = {r['token']: r['location'] for r in iter_records(METADATA / 'log.json')}
    prepared, provenance = [], {}
    maximum_camera_transform_error = 0.
    for task in tasks:
        scene, sample = task['scene'], task['sample_token']
        group, sensor = bindings[scene, sample]
        frame = frames[scene, sample]
        front = frame['views']['CAM_FRONT']
        assert (sensor['token'] == front['camera_token'] == task.get('source_camera_token', sensor['token'])
                and frame['frame_idx'] == task['original_frame_idx']
                and math.isclose(sensor['timestamp_us']/1e6, task['camera_timestamp_s'], rel_tol=0, abs_tol=1e-6)
                and math.isclose(sensor['timestamp_us']/1e6, front['camera_timestamp_s'], rel_tol=0, abs_tol=1e-6))
        p, c = poses[sensor['ego_pose_token']], calibrations[sensor['calibrated_sensor_token']]
        rear = build_transform(p['translation'], p['rotation'])
        pose_error = float(np.max(np.abs(rear @ build_transform(c['translation'], c['rotation']) - np.asarray(front['camera_pose']))))
        maximum_camera_transform_error = max(maximum_camera_transform_error, pose_error)
        assert pose_error <= 1e-8
        loc = logs[all_reqs[scene]['log_token']]
        prepared.append(dict(task_id=task['task_id'], instruction=task['query_text'], scene=scene,
            issue_frame_idx=frame['frame_idx'], map_location=loc, sample_token=sample, camera_token=sensor['token'],
            rear_axle_reference_world_pose=rear.tolist(), rear_axle_yaw_rad=math.atan2(rear[1,0], rear[0,0]),
            initial_speed_mps=0., initial_steering_rad=0.,
            prediction_frame=dict(camera_pose=front['camera_pose'], camera_timestamp_s=front['camera_timestamp_s'],
                                  frame_idx=frame['frame_idx'])))
        provenance[scene, sample] = dict(scene=scene, sample_token=sample, frame_idx=frame['frame_idx'], map_location=loc,
            ego_pose_token=p['token'], rear_axle_pose=rear.tolist(), camera_pose=front['camera_pose'],
            camera_token=sensor['token'], camera_timestamp_s=sensor['timestamp_us']/1e6,
            sample_timestamp_s=group['official_sample_timestamp_us']/1e6)
    return prepared, provenance, maximum_camera_transform_error


def annotations(samples):
    target = defaultdict(list)
    for annotation in iter_records(METADATA / 'sample_annotation.json'):
        if annotation['sample_token'] in samples:
            target[annotation['sample_token']].append(annotation)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='navigation_relation_route_retrieval_pilot_20261211_v1')
    args = parser.parse_args()
    started = monotonic()
    query_path = TASKS / 'method_tasks.jsonl'
    labels_path = TASKS / 'evaluation_only/task_labels.jsonl'
    truth_path = TASKS / 'evaluation_only/frame_truth.jsonl'
    cohort_path = VALIDATION / 'selected69_range50_20261210_v1/protocol.json'
    frames_protocol = OFFSETS / 'protocol.json'
    scene_manifest = DATA / 'manifest.json'
    planner_manifest = PLANNER / 'manifest.json'
    labels = {r['task_id']: r for r in jsonl(labels_path)}
    scenes, tasks = retained_tasks(set(read_json(cohort_path)['kept_scenes']), query_path, labels)
    requests = {s['scene']: Path(s['request']) for s in read_json(scene_manifest)['scenes'] if s['scene'] in scenes}
    request_hashes = {Path(s['request']): s['request_sha256'] for s in read_json(scene_manifest)['scenes'] if s['scene'] in scenes}
    assert all(sha(path) == digest for path, digest in request_hashes.items())
    inputs = {r['scene']: r for r in read_json(frames_protocol)['scene_inputs']}
    output = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    snapshot = output / 'source_snapshot'
    snapshot.mkdir()
    sources = [Path(__file__), Path(evaluation.__file__), Path(evaluation.planner.__file__),
               Path(evaluation.single8.__file__)]
    for s in sources:
        shutil.copy2(s, snapshot / s.name)
    files = [query_path, labels_path, truth_path, cohort_path, frames_protocol, scene_manifest, planner_manifest,
             *requests.values(), *[METADATA / name for name in ('log.json', 'calibrated_sensor.json', 'ego_pose.json', 'sample_annotation.json')]]
    dump(output / 'protocol.json', dict(
         cohort_rule='all scorable directional positive queries in the first 3 scene IDs with positive directional queries from the fixed 69',
         task_ids=[t['task_id'] for t in tasks], scenes=scenes, seed=evaluation.planner.POLICY['seed'],
         planner=evaluation.planner.POLICY,
         arms=dict(with_edges='existing S2_6 stored 12m single8 edges', without_edges='skip directional filtering; no geometry fallback'),
         frozen_input='same measured front-visible predicted objects, frozen original direction queries, raw camera-time rear axle at rest, frozen maps',
         audit='frozen accepted identity set plus same-sample all-object footprint, drivable-and-lane coverage, vehicle control, 2-8m terminal hold',
         planned_budget_s=300, artifact_budget_bytes=10_000_000,
         input_sha256={str(path): sha(path) for path in files},
         source_sha256={str(path): sha(path) for path in sources}, scene_frames={s:inputs[s]['paths']['frames'] for s in scenes}))
    print('Frozen cohort:', scenes, len(tasks), flush=True)
    frames = list(load_frames(tasks, inputs))
    frames_by_sample = {(f['scene'], f['sample_token']): f for f in frames}
    prepared, provenance, pose_error = build_provenance(tasks, frames_by_sample, requests)
    dump(output / 'pose_and_frame_provenance.json', list(provenance.values()))
    official = annotations({t['sample_token'] for t in tasks})
    print('Loaded contexts for', len(official), 'samples', flush=True)
    truth = {(r['protocol'], r['sample_token']): r['objects'] for r in jsonl(truth_path) if r['scene'] in scenes}
    supported = {t['task_id']: t for t in tasks}
    priors = {loc: load_reference_prior(loc) for loc in sorted({p['map_location'] for p in provenance.values()})}
    contexts = {}
    context_index = []
    context_dir = output / 'evaluation_only'
    context_dir.mkdir()
    for key, source in provenance.items():
        scene, sample = key
        loc = source['map_location']
        data, road, lanes, obstacles = make_context(priors[loc], source, official[sample], RegionPolicy())
        footprints = {o['instance_token']: shape(o['polygon_geojson']) for o in data['objects']}
        contexts[sample] = road, lanes, footprints, obstacles
        context_path = context_dir / f"{scene}_{source['frame_idx']:04d}.json"
        dump(context_path, data)
        context_index.append(dict(scene=scene, sample_token=sample, frame_idx=source['frame_idx'],
                                  path=str(context_path), sha256=sha(context_path),
                                  official_boxes_in_scope=len(footprints), raw_official_boxes=len(official[sample])))
    dump(output / 'evaluation_context_index.json', context_index)

    def audit_inputs(task, common_map, needs_context):
        label = labels[task['task_id']]
        sample, loc = task['sample_token'], task['map_location']
        accepted = set(label['acceptable_instances'])
        # Use the same protocol-scoped object set as the retrieval labels for
        # identity. The independent collision audit uses all official boxes.
        instances = truth[supported[task['task_id']]['protocol'], sample]
        assert accepted.issubset({p['instance_token'] for p in instances})
        assert accepted.issubset({p['instance_token'] for p in official[sample]})
        matches = associate_nodes(task['prediction_frame']['objects'], instances,
                                  maximum_distance_m=3.0, ambiguity_margin_m=.5)['matches']
        identities = {m['node_id']: m['instance_token'] for m in matches}
        assert priors[loc]['sha256'] == common_map.sha256
        return accepted, identities, contexts[sample]


    vehicle = read_json(planner_manifest)['vehicle']
    totals, pairs = evaluation.replay(prepare_planning_tasks(prepared, frames), frames_by_sample, output, audit_inputs, vehicle)
    summary = dict(tasks=len(tasks), scenes=scenes, arms=totals, paired=pairs,
                   cohort_only_scorable_positive=True, maximum_camera_pose_rebuild_error=pose_error,
                   sample_count=len(provenance), generated_audit_contexts=len(context_index), seconds=monotonic() - started)
    dump(output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

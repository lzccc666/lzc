"""Freeze map-derived straight goals and replay one distance-free driver command."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
from statistics import median
from time import monotonic

from shapely import wkb
from shapely.geometry import Point

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump, sha
from conceptgraph.completion.reference_regions import object_polygon
from conceptgraph.navigation.continuous_lane_trajectory_20261211 import audit_continuous, smooth_audit
from conceptgraph.navigation.lane_instruction_replay_20261211 import heading, proposal, run_proposal
from conceptgraph.navigation.navstage2_20261124 import prediction_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, angle_difference
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from scripts.lane_smooth_batch_20261211 import prior, append_json
from scripts.prepare_follow_ground_truth_20261211 import SOURCE, SOURCE_DATA, load, request
from scripts.vehicle_center_navigation_20261208 import load_frames, jsonl


COMMAND = '沿当前车道继续直行。'
ACTION = 'keep_lane_forward'
INTENT = {'action': ACTION, 'distance_m': None}
FRAMES = (5, 10, 15, 20, 25, 30)
BUDGET = 3.
MAX_WALL_S = 480.
MAX_BYTES = 100_000_000
MAX_EXAMPLES = 100
TERMINAL_INSET_M = VehicleSpec().front_from_rear_axle_m + .5
GOAL_RULE = ('Keep the current compatible ordinary lane, aim one front overhang plus 0.5 m before its mapped end; '
             'the local plan ends there without implying a stop. Require at least 5 m progress and exclude '
             'segments with more than 65 m remaining from this replay budget.')


def natural_goal(start, map_prior):
    point = Point(start.x, start.y)
    matches = []
    for index in map_prior.index.query(point, predicate='within'):
        token = map_prior.tokens[index]
        if map_prior.lanes[token]['lane_type'] != 'lane':
            continue
        line = map_prior.lines[token]
        arc = line.project(point)
        tangent = heading(line, arc)
        error = abs(angle_difference(start.yaw_rad, tangent))
        if error <= math.radians(30):
            matches.append((line.distance(point), error, token, arc))
    if not matches:
        return None
    _, _, token, arc = min(matches)
    line = map_prior.lines[token]
    target = line.length - TERMINAL_INSET_M
    projection = line.interpolate(arc)
    tangent = heading(line, arc)
    residual = (start.x-projection.x)*math.cos(tangent) + (start.y-projection.y)*math.sin(tangent)
    if abs(residual) > .5 or not 5. <= target-arc <= 65.:
        return None
    return dict(proposal([token], line, target), requested_distance_m=None,
                terminal_policy='current_lane_end_inset', terminal_inset_m=TERMINAL_INSET_M,
                start_arc_m=arc, goal_arc_m=target)


def plan(start, map_prior, goal, obstacles):
    try:
        raw = run_proposal(start, map_prior, goal, obstacles, BUDGET)
        if not raw.states:
            return None, raw.failure
        states, curve, audit = smooth_audit(raw.states, map_prior, goal, obstacles)
    except ValueError as error:
        return None, str(error)
    if not audit['passed']:
        return None, audit['reason']
    return (states, curve, audit), None


def freeze_frame(payload):
    task, labels = payload
    map_prior = prior(task['map_location'])
    start = VehicleState(**task['start'])
    goal = natural_goal(start, map_prior)
    if goal is None:
        return task, None, 'no_map_goal'
    obstacles = [object_polygon(label) for label in labels]
    witness, failure = plan(start, map_prior, goal, obstacles)
    if witness is None:
        return task, None, failure
    states, curve, audit = witness
    return task, dict(goal=goal, states=list(map(asdict, states)), curve=curve, audit=audit,
                      obstacles=[o.wkb_hex for o in obstacles], map_sha256=map_prior.digest), None


def check_budget(began, index_file):
    if (monotonic()-began > MAX_WALL_S or index_file.tell() > MAX_BYTES
            or shutil.disk_usage(ROOT).free < 20*1024**3):
        raise RuntimeError('replay resource limit reached')


def freeze(data, workers):
    began = monotonic()
    cohort = experiment_directory('nuscenes','validation','selected69_range50_20261210_v1')/'protocol.json'
    manifest = SOURCE_DATA/'manifest.json'
    scenes = set(load(cohort)['kept_scenes'])
    manifest_rows = {r['scene']:r for r in load(manifest)['scenes'] if r['scene'] in scenes}
    groups = [(scene, r['log_token'], group['frame_idx'], group['sample_token'])
              for scene, value in sorted(manifest_rows.items()) for r in [request(value)]
              for group in r['groups'] if group['frame_idx'] in FRAMES]
    ids = {g[3] for g in groups}
    sample_path, pose_path, annotation_path, log_path = [ref.META/f'{name}.json' for name in
                                                         ('sample_data','ego_pose','sample_annotation','log')]
    sensors = {r['sample_token']:r for r in iter_records(sample_path)
               if r['sample_token'] in ids and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    pose_ids = {r['ego_pose_token'] for r in sensors.values()}
    poses = {r['token']:r for r in iter_records(pose_path) if r['token'] in pose_ids}
    locations = {r['token']:r['location'] for r in iter_records(log_path)}
    boxes = defaultdict(list)
    for row in iter_records(annotation_path):
        if row['sample_token'] in ids:
            boxes[row['sample_token']].append(row)
    tasks = []
    for scene, log, idx, sample in groups:
        pose = poses[sensors[sample]['ego_pose_token']]
        state = VehicleState(*pose['translation'][:2], ref.yaw(pose))
        tasks.append(dict(task_id=f'{scene}:f{idx}:straight-natural', task_type=ACTION,
                          scene=scene, frame_idx=idx, log_token=log, sample_token=sample,
                          map_location=locations[log], instruction=COMMAND, start=asdict(state),
                          issue_time_s=sensors[sample]['timestamp']/1e6))
    maps = [prior(location) for location in sorted({t['map_location'] for t in tasks})]
    dump(data/'protocol.json',dict(instruction=COMMAND, expected_intent=INTENT, goal_rule=GOAL_RULE,
         source_scenes=len(scenes), sampled_indices=FRAMES, sampled_frames=len(tasks), ordering='sorted scenes and original frame order',
         deterministic=True, total_phase_time_budget_s=MAX_WALL_S, planned_bytes=MAX_BYTES,
         search_budget_seconds_per_goal=BUDGET, freeze_predicted_inputs=False,
         inputs={str(p):sha(p) for p in (cohort, manifest, sample_path, pose_path, annotation_path, log_path)},
         map_sha256={str(m.path):m.digest for m in maps}))
    frozen_index = data/'eligible_tasks.jsonl'
    eligibility = data/'evaluation_only'
    eligibility.mkdir()
    successes, failures = [], Counter()
    frozen_bytes = 0
    jobs = ((t, boxes[t['sample_token']]) for t in tasks)
    print('FREEZE',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, frozen_index.open('w',encoding='utf-8') as stream, (
         eligibility/'decisions.jsonl').open('w',encoding='utf-8') as decisions:
        for i, (task, witness, reason) in enumerate(pool.map(freeze_frame, jobs, chunksize=2), 1):
            witness_path = None
            if witness is not None:
                witness_path = eligibility/f'{task["scene"]}_{task["frame_idx"]}.json'
                dump(witness_path,witness)
                frozen_bytes += witness_path.stat().st_size
                assert frozen_bytes <= MAX_BYTES
                append_json(stream,task)
                successes.append(task)
            else:
                failures[reason] += 1
            append_json(decisions,dict(task_id=task['task_id'], reason=reason, witness=str(witness_path) if witness_path else None))
            if i%50 == 0:
                print('FREEZE',i,len(successes),flush=True)
                check_budget(began,stream)
    result = dict(sampled_frames=len(tasks), eligible=len(successes), eligible_scenes=len({r['scene'] for r in successes}),
                  rejections=failures, eligible_sha256=sha(frozen_index), wall_s=monotonic()-began)
    dump(data/'freeze_summary.json',result)
    print('FROZEN',result,flush=True)


def replay_frame(job):
    task, predictions, intent, witness_path = job
    map_prior = prior(task['map_location'])
    start = VehicleState(**task['start'])
    goal = natural_goal(start,map_prior)
    row = dict(task, goal=goal, parsed_intent=intent, passed=False)
    assert goal is not None
    obstacles = []
    obstacle_ids = []
    for prediction in predictions:
        stamp = prediction.get('state_last_measurement_timestamp_s',prediction.get('timestamp_s'))
        if stamp is None or not -1e-6 <= task['issue_time_s']-stamp <= 1. or not prediction.get('extent'):
            continue
        try:
            obstacles.append(prediction_polygon(prediction))
        except ValueError:
            continue
        obstacle_ids.append(prediction['node_id'])
    result, failure = plan(start, map_prior, goal, obstacles)
    row['obstacle_ids'] = obstacle_ids
    if result is None:
        return dict(row, reason=failure)
    states, curve, method_audit = result
    # The planner has already returned a candidate before official obstacles are read here.
    witness = load(Path(witness_path))
    assert witness['map_sha256'] == map_prior.digest and witness['goal'] == json.loads(json.dumps(goal))
    truth_audit = audit_continuous(states,curve,map_prior,goal,[wkb.loads(o,hex=True) for o in witness['obstacles']])
    return dict(row, reason=truth_audit['reason'], states=list(map(asdict,states)), continuous_curve=curve,
                method_audit=method_audit, final_audit=truth_audit, passed=truth_audit['passed'],
                ground_truth_reference=witness_path)


def select_for_review(successes):
    by_scene = defaultdict(list)
    for row in successes:
        by_scene[row['scene']].append(row)
    # Prefer scene coverage and clear progress; a later round avoids treating
    # near-identical frames in the same scene as distinct illustrations.
    representatives = []
    for scene, rows in sorted(by_scene.items()):
        ranked = sorted(rows, key=lambda r:(-r['final_audit']['trajectory_length_m'], r['frame_idx']))
        selected = []
        for row in ranked:
            if all(abs(row['frame_idx']-previous['frame_idx'])>=10 for previous in selected):
                selected.append(row)
        representatives.append(selected)
    return [rows[i] for i in range(max(map(len,representatives),default=0))
            for rows in representatives if i<len(rows)][:MAX_EXAMPLES]


def replay(data, output, language_file, workers):
    began = monotonic()
    language = load(language_file)
    assert language['instruction']==COMMAND and language['intent']==INTENT
    source_index = data/'eligible_tasks.jsonl'
    freeze_info = load(data/'freeze_summary.json')
    assert sha(source_index) == freeze_info['eligible_sha256']
    tasks = list(jsonl(source_index))
    truth = {r['task_id']:r['witness'] for r in jsonl(data/'evaluation_only/decisions.jsonl') if r['witness']}
    source = experiment_directory('nuscenes','validation',SOURCE)
    inputs = {}
    for scene in sorted({r['scene'] for r in tasks}):
        path = next(p for p in (source/scene/'frames.jsonl.xz',source/scene/'frames.jsonl.gz') if p.is_file())
        digest = load(source/scene/'complete.json')['frames_sha256']
        inputs[scene] = dict(paths=dict(frames=dict(path=str(path),sha256=digest)))
    predictions = {(r['scene'],r['sample_token']):r['methods']['S2_6']['predictions']
                   for r in load_frames(tasks,inputs) if r['GT_in_method'] is False}
    for location in sorted({r['map_location'] for r in tasks}):
        prior(location)
    jobs = ((t,predictions[(t['scene'],t['sample_token'])],language['intent'],truth[t['task_id']]) for t in tasks)
    dump(output/'protocol.json',dict(freeze=str(data/'freeze_summary.json'), geometry_source=inputs,
        truth_only_reopened_after_planning=True, parser_result_sha256=sha(language_file), parser_result=language,
        source_sha256={str(path):sha(path) for path in [Path(__file__),
            ROOT/'scripts/parse_straight_natural_20261211.py',
            ROOT/'conceptgraph/navigation/continuous_lane_trajectory_20261211.py',
            ROOT/'conceptgraph/navigation/lane_instruction_replay_20261211.py',
            ROOT/'conceptgraph/navigation/reference_guided_vehicle.py']}))
    successes, failures = [], Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool, (output/'by_task_internal.jsonl').open('w',encoding='utf-8') as stream:
        for i,row in enumerate(pool.map(replay_frame,jobs,chunksize=2),1):
            append_json(stream,row)
            if row['passed']:
                successes.append(row)
            else:
                failures[row['reason']] += 1
            if i%25 == 0:
                print('REPLAY',i,len(successes),flush=True)
                check_budget(began,stream)
    selected = select_for_review(successes)
    with (output/'successful_trajectories.jsonl').open('w',encoding='utf-8') as full, (
         output/'review_trajectories.jsonl').open('w',encoding='utf-8') as reduced, (
         output/'review_cases.csv').open('w',encoding='utf-8',newline='') as ledger:
        columns = ['task_id','scene','frame_idx','instruction','trajectory_length_m','duration_s','ground_truth_reference']
        writer = csv.DictWriter(ledger,fieldnames=columns)
        writer.writeheader()
        for row in successes:
            append_json(full,row)
        for row in selected:
            append_json(reduced,row)
            writer.writerow({f:row.get(f,row['final_audit'].get(f)) for f in columns})
    typical_length = median(r['final_audit']['trajectory_length_m'] for r in selected) if selected else None
    example = min(selected,key=lambda r:abs(r['final_audit']['trajectory_length_m']-typical_length),default=None)
    if example:
        dump(output/'keep_lane_forward_example.json',example)
    summary = dict(navigation_task=COMMAND, eligible=freeze_info['eligible'], successful=len(successes),
                   selected_for_review=len(selected), reviewed_scenes=len({r['scene'] for r in selected}),
                   review_selection='scene coverage first, ten-frame spacing within each scene, capped at 100',
                   example_id=example['task_id'] if example else None, failed_internal=failures, wall_s=monotonic()-began)
    dump(output/'success_summary.json',summary)
    print('DONE',summary,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','replay'))
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--run-id',default='lane_straight_natural_20261211_v1')
    cli.add_argument('--language',type=Path)
    args = cli.parse_args()
    assert shutil.disk_usage(ROOT).free >= 20*1024**3
    data = ROOT/'dataset/processed'/args.run_id
    if args.phase == 'freeze':
        data.mkdir(exist_ok=False)
        freeze(data,args.workers)
    else:
        assert args.language is not None
        replay(data,experiment_directory('nuscenes','validation',args.run_id,create=True),args.language,args.workers)


if __name__ == '__main__':
    main()

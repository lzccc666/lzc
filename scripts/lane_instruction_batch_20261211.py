"""Freeze and replay natural language lane-navigation tasks on nuScenes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
from time import monotonic
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump, jsonl, sha
from conceptgraph.completion.reference_regions import object_polygon, reference_prior_from_json
from conceptgraph.navigation.lane_instruction_replay_20261211 import (
    FORWARD, RIGHT, audit_route, goal_candidates, run_proposal,
)
from conceptgraph.navigation.navstage2_20261124 import prediction_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleState
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from scripts.prepare_follow_ground_truth_20261211 import FRAMES, SOURCE, SOURCE_DATA, load, request
from scripts.vehicle_center_navigation_20261208 import load_frames, jsonl as read_jsonl

RUN = 'lane_instruction_20261211_v2'
DATA = ROOT/'dataset/processed'/RUN
CANDIDATE_FIT_M = 45.
MAPS = ROOT/'dataset/nuscenes_map_expansion/expansion'
TASKS = {FORWARD: dict(action='keep_lane_forward', distance_m=12),
         RIGHT: dict(action='turn_right', distance_m=None)}
KEYFRAME_BUDGET = 700
PLAN_BUDGET = 1.5


def sources():
    module = ROOT/'conceptgraph/navigation/lane_instruction_replay_20261211.py'
    return [Path(__file__).resolve(), module, ROOT/'scripts/parse_lane_instruction_20261211.py',
            ROOT/'scripts/plot_lane_instruction_20261211.py']


def read_prior(location):
    path = MAPS/f'{location}.json'
    layer = load(path)
    obj = reference_prior_from_json(layer)
    lanes, removed = {}, 0
    for lane in obj['lanes']:
        # Exact repeated endpoints delimit parts of the same arcline; they
        # contribute no geometry and are omitted before direction certification.
        points = lane['centerline']
        keep = np.r_[True, np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)>1e-12]
        removed += int((~keep).sum())
        if keep.sum() >= 2:
            lanes[lane['token']] = dict(lane, centerline=points[keep])
    tokens = list(lanes)
    nodes = {n['token']:n for n in layer['node']}
    polygon_by_token = {p['token']:p for p in layer['polygon']}
    parking = [(p['token'], Polygon([(nodes[t]['x'],nodes[t]['y']) for t in
                  polygon_by_token[p['polygon_token']]['exterior_node_tokens']]))
               for p in layer['carpark_area'] if p['polygon_token'] in polygon_by_token]
    return SimpleNamespace(
        road=obj['drivable'], lanes=lanes, tokens=tokens,
        lines={t:LineString(lanes[t]['centerline'][:, :2]) for t in tokens},
        index=STRtree([Polygon(lanes[t]['polygon']) for t in tokens]),
        transitions={t:lanes[t]['outgoing'] for t in tokens},
        parking=parking, parking_index=STRtree([p for _,p in parking]),
        omitted_repeat_points=removed, path=path, digest=sha(path),
    )


def local_official_boxes(rows, start):
    p = Point(start.x, start.y)
    return [object_polygon(o) for o in rows
            if p.distance(Point(o['translation'][:2])) <= CANDIDATE_FIT_M+max(o['size'])]


def freeze():
    started = monotonic()
    DATA.mkdir(exist_ok=False)
    eligibility = DATA/'evaluation_only'
    eligibility.mkdir()
    cohort_path = experiment_directory('nuscenes','validation','selected69_range50_20261210_v1')/'protocol.json'
    manifest_path = SOURCE_DATA/'manifest.json'
    scene_ids = set(load(cohort_path)['kept_scenes'])
    records = {s['scene']:s for s in load(manifest_path)['scenes'] if s['scene'] in scene_ids}
    protocol = dict(
        scene_count=len(records), keyframes=FRAMES, freeze_uses_predictions=False,
        instructions=TASKS, scope='static snapshot with known pose and official directed lane map',
        forward='initial lane forward arclength 12 m, no lane change; require initial projection longitudinal residual <=0.5 m and traveled length 11–13 m',
        right='entry lane, declared junction connector turning right 45-135 deg, 5m inside outgoing lane',
        accessibility='At least one allowed equivalent map goal has a witness planned with all official current boxes and checked independently.',
        planned_seconds=KEYFRAME_BUDGET, planned_bytes=100_000_000,
        road_box_radius_m=CANDIDATE_FIT_M, budget_s_per_goal=PLAN_BUDGET,
        input_sha256={str(p):sha(p) for p in [cohort_path, manifest_path, *sorted(MAPS.glob('*.json'))]})
    protocol['source_sha256'] = {str(p):sha(p) for p in sources()}
    dump(DATA/'protocol.json', protocol)
    selected, sample_ids = [], set()
    for scene, row in sorted(records.items()):
        req = request(row)
        for g in req['groups']:
            if g['frame_idx'] in FRAMES:
                selected.append((scene, req['log_token'], g['frame_idx'], g['sample_token']))
                sample_ids.add(g['sample_token'])
    lidar = {r['sample_token']:r for r in iter_records(ref.META/'sample_data.json')
             if r['sample_token'] in sample_ids and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    ego_tokens = {p['ego_pose_token'] for p in lidar.values()}
    egos = {r['token']:r for r in iter_records(ref.META/'ego_pose.json') if r['token'] in ego_tokens}
    boxes = defaultdict(list)
    for b in iter_records(ref.META/'sample_annotation.json'):
        if b['sample_token'] in sample_ids:
            boxes[b['sample_token']].append(b)
    locations = {r['token']:r['location'] for r in iter_records(ref.META/'log.json')}
    priors = {loc:read_prior(loc) for loc in {locations[log] for _,log,_,_ in selected}}
    print('Official frames', len(selected), 'maps', {k:p.omitted_repeat_points for k,p in priors.items()}, flush=True)
    all_rows, methods, park_rows = [], [], []
    for scene, log, frame, sample in selected:
        if monotonic()-started > KEYFRAME_BUDGET:
            raise TimeoutError('frozen cohort exceeded its stated wall time budget')
        lidar_row = lidar[sample]
        location, pose = locations[log], egos[lidar_row['ego_pose_token']]
        prior = priors[location]
        start = VehicleState(*pose['translation'][:2], ref.yaw(pose))
        point = Point(start.x,start.y)
        parking = [(prior.parking[i][0], prior.parking[i][1].distance(point))
                   for i in prior.parking_index.query(point, predicate='dwithin', distance=30.)]
        if parking:
            park_rows.append(dict(scene=scene, frame_idx=frame, sample_token=sample, map_location=location,
                                  carpark_areas=sorted(parking,key=lambda v:v[1])))
        obstacles = local_official_boxes(boxes[sample], start)
        for instruction, intent in TASKS.items():
            task_type = intent['action']
            key = f'{scene}:f{frame}:{task_type}'
            goals, checks, witnesses = goal_candidates(intent, start, prior), [], []
            for goal in goals:
                try:
                    plan = run_proposal(start, prior, goal, obstacles, PLAN_BUDGET)
                    audit = audit_route(plan.states, prior, goal, obstacles)
                except ValueError as e:
                    checks.append(dict(lane_tokens=goal['lane_tokens'], reason=str(e)))
                    continue
                checks.append(dict(lane_tokens=goal['lane_tokens'], reason=plan.failure or ('passed' if audit['passed'] else 'audit_failed')))
                if audit['passed']:
                    witnesses.append(dict(goal=goal, states=[asdict(s) for s in plan.states], audit=audit))
            method = dict(task_id=key, task_type=task_type, scene=scene, frame_idx=frame, issue_time_s=lidar_row['timestamp']/1e6,
                          sample_token=sample, log_token=log, map_location=location, instruction=instruction, start=asdict(start))
            label = dict(method, candidate_checks=checks, admitted=bool(witnesses))
            if witnesses:
                witness_path = eligibility/f'{scene}_f{frame}_{task_type}.json'
                dump(witness_path, dict(task_id=key, map_hash=prior.digest, true_obstacles=[b.wkb_hex for b in obstacles],
                                        witnesses=witnesses))
                label['witness_path'] = str(witness_path)
                method['independent_witness_exists'] = True
                methods.append(method)
            all_rows.append(label)
        if frame == FRAMES[-1]:
            print(scene, round(monotonic()-started,1), dict(Counter(r['task_type'] for r in methods)), flush=True)
    jsonl(DATA/'eligible_tasks.jsonl', methods)
    jsonl(eligibility/'labels.jsonl', all_rows)
    jsonl(eligibility/'official_carpark_proximity_30m.jsonl', park_rows)
    summary = dict(candidate_keyframes=len(selected), candidate_records=len(all_rows),
                   map_candidates=Counter(r['task_type'] for r in all_rows if r['candidate_checks']),
                   certified=Counter(r['task_type'] for r in methods),
                   scenes_by_task={task:len({r['scene'] for r in methods if r['task_type']==task}) for task in (x['action'] for x in TASKS.values())},
                   eligible_task_file_sha256=sha(DATA/'eligible_tasks.jsonl'),
                   recorded_frames_near_official_parking_within_30m=len(park_rows),
                   official_parking_polygons={k:len(p.parking) for k,p in priors.items()},
                   elapsed_s=monotonic()-started)
    dump(DATA/'freeze_summary.json', summary)
    print(summary, flush=True)


def replay(qwen_path, run_id):
    from shapely import wkb

    output = experiment_directory('nuscenes','validation',run_id,create=True)
    tasks = list(read_jsonl(DATA/'eligible_tasks.jsonl'))
    assert load(DATA/'freeze_summary.json')['eligible_task_file_sha256'] == sha(DATA/'eligible_tasks.jsonl')
    langs = {p['instruction']:p for p in load(qwen_path)}
    labels = {r['task_id']:r for r in read_jsonl(DATA/'evaluation_only/labels.jsonl') if r['admitted']}
    saved = experiment_directory('nuscenes','validation',SOURCE)
    inputs = {}
    for scene in {r['scene'] for r in tasks}:
        path = next(p for p in (saved/scene/'frames.jsonl.xz',saved/scene/'frames.jsonl.gz') if p.is_file())
        receipt = load(saved/scene/'complete.json')
        inputs[scene] = dict(paths=dict(frames=dict(path=str(path),sha256=receipt['frames_sha256'])))
    by_frame = {(f['scene'],f['sample_token']):f for f in load_frames(tasks,inputs)}
    priors = {loc:read_prior(loc) for loc in {r['map_location'] for r in tasks}}
    shutil.copy2(qwen_path,output/'language_model_outputs.json')
    snapshot = output/'source_snapshot'
    snapshot.mkdir()
    for file in sources():
        shutil.copy2(file,snapshot/file.name)
    dump(output/'protocol.json', dict(ground_truth_freeze=str(DATA/'freeze_summary.json'),
         scenes=sorted({r['scene'] for r in tasks}), candidate_fit_m=CANDIDATE_FIT_M,
         model='Qwen/Qwen3-1.7B', prediction='S2_6 graph measured within 1s of request, valid current extents',
         acceptance='same lane goal as any independent witness; geometry, control, swept and directional checks against official snapshot',
         map_layer='known nuScenes HD lanes, shared by prediction and audit', budget_s=PLAN_BUDGET,
         frozen_task_sha256=sha(DATA/'eligible_tasks.jsonl'),
         frame_inputs=inputs, source_sha256={str(p):sha(p) for p in sources()}))
    all_rows = []
    for t in tasks:
        intent = langs[t['instruction']]['intent']
        assert intent['action']==t['task_type']
        frame = by_frame[t['scene'],t['sample_token']]
        assert frame['GT_in_method'] is False
        start = VehicleState(**t['start'])
        prior = priors[t['map_location']]
        dets, observed_nodes = [], []
        for p in frame['methods']['S2_6']['predictions']:
            ts = p.get('state_last_measurement_timestamp_s', p.get('timestamp_s'))
            if ts is None or not -1e-6 <= t['issue_time_s']-ts <= 1.:
                continue
            if not p.get('extent') or math.dist(p['center'][:2], [start.x,start.y])>CANDIDATE_FIT_M:
                continue
            try:
                dets.append(prediction_polygon(p))
                observed_nodes.append({k:p.get(k) for k in ('node_id','category','center','extent')})
            except ValueError:
                continue
        result = dict(t, parsed_intent=intent, number_predicted_obstacles=len(dets), attempts=[],
                      planned=False, audit_passed=False, observed_graph_nodes=observed_nodes)
        goals = goal_candidates(intent,start,prior)
        chosen = None
        for goal in goals:
            try:
                plan = run_proposal(start,prior,goal,dets,PLAN_BUDGET)
            except ValueError as e:
                result['attempts'].append(dict(goal_lane=goal['lane_tokens'],reason=str(e)))
                continue
            result['attempts'].append(dict(goal_lane=goal['lane_tokens'],reason=plan.failure or 'planned'))
            if plan.states:
                chosen = goal, plan
                break
        if chosen:
            goal, plan = chosen
            result.update(planned=True, goal=goal, states=[asdict(s) for s in plan.states])
            # Only after inference is complete is the GT certificate opened.
            evidence = load(Path(labels[t['task_id']]['witness_path']))
            assert evidence['map_hash']==prior.digest
            allowed = any(w['goal']['lane_tokens']==goal['lane_tokens'] and
                math.dist(w['goal']['goal_xy'],goal['goal_xy'])<.00001 for w in evidence['witnesses'])
            audit = audit_route(plan.states,prior,goal,[wkb.loads(b,hex=True) for b in evidence['true_obstacles']])
            result.update(audit_passed=bool(allowed and audit['passed']), official_audit=audit,
                          allowed_goal=allowed, independent_witness=labels[t['task_id']]['witness_path'])
        all_rows.append(result)
        print(t['task_id'], result['planned'], result['audit_passed'], flush=True)
    successes = [r for r in all_rows if r['audit_passed']]
    jsonl(output/'by_task.jsonl',all_rows)
    jsonl(output/'successes.jsonl',successes)
    columns = ('task_id','scene','frame_idx','task_type','instruction','trajectory_length_m',
               'duration_s','position_error_m','yaw_error_deg','lane_tokens')
    with (output/'success_cases.csv').open('w', encoding='utf-8', newline='') as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in successes:
            values = {x: row[x] for x in columns[:5]}
            values.update({x:row['official_audit'][x] for x in columns[5:9]})
            values['lane_tokens'] = '|'.join(row['goal']['lane_tokens'])
            writer.writerow(values)
    summary = {task:dict(eligible=sum(t['task_type']==task for t in tasks),
                         planned=sum(r['task_type']==task and r['planned'] for r in all_rows),
                         passed=sum(r['task_type']==task and r['audit_passed'] for r in all_rows),
                         success_scenes=len({r['scene'] for r in successes if r['task_type']==task}))
               for task in (p['action'] for p in TASKS.values())}
    dump(output/'summary.json',summary)
    print(summary,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('freeze','replay'))
    cli.add_argument('--language', type=Path)
    cli.add_argument('--run-id', default=RUN)
    args=cli.parse_args()
    if args.phase=='freeze':
        assert shutil.disk_usage(ROOT).free>=20*1024**3
        freeze()
    else:
        replay(args.language,args.run_id)


if __name__=='__main__':
    main()

"""Independent eligibility freeze and batch continuous-curve replay of lane instructions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
from time import monotonic

from shapely import wkb

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump, sha
from conceptgraph.navigation.continuous_lane_trajectory_20261211 import smooth_audit, audit_continuous
from conceptgraph.navigation.lane_instruction_replay_20261211 import (
    FORWARD, RIGHT, goal_candidates, run_proposal,
)
from conceptgraph.navigation.navstage2_20261124 import prediction_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleState
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from conceptgraph.completion.reference_regions import object_polygon
from scripts.lane_instruction_batch_20261211 import MAPS, read_prior
from scripts.prepare_follow_ground_truth_20261211 import SOURCE, SOURCE_DATA, load, request
from scripts.vehicle_center_navigation_20261208 import load_frames, jsonl

RUN = 'lane_smooth_batch_20261211_v2'
DATA = ROOT/'dataset/processed'/RUN
LEFT = '在前面的路口左转，驶入左转后的车道。'
TASKS = {FORWARD: dict(action='keep_lane_forward',distance_m=12),
         RIGHT: dict(action='turn_right',distance_m=None),
         LEFT: dict(action='turn_left',distance_m=None)}
TASK_NAMES = dict(keep_lane_forward='沿本车道前行12 m', turn_right='路口右转',turn_left='路口左转')
BUDGET_S = 2.
MAX_WALL_S = 900.
TASK_MAX_BYTES = 250_000_000


@lru_cache(maxsize=4)
def prior(location):
    return read_prior(location)


def routes(intent, start, current):
    if intent['action']!='turn_left':
        return goal_candidates(intent,start,current)
    # Same ordered directed links and checks as right turn with the heading sign flipped.
    lanes = {token:dict(l,end_pose=(l['end_pose'][0],l['end_pose'][1],
                        2*l['start_pose'][2]-l['end_pose'][2])) if l['lane_type']=='lane_connector' else l
             for token,l in current.lanes.items()}
    from types import SimpleNamespace
    reflected = SimpleNamespace(**vars(current))
    reflected.lanes = lanes
    goals = goal_candidates(intent,start,reflected)
    return [dict(goal,connector_heading_change_deg=-goal['connector_heading_change_deg'])
            for goal in goals]


def sources():
    return [Path(__file__).resolve(),ROOT/'scripts/parse_lane_smooth_language_20261211.py',
            *[ROOT/'conceptgraph/navigation'/p for p in (
                'continuous_lane_trajectory_20261211.py','lane_instruction_replay_20261211.py',
                'vehicle_geometry.py','reference_guided_vehicle.py','navstage2_20261124.py')]]


def append_json(handle, value):
    handle.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def freeze_frame(payload):
    scene, log, idx, sample, location, pose, sensor, labels = payload
    p = prior(location)
    start = VehicleState(*pose['translation'][:2],ref.yaw(pose))
    obstacle_geometry=[object_polygon(x) for x in labels]
    outcomes = []
    for instruction,intent in TASKS.items():
        key = f'{scene}:f{idx}:{intent["action"]}'
        task = dict(task_id=key, task_type=intent['action'], scene=scene, frame_idx=idx, log_token=log,
                    map_location=location, instruction=instruction, sample_token=sample,
                    issue_time_s=sensor['timestamp']/1e6,start=asdict(start))
        checks, witnesses = [], []
        for goal in routes(intent,start,p):
            obstacles=obstacle_geometry
            try:
                plan = run_proposal(start,p,goal,obstacles,BUDGET_S)
                if not plan.states:
                    checks.append(dict(lane_tokens=goal['lane_tokens'],reason=plan.failure))
                    continue
                smooth,curve,audit = smooth_audit(plan.states,p,goal,obstacles)
                checks.append(dict(lane_tokens=goal['lane_tokens'],reason=audit['reason'] or 'witness_passed'))
                if audit['passed']:
                    witnesses.append(dict(goal=goal,states=[asdict(s) for s in smooth],curve=curve,audit=audit))
            except ValueError as e:
                checks.append(dict(reason=str(e),lane_tokens=goal['lane_tokens']))
        evidence = dict(witnesses=witnesses,obstacles=[x.wkb_hex for x in obstacle_geometry],map_sha256=p.digest) if witnesses else None
        outcomes.append((task,checks,evidence))
    return outcomes


def freeze(workers):
    started=monotonic()
    assert shutil.disk_usage(ROOT).free>=20*1024**3
    DATA.mkdir(exist_ok=False)
    labels_dir=DATA/'evaluation_only'
    labels_dir.mkdir()
    keep_path=experiment_directory('nuscenes','validation','selected69_range50_20261210_v1')/'protocol.json'
    manifest=SOURCE_DATA/'manifest.json'
    keep=set(load(keep_path)['kept_scenes'])
    requests={r['scene']:request(r) for r in load(manifest)['scenes'] if r['scene'] in keep}
    selected=[(s,r['log_token'],g['frame_idx'],g['sample_token'])
              for s,r in sorted(requests.items()) for g in r['groups']]
    ids={s[3] for s in selected}
    md_files=[ref.META/f'{k}.json' for k in ('sample_data','ego_pose','sample_annotation','log')]
    dump(DATA/'protocol.json',dict(
        task_variants=TASKS, source_scenes=len(keep), source_keyframes=len(selected), seed=17,
        planned_wall_s=MAX_WALL_S, planned_bytes=TASK_MAX_BYTES, input_gt_only=True,
        planning_budget_s_per_goal=BUDGET_S, eligibility='full official static obstacles; one continuous bounded-curvature witness per accepted goal; graph predictions not opened',
        map_candidate_rule='nearest compatible initial true-pose lane; 12m ahead on same lane, or outgoing +/-45–135 deg then 5m into exit lane',
        sha256={str(f):sha(f) for f in [keep_path,manifest,*md_files,*sorted(MAPS.glob('*.json')),*sources()]}))
    lidar={r['sample_token']:r for r in iter_records(md_files[0])
           if r['sample_token'] in ids and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    ego_ids={r['ego_pose_token'] for r in lidar.values()}
    ego={r['token']:r for r in iter_records(md_files[1]) if r['token'] in ego_ids}
    objects=defaultdict(list)
    for r in iter_records(md_files[2]):
        if r['sample_token'] in ids:
            objects[r['sample_token']].append(r)
    loc={r['token']:r['location'] for r in iter_records(md_files[3])}
    for location in sorted({loc[r['log_token']] for r in requests.values()}):
        prior(location)
    jobs=((s,l,i,t,loc[l],ego[lidar[t]['ego_pose_token']],lidar[t],objects[t]) for s,l,i,t in selected)
    print('START_FREEZE',len(selected),len(TASKS),workers,flush=True)
    certified, attempted, scenes, logs, rejections = Counter(),Counter(),defaultdict(set),defaultdict(set),defaultdict(Counter)
    eligible=DATA/'eligible_tasks.jsonl'
    with ProcessPoolExecutor(max_workers=workers) as pool, eligible.open('w') as method_stream, (
         labels_dir/'all_candidates.jsonl').open('w') as label_stream:
        for i, result in enumerate(pool.map(freeze_frame,jobs,chunksize=4),start=1):
            for task,checks,evidence in result:
                key, action=task['task_id'],task['task_type']
                if checks:
                    attempted[action]+=1
                if evidence:
                    scene,idx=task['scene'],task['frame_idx']
                    out=labels_dir/f'{scene}_{idx:02d}_{action}.json'
                    out.write_text(json.dumps(evidence,separators=(',',':'),allow_nan=False)+'\n')
                    append_json(method_stream,task)
                    certified[action]+=1
                    scenes[action].add(scene)
                    logs[action].add(task['log_token'])
                else:
                    out=None
                    if not checks:
                        rejections[action]['no_goal_candidate']+=1
                    for check in checks:
                        rejections[action][check['reason']]+=1
                append_json(label_stream,dict(task_id=key,checks=checks,witness_path=str(out) if out else None))
            if i%100==0:
                if method_stream.tell()+label_stream.tell()>TASK_MAX_BYTES or monotonic()-started>MAX_WALL_S or shutil.disk_usage(ROOT).free<20*1024**3:
                    raise RuntimeError('freeze exceeded resource envelope')
                print('FREEZE',i,len(selected),dict(certified),round(monotonic()-started,1),flush=True)
    summary=dict(sampled_frames=len(selected),task_variants_per_frame=len(TASKS),map_candidates=attempted,
                eligible=certified,scenes_by_action={k:len(v) for k,v in scenes.items()},
                logs_by_action={k:len(v) for k,v in logs.items()},rejections=rejections,
                eligible_sha256=sha(eligible),wall_s=monotonic()-started)
    dump(DATA/'freeze_summary.json',summary)
    print('FROZEN',summary,flush=True)


def replay_task(job):
    task, frame, parsed, witness= job
    p=prior(task['map_location'])
    start=VehicleState(**task['start'])
    obstacles, observed=[],[]
    for obj in frame:
        stamp=obj.get('state_last_measurement_timestamp_s',obj.get('timestamp_s'))
        if stamp is None or not -1e-6<=task['issue_time_s']-stamp<=1.:
            continue
        if not obj.get('extent'):
            continue
        try:
            obstacles.append(prediction_polygon(obj))
            observed.append({k:obj.get(k) for k in ('node_id','category','center','extent')})
        except ValueError:
            continue
    row=dict(task,predicted_obstacle_nodes=observed,attempts=[],passed=False)
    if parsed['action']!=task['task_type']:
        row['reason']='intent_mismatch'
        return row
    for goal in routes(parsed,start,p):
        try:
            plan=run_proposal(start,p,goal,obstacles,BUDGET_S)
            if not plan.states:
                row['attempts'].append(dict(goal=goal['lane_tokens'],reason=plan.failure))
                continue
            smoothed,curve,method_check=smooth_audit(plan.states,p,goal,obstacles)
            if not method_check['passed']:
                row['attempts'].append(dict(goal=goal['lane_tokens'],reason=method_check['reason']))
                continue
        except ValueError as e:
            row['attempts'].append(dict(goal=goal['lane_tokens'],reason=str(e)))
            continue
        break
    else:
        row['reason']='no_smoothed_plan'
        return row
    # Only after the first method-feasible solution has been selected may official labels be read.
    truth=load(Path(witness))
    assert truth['map_sha256']==p.digest
    is_in_target_set=any(g['goal']['lane_tokens']==goal['lane_tokens'] and
                         math.dist(g['goal']['goal_xy'],goal['goal_xy'])<1e-6 for g in truth['witnesses'])
    audit=audit_continuous(smoothed,curve,p,goal,[wkb.loads(x,hex=True) for x in truth['obstacles']])
    row.update(goal=goal,parsed_intent=parsed,continuous_curve=curve,final_audit=audit,
               goal_in_frozen_target_set=is_in_target_set,method_audit=method_check,
               passed=bool(is_in_target_set and audit['passed']),states=[asdict(s) for s in smoothed],
               ground_truth_reference=witness, seed_states=[asdict(s) for s in plan.states])
    return row


def replay(workers, language_file, run_id):
    start=monotonic()
    assert shutil.disk_usage(ROOT).free>=20*1024**3
    output=experiment_directory('nuscenes','validation',run_id,create=True)
    raw_lang=load(language_file)
    language={r['instruction']:r['intent'] for r in raw_lang}
    assert language.keys()==TASKS.keys()
    tasks_path=DATA/'eligible_tasks.jsonl'
    freeze_summary=load(DATA/'freeze_summary.json')
    assert sha(tasks_path)==freeze_summary['eligible_sha256']
    tasks=list(jsonl(tasks_path))
    truth_index={r['task_id']:r['witness_path'] for r in jsonl(DATA/'evaluation_only/all_candidates.jsonl')
                 if r['witness_path']}
    saved=experiment_directory('nuscenes','validation',SOURCE)
    inputs={}
    for s in {r['scene'] for r in tasks}:
        path=next(p for p in (saved/s/'frames.jsonl.xz',saved/s/'frames.jsonl.gz') if p.is_file())
        inputs[s]=dict(paths=dict(frames=dict(path=str(path),sha256=load(saved/s/'complete.json')['frames_sha256'])))
    by_frame={(f['scene'],f['sample_token']):f['methods']['S2_6']['predictions'] for f in load_frames(tasks,inputs)
              if f['GT_in_method'] is False}
    for location in sorted({r['map_location'] for r in tasks}):
        prior(location)
    shutil.copy2(language_file,output/'language_model_outputs.json')
    dump(output/'protocol.json',dict(freeze=str(DATA/'freeze_summary.json'),input_frames=inputs,
         source_sha256={str(f):sha(f) for f in sources()},planned_wall_s=MAX_WALL_S,
         planned_bytes=TASK_MAX_BYTES,planning_budget_s_per_goal=BUDGET_S,n_workers=workers,training_run=False))
    snapshot=output/'source_snapshot'
    snapshot.mkdir()
    for f in sources():
        shutil.copy2(f,snapshot/f.name)
    jobs=((t,by_frame[t['scene'],t['sample_token']],language[t['instruction']],truth_index[t['task_id']])
          for t in tasks)
    successes, reasons ={},defaultdict(Counter)
    private=output/'by_task_internal.jsonl'
    print('START_REPLAY',len(tasks),workers,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, private.open('w') as f:
        for i,row in enumerate(pool.map(replay_task,jobs,chunksize=2),start=1):
            append_json(f,row)
            if row['passed']:
                assert row['task_id'] not in successes
                successes[row['task_id']]=row
            else:
                reasons[row['task_type']][row.get('reason','official_audit_or_goal_failure')]+=1
            if i%50==0:
                f.flush()
                if f.tell()>TASK_MAX_BYTES or monotonic()-start>MAX_WALL_S or shutil.disk_usage(ROOT).free<20*1024**3:
                    raise RuntimeError('replay exceeded resource envelope')
                print('REPLAY',i,len(tasks),dict(Counter(p['task_type'] for p in successes.values())),flush=True)
    ledger=output/'success_cases.csv'
    cols=['task_id','task_type','scene','frame_idx','instruction','trajectory_length_m','duration_s','continuous_curvature','goal_lane_tokens']
    with ledger.open('w',encoding='utf-8',newline='') as index_file, (output/'successful_trajectories.jsonl').open('w') as traj_file:
        writer=csv.DictWriter(index_file,fieldnames=cols)
        writer.writeheader()
        for k in sorted(successes):
            row=successes[k]
            public={k:v for k,v in row.items() if k not in ('attempts','seed_states','reason')}
            append_json(traj_file,public)
            writer.writerow({**{k:row[k] for k in cols[:5]},
                             **{k:row['final_audit'][k] for k in cols[5:7]},
                             'continuous_curvature':True,'goal_lane_tokens':'|'.join(row['goal']['lane_tokens'])})
    examples={}
    for action in TASK_NAMES:
        rows=[r for r in successes.values() if r['task_type']==action]
        if not rows:
            continue
        row=min(rows,key=lambda r:abs(r['final_audit']['trajectory_length_m']-12.)) if action=='keep_lane_forward' else max(
            rows,key=lambda r:r['final_audit']['trajectory_length_m'])
        public={k:v for k,v in row.items() if k not in ('attempts','seed_states','reason')}
        dump(output/f'{action}_example.json',public)
        examples[action]={'task_id':row['task_id'],'display_file':str(output/f'{action}_example.json'),
                          'length_m':row['final_audit']['trajectory_length_m'],'duration_s':row['final_audit']['duration_s']}
    summary=dict(successes=Counter(r['task_type'] for r in successes.values()), examples=examples,
                 scene_count={k:len({r['scene'] for r in successes.values() if r['task_type']==k}) for k in TASK_NAMES},
                 verified_continuous_curve_records=len(successes), wall_s=monotonic()-start)
    dump(output/'success_summary.json',summary)
    dump(output/'internal_counts.json',dict(eligible=freeze_summary['eligible'],failures=reasons,**summary))
    print('DONE',summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','replay'))
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--language',type=Path)
    parser.add_argument('--run-id',default=RUN)
    args=parser.parse_args()
    if args.phase=='freeze':
        freeze(args.workers)
    else:
        replay(args.workers,args.language,args.run_id)


if __name__=='__main__':
    main()

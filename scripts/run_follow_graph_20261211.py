"""Run and audit the Qwen3-to-predicted-graph following replay."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import monotonic
import shutil
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

from conceptgraph.completion import follow_rule_20261124_experiment as legacy
from conceptgraph.completion import follow_independent_audit_20261211 as optimized_audit
from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump, jsonl, rows, sha
from conceptgraph.navigation import follow_graph_20261211 as current
from conceptgraph.navigation import follow_kinematics_20261211 as kinematic
from conceptgraph.navigation import follow_rule_20261124 as baseline
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory, resolve_project_path
from scripts.prepare_follow_ground_truth_20261211 import DATA, SOURCE, SOURCE_DATA, INSTRUCTIONS, load, request
from scripts.vehicle_center_geometry_20261208 import rows as compressed_rows

OLD = ROOT/'dataset/processed/follow_rule_20261124_v3'
REFERENCE = ROOT/'dataset/processed/navsemantic_tasks_20261124_v3'
SOURCE_RUN = experiment_directory('nuscenes','validation',SOURCE)
ARMS = ('baseline', 'directed')


def tasks(pilot, data=DATA):
    if not pilot:
        return rows(data/'eligible_method_tasks.jsonl')
    eligible = set(load(REFERENCE/'geometry_time_denominator_freeze_v1.json')['ids'])
    records = [x for x in rows(OLD/'method_inputs.jsonl') if x['task_id'] in eligible]
    bindings = {(x['scene'],x['issue_frame_idx']):x['contract']['issue_sample_token']
                for x in rows(REFERENCE/'evaluation_only/task_candidates.jsonl')}
    for i, row in enumerate(records):
        row['instruction'] = INSTRUCTIONS[i%len(INSTRUCTIONS)]
        row['sample_token'] = bindings[row['scene'],row['issue_frame_idx']]
    return records


def method_inputs(records):
    by_scene = defaultdict(list)
    manifest = {s['scene']:s for s in load(SOURCE_DATA/'manifest.json')['scenes']}
    calibrations = {s['token']:np.linalg.inv(ref.transform(s)) for s in iter_records(ref.META/'calibrated_sensor.json')}
    for record in records:
        by_scene[record['scene']].append(record)
    for name in sorted(by_scene):
        req = request(manifest[name])
        groups = {g['frame_idx']:g for g in req['groups']}
        directory = SOURCE_RUN/name
        path = next(p for p in (directory/'frames.jsonl.xz', directory/'frames.jsonl.gz') if p.is_file())
        window, odometry = [], []
        grouped = defaultdict(list)
        for task in by_scene[name]:
            grouped[task['issue_frame_idx']].append(task)
        for frame in compressed_rows(path):
            index = frame['frame_idx']
            if index > max(grouped): break
            assert frame['GT_in_method'] is False and frame['sample_token'] == groups[index]['sample_token']
            cam = frame['views']['CAM_FRONT']
            sensor = req['sensors'][cam['camera_token']]
            pose = np.asarray(cam['camera_pose'])@calibrations[sensor['calibrated_sensor_token']]
            odometry.append(dict(time_s=cam['camera_timestamp_s'],xy=pose[:2,3].tolist()))
            objects = []
            for o in frame['methods']['S2_6']['predictions']:
                ts = o.get('state_last_measurement_timestamp_s',o.get('timestamp_s'))
                if ts is not None:
                    objects.append(dict(node_id=o['node_id'], category=o['category'], center=o['center'],
                                  extent=o.get('extent'), measurement_timestamp_s=ts))
            window.append(dict(frame_idx=index,timestamp_s=frame['render_timestamp_s'],objects=objects))
            for task in grouped[index]:
                issue = task['issue_time_s']
                history = [dict(f,objects=[o for o in f['objects'] if o['measurement_timestamp_s']<=issue+1e-6])
                           for f in window if f['timestamp_s']<=issue+1e-6]
                # Keep the issue frame's causal graph if its method render epoch is later,
                # only when every input camera in that rendered frame was already observed.
                if (not history or history[-1]['frame_idx']<index) and max(v['camera_timestamp_s'] for v in frame['views'].values())<=issue:
                    history.append(dict(window[-1],objects=[o for o in objects if o['measurement_timestamp_s']<=issue+1e-6]))
                odo = [o for o in odometry if o['time_s']<=issue]
                yield dict(task,prediction_history=history,past_rear_axle_odometry=odo)


def truth_tables(records, pilot, data=DATA):
    ids = {t['task_id'] for t in records}
    file = REFERENCE/'evaluation_only/task_candidates.jsonl' if pilot else data/'evaluation_only/all_candidate_labels.jsonl'
    registry = {}
    for task in rows(file):
        if task['task_id'] in ids:
            assert task['new_geometry_time_conditional_eligible']
            witness = load(resolve_project_path(task['witness']['path']))
            registry[task['task_id']] = task,witness
    return registry


def audit_existing(out, method, inputs, predictions, labels):
    arm = out/method
    arm.mkdir()
    jsonl(arm/'predictions.jsonl', predictions)
    tmp = arm/'audit_replay_inputs'
    tmp.mkdir(exist_ok=True)
    (tmp/'evaluation_only').mkdir(exist_ok=True)
    tasks_json = []
    frame_json = []
    input_by_id = {x['task_id']: x for x in inputs}
    for key, (truth, witness) in labels.items():
        task = input_by_id[key]
        witness_file = Path(resolve_project_path(truth['witness']['path']))
        tasks_json.append(dict(truth,witness=dict(path=str(witness_file))))
        frame_json.append(dict(scene=task['scene'], frame_idx=task['issue_frame_idx'],
                               objects=witness['future_official_anchors'][0]['objects']))
    jsonl(tmp/'method_inputs.jsonl', inputs)
    jsonl(tmp/'evaluation_only/task_candidates.jsonl', tasks_json)
    jsonl(tmp/'evaluation_only/official_selected_frames.jsonl',frame_json)
    report = arm/'legacy_report'
    report.mkdir()
    original = legacy.load_reference_prior
    with patch.object(legacy,'experiment_directory',return_value=arm), patch.object(legacy,'DATA',tmp), patch.object(
           legacy,'REFERENCE',tmp), patch.object(legacy,'REPORT',report), patch.object(legacy,'load_reference_prior',lru_cache(4)(original)):
        legacy.evaluate()
    return rows(arm/'evaluation.jsonl')


def write_identity_diagnostics(run, inputs, predictions, truth):
    categories = {c['token']:c['name'] for c in iter_records(ref.META/'category.json')}
    vehicles = {i['token'] for i in iter_records(ref.META/'instance.json')
                if categories[i['category_token']] in ref.POLICY['target_categories']}
    rows_out = []
    by_arm = {a:{r['task_id']:r for r in rows} for a,rows in predictions.items()}
    for task in inputs:
        key = task['task_id']
        label, witness = truth[key]
        target = witness['initial_official_annotation']
        official = [o for o in witness['future_official_anchors'][0]['objects'] if o['instance_token'] in vehicles]
        history = task['prediction_history']
        current = [o for o in (history[-1]['objects'] if history else [])
                   if o['category'] in baseline.POLICY['target_categories']]
        distances = {str(o['node_id']):float(np.linalg.norm(np.asarray(o['center'])-target['translation'])) for o in current}
        matches = {}
        if current and official:
            costs = np.linalg.norm(np.asarray([p['center'] for p in current])[:,None,:] -
                                   np.asarray([o['translation'] for o in official])[None,:,:],axis=2)
            matches = {str(current[i]['node_id']):dict(instance=official[j]['instance_token'],
                       center_distance_m=float(costs[i,j])) for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<=3.}
        rows_out.append(dict(task_id=key, target_instance=label['target_instance_token'], target_center=target['translation'],
            closest_current_graph_distance_m=min(distances.values(),default=None),
            target_associated_node=next((n for n,r in matches.items() if r['instance']==label['target_instance_token']),None),
            current_vehicle_nodes=len(current), selected={a:dict(node=r['selected_node_id'],
                  match=matches.get(r['selected_node_id']), distance_to_target_m=distances.get(r['selected_node_id']))
                  for a,by_id in by_arm.items() if (r:=by_id[key])}))
    jsonl(run/'identity_diagnostics.jsonl',rows_out)


def audit_fast(out, method, inputs, predictions, labels):
    arm=out/method
    arm.mkdir()
    jsonl(arm/'predictions.jsonl',predictions)
    replay=arm/'audit_replay_inputs'
    replay.mkdir()
    jsonl(replay/'method_inputs.jsonl',inputs)
    category_names={c['token']:c['name'] for c in iter_records(ref.META/'category.json')}
    vehicle_ids={i['token'] for i in iter_records(ref.META/'instance.json')
                 if category_names[i['category_token']] in ref.POLICY['target_categories']}
    results=[optimized_audit.run(task,prediction,*labels[task['task_id']],vehicle_ids)
             for task,prediction in zip(inputs,predictions,strict=True)]
    jsonl(arm/'evaluation.jsonl',results)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run-id',required=True)
    cli.add_argument('--language',type=Path)
    cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--data',type=Path,default=DATA)
    cli.add_argument('--kinematic',action='store_true')
    cli.add_argument('--fast-audit',action='store_true')
    cli.add_argument('--arm',choices=(*ARMS,'both'),default='both')
    cli.add_argument('--print-instructions', action='store_true')
    args = cli.parse_args()
    records = tasks(args.pilot, args.data)
    if args.print_instructions:
        import json
        for text in sorted({t['instruction'] for t in records}):
            print(json.dumps(dict(instruction=text),ensure_ascii=False))
        return
    if not args.language:
        cli.error('--language is required after actual local Qwen3 inference')
    start=monotonic()
    assert shutil.disk_usage(ROOT).free > 20*1024**3
    language = {x['instruction']:x for x in rows(args.language)}
    run = experiment_directory('nuscenes','validation',args.run_id,create=True)
    snapshot=run/'source_snapshot'; snapshot.mkdir()
    shutil.copy2(args.language,run/'language_model_outputs.jsonl')
    for file in (Path(__file__),Path(current.__file__),Path(baseline.__file__),Path(legacy.__file__),Path(kinematic.__file__),Path(optimized_audit.__file__)):
        shutil.copy2(file, snapshot/file.name)
    dump(run/'protocol.json',dict(kinematic=args.kinematic, fast_audit=args.fast_audit, data=str(args.data), pilot=args.pilot, n=len(records), seed=17, language_sha256=sha(args.language),
                                  arm=args.arm, task_ids=[x['task_id'] for x in records], S2_6_source=str(SOURCE_RUN),
                                  baseline='historical follow rule run with the same Qwen and graph history',
                                  improved='candidate start/target directed lanes + track heading and age alignment; unique branch to target',
                                  no_gt_in_method=True, runtime_budget_s=900, storage_budget_bytes=256*1024**2))
    pred = {m:[] for m in ARMS if args.arm in ('both',m)}
    inputs = list(method_inputs(records))
    cached_prior = lru_cache(4)(baseline.load_reference_prior)
    with patch.object(baseline,'load_reference_prior',cached_prior):
        for task in inputs:
            lang = language[task['instruction']]
            assert monotonic()-start < 900
            if 'baseline' in pred:
                if lang['status']=='parsed':
                    assert lang['intent']['target_category']=='vehicle'
                    before = baseline.infer(task)
                else:
                    before = dict(task_id=task['task_id'],status='LANGUAGE_NOT_PARSED',selected_node_id=None,predicted_states=[])
                pred['baseline'].append(dict(before,language=lang))
            if 'directed' in pred:
                pred['directed'].append(current.infer(task,lang))
    if args.kinematic:
        pred = {name:[kinematic.finalize(row) for row in values] for name,values in pred.items()}
    for name, values in pred.items():
        jsonl(run/f'{name}_inference.jsonl', values)
    labels = truth_tables(inputs,args.pilot,args.data)
    write_identity_diagnostics(run, inputs, pred, labels)
    success = []
    metrics = {}
    for name, values in pred.items():
        auditor = audit_fast if args.fast_audit else audit_existing
        evaluation = auditor(run,name,inputs,values,labels)
        by_id = {r['task_id']:r for r in values}
        compliant = {r['task_id'] for r in values if r.get('kinematic_audit',{}).get('passed')}
        if args.kinematic:
            for row in evaluation:
                row['kinematic_passed']=row['task_id'] in compliant
                row['joint_success']=row['joint_success'] and row['kinematic_passed']
            jsonl(run/name/'final_evaluation.jsonl',evaluation)
        for row in evaluation:
            if row['joint_success']:
                truth,witness=labels[row['task_id']]
                success.append(dict(arm=name, scene=truth['scene'],frame_idx=truth['issue_frame_idx'],
                                    final_states=by_id[row['task_id']]['predicted_states'],
                                    target_instance=truth['target_instance_token'],witness=truth['witness']['path'],**row))
        metrics[name]=dict(task_count=len(evaluation),selection=sum(x['selected_identity_correct'] for x in evaluation),
                            trajectory=sum(x['predicted_trajectory_emitted'] for x in evaluation),
                            geometry=sum(x['trajectory_geometry_time_passed'] for x in evaluation),
                            success=sum(x['joint_success'] for x in evaluation),kinematic_passed=len(compliant),
                            statuses=Counter(x['method_status'] for x in evaluation),
                            failures=Counter(f for x in evaluation for f in x['failures']))
    jsonl(run/'success_cases.jsonl',success)
    dump(run/'summary.json',dict(eligible=len(inputs),metrics=metrics, elapsed_s=monotonic()-start))
    print(metrics)


if __name__=='__main__':
    main()

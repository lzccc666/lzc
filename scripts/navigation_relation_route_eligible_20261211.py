"""Freeze a GT-only short-range navigation cohort before comparing predictions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from conceptgraph.completion.nu_task_replay_20261125 import visible
from conceptgraph.navigation.single8_task_20261125 import label_matches, parse_query
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scenegraph.relation_single8_20261125 import COINCIDENT_M, MAX_DISTANCE_M, direction_for_delta
from scripts.vehicle_center_navigation_20261208 import OFFSETS, TASKS, VALIDATION, dump, jsonl, load_frames, read_json, sha

EGO_LIMIT_M = 20.
BATCH = VALIDATION / 'navigation_relation_route_batch_20261211_v1'
REFERENCE = VALIDATION / 'navigation_relation_route_gt_reachable_20261211_v1'


def freeze(out):
    reference_path = REFERENCE / 'certified_reachable_tasks_frozen.json'
    provenance_path = BATCH / 'pose_and_frame_provenance.json'
    metadata_path = TASKS / 'method_tasks.jsonl'
    scope_truth_path = TASKS / 'evaluation_only/GT_context.jsonl'
    witnesses_path = REFERENCE / 'oracle_reference_by_target.jsonl.gz'
    input_paths = [reference_path, provenance_path, metadata_path, scope_truth_path, witnesses_path, OFFSETS/'protocol.json']
    meta = {r['task_id']: r for r in jsonl(metadata_path)}
    refs = read_json(reference_path)
    assert sha(reference_path) == read_json(REFERENCE/'reference_summary.json')['cohort_sha256']
    needed = [meta[r['task_id']] for r in refs]
    assert len(refs) == 77 and all(r['protocol'] == 'legacy1115' for r in needed)
    frame_sources = {r['scene']:r for r in read_json(OFFSETS/'protocol.json')['scene_inputs']}
    protocols = dict(
        source='independently GT-certified 77 approach tasks from original rear axle at rest',
        original_visibility='target and reference annotation center visible in CAM_FRONT under the original projection test and original GT scope',
        ego_rule='ground XY from rear axle to object center, inclusive; target and reference both within the same limit',
        ego_limit_m=EGO_LIMIT_M, pair_rule='ground center-to-center XY, distinct; same single8 CAM_FRONT projection direction rule as method',
        object_pair_distance_max_m=MAX_DISTANCE_M, object_pair_distance_min_exclusive_m=COINCIDENT_M,
        reference_motion='target identity belongs to original acceptable set; its official geometry has an independently audited timed path',
        source_sha256={str(p):sha(p) for p in input_paths}, this_script_sha256=sha(Path(__file__)),
        frame_sources={t['scene']:frame_sources[t['scene']]['paths']['frames'] for t in needed})
    dump(out / 'qualification_protocol.json', protocols)
    poses = {(r['scene'],r['sample_token']):r for r in read_json(provenance_path)}
    views = {(f['scene'],f['sample_token']):f['views']['CAM_FRONT'] for f in load_frames(needed, frame_sources)}
    ground_truth = {(r['scene'],r['sample_token']):r['objects'] for r in jsonl(scope_truth_path)
                    if r['protocol']=='legacy1115' and (r['scene'],r['sample_token']) in views}
    gt_routes = {}
    with gzip.open(witnesses_path,'rt',encoding='utf-8') as stream:
        for record in map(json.loads, stream):
            gt_routes[record['scene'],record['sample_token'],record['instance_token']]=record
    all_rows = []
    for ref in refs:
        key=(ref['scene'],ref['sample_token'])
        query=parse_query(ref['query'])
        view=views[key]
        xy=np.asarray(poses[key]['rear_axle_pose'])[:2,3]
        forward=np.asarray(view['camera_pose'])[:2,2]
        gt=ground_truth[key]
        gt_objects={o['instance_token']:o for o in gt}
        def xyz(o):
            return np.asarray(o['center'])
        def ego_distance(o):
            return float(np.linalg.norm(xyz(o)[:2]-xy))
        visible_targets=[gt_objects[t] for t in ref['reachable_instances'] if t in gt_objects and visible(gt_objects[t]['center'],view)]
        in_range_targets=[o for o in visible_targets if ego_distance(o) <= EGO_LIMIT_M and o['category'] in query['target_categories']]
        pairs=[]
        relation_evidence=Counter()
        for a in in_range_targets:
            for b in gt:
                if b['instance_token']==a['instance_token'] or b['category'] not in query['anchor_categories'] or not visible(b['center'],view):
                    continue
                if ego_distance(b)>EGO_LIMIT_M:
                    relation_evidence['anchor_outside_ego_radius']+=1
                    continue
                dxy=xyz(a)[:2]-xyz(b)[:2]
                d=float(np.linalg.norm(dxy))
                direction=direction_for_delta(dxy,forward)
                if not COINCIDENT_M < d <= MAX_DISTANCE_M:
                    relation_evidence['pair_outside_edge_range']+=1
                    continue
                if not label_matches(direction,query['relation']):
                    relation_evidence['pair_direction_mismatch']+=1
                    continue
                target,anchor=a['instance_token'],b['instance_token']
                witness=gt_routes[key+(target,)]
                assert witness['correct_clear_near_route'] and witness['selected_node_id']==target
                pairs.append(dict(target=target,anchor=anchor,target_to_ego_m=ego_distance(a),anchor_to_ego_m=ego_distance(b),
                    target_to_anchor_m=d,ground_truth_direction=direction,reference_path_m=witness['path_length_m'],
                    target_center=a['center'],anchor_center=b['center'],target_category=a['category'],anchor_category=b['category']))
        if not visible_targets:
            reason='no_certified_target_in_current_front_camera'
        elif not in_range_targets:
            reason='no_certified_target_in_ego_range'
        elif not pairs:
            reason='no_GT_pair_meets_conditions'
        else:
            reason='qualified'
        eligible=sorted({p['target'] for p in pairs})
        all_rows.append(dict(ref, qualification=reason, eligible_target_instances=eligible, pairs=pairs,
                             relation_nonmatches=relation_evidence))
    qualified=[r for r in all_rows if r['qualification']=='qualified']
    dump(out/'qualification_by_task.json',all_rows)
    dump(out/'qualified_tasks_frozen.json',qualified)
    by_scene=Counter(r['scene'] for r in qualified)
    stats=dict(tasks_input=len(refs),qualified=len(qualified),unique_scenes=len(by_scene),by_scene=by_scene,
               by_qualification=Counter(r['qualification'] for r in all_rows),
               pairs=sum(len(r['pairs']) for r in qualified),frozen_sha256=sha(out/'qualified_tasks_frozen.json'))
    for left in ('target_to_ego_m','anchor_to_ego_m','target_to_anchor_m'):
        values=[p[left] for r in qualified for p in r['pairs']]
        if values:
            stats[left]=dict(min=min(values),median=float(np.median(values)),max=max(values))
    dump(out/'qualification_summary.json',stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='navigation_relation_route_ego20_gt_qualified_20261211_v1')
    args=parser.parse_args()
    out=experiment_directory('nuscenes','validation',args.run_id,create=True)
    (out/'source_snapshot').mkdir()
    shutil.copy2(__file__,out/'source_snapshot'/Path(__file__).name)
    freeze(out)


if __name__=='__main__':
    main()

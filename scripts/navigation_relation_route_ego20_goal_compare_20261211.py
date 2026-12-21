"""Test a closer approach goal against the frozen original front-20m route on the same tasks."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
from time import monotonic
from unittest.mock import patch

import numpy as np
from shapely.geometry import shape

from conceptgraph.completion.nu_task_replay_20261125 import visible
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.completion.reference_regions import RegionPolicy, load_reference_prior, make_context
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scenegraph import relation_single8_20261125 as relations
from scripts.navigation_relation_route_ablation_20261211 import evaluate, planner, single8
from scripts.navigation_relation_route_batch_20261211 import ARMS, geometry_available, run_selected, unavailable
from scripts.navigation_relation_route_eligible_20261211 import BATCH, EGO_LIMIT_M
from scripts.navigation_relation_route_retrieval_pilot_20261211 import annotations
from scripts.vehicle_center_navigation_20261208 import OFFSETS, PLANNER, TASKS, VALIDATION, dump, jsonl, load_frames, read_json, sha

QUALIFIED = VALIDATION / 'navigation_relation_route_ego20_gt_qualified_20261211_v1'
CONFIGS = ('front_20m', 'front_20m_goal6m')


def choose(text, nodes, frame, predictions, arm):
    pose = np.asarray(frame['views']['CAM_FRONT']['camera_pose'])
    args = ('legacy1115', text, nodes, predictions, pose, frame['frame_idx'], frame['render_timestamp_s'])
    if arm == 'with_edges':
        return single8.select(*args)
    query = single8.parse_query(text)
    with patch.object(single8, 'parse_query', return_value=dict(query, relation=None)), patch.object(
            relations, 'build_edges_from_centers', return_value=[]):
        return single8.select(*args)


def select_nodes(frame, ego, config):
    cams = ('CAM_FRONT',) if config.startswith('front') else tuple(frame['views'])
    payload = frame['methods']['S2_6']
    projected = [n for n in payload['nodes'] if any(visible(n['center_world_m'], frame['views'][c]) for c in cams)]
    near = [n for n in projected if np.linalg.norm(np.asarray(n['center_world_m'][:2])-ego) <= EGO_LIMIT_M]
    if config == 'six_current_20m':
        return [n for n in near if n['motion_time']['current_update']], near
    if config == 'front_original':
        return projected, projected
    return near, near


def report_configuration(case_records):
    groups = {name: defaultdict(Counter) for name in ('all', 'robustness_split_largest_scene', 'robustness_split_other_scenes')}
    for row in case_records:
        grp = 'robustness_split_largest_scene' if row['scene']=='scene-0095' else 'robustness_split_other_scenes'
        for phase in ('all',grp):
            for method, ablation in row['configs'].items():
                hits = []
                for arm in ARMS:
                    evidence = ablation[arm]
                    groups[phase][method,arm].update(
                        tasks=1, target_in_scope=int(evidence['target_in_scope']),
                        target_in_eligible_candidates=int(evidence['target_in_eligible_candidates']),
                        selected=int(evidence['relation_choice']['selected_original_index'] is not None),
                        selected_correct=int(evidence['retrieval_correct']),
                        valid_target_geometry=int(bool(evidence['semantic_candidates'])),
                        routes_generated=int(evidence['route_generated']),
                        body_clear=int(evidence['body_clear']),
                        target_correct_route=int(evidence['route_generated'] and evidence['retrieval_correct']),
                        routes_correct=int(evidence['correct_clear_near_route']))
                    hits.append(evidence['correct_clear_near_route'])
                groups[phase][method,'paired'].update(
                    both=int(all(hits)), only_with=int(hits[0] and not hits[1]),
                    only_without=int(hits[1] and not hits[0]), neither=int(not any(hits)))
    return {r:{m:{a:g[m,a] for a in (*ARMS,'paired')} for m in CONFIGS} for r,g in groups.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='navigation_relation_route_ego20_goal_compare_20261211_v1')
    args=parser.parse_args()
    begun=monotonic()
    cohort_path=QUALIFIED/'qualified_tasks_frozen.json'
    qualified=read_json(cohort_path)
    assert sha(cohort_path)==read_json(QUALIFIED/'qualification_summary.json')['frozen_sha256']
    assert len(qualified)==32
    meta_path=TASKS/'method_tasks.jsonl'
    meta={r['task_id']:r for r in jsonl(meta_path)}
    poses_path=BATCH/'pose_and_frame_provenance.json'
    poses={(r['scene'],r['sample_token']):r for r in read_json(poses_path)}
    source_path=OFFSETS/'protocol.json'
    sources={r['scene']:r for r in read_json(source_path)['scene_inputs']}
    input_ids={r['task_id'] for r in qualified}
    out=experiment_directory('nuscenes','validation',args.run_id,create=True)
    (out/'source_snapshot').mkdir()
    for p in (Path(__file__),Path(planner.__file__),Path(single8.__file__)):
        shutil.copy2(p,out/'source_snapshot'/p.name)
    old_cases_path=VALIDATION/'navigation_relation_route_ego20_camera_compare_20261211_v1'/'by_task.jsonl.gz'
    dump(out/'comparison_protocol.json',dict(
        configs=dict(front_20m='reuse initial front-20m results, predicted target box maximum approach distance of 8m',
                     front_20m_goal6m='same prediction and planner, maximum distance in predicted endpoint proposals 6m'),
        obstacle_policy='planning uses geometrically valid objects from the corresponding scope even if not current; no ground truth obstacle injected into inference',
        arms='single8 original direction selection versus same code with direction/reference requirement off',
        padding_m=.05, inputs_sha256={str(p):sha(p) for p in (cohort_path,meta_path,poses_path,source_path,old_cases_path)},
        scenes={r['scene']:sources[r['scene']]['paths']['frames'] for r in qualified}, source_sha256=sha(Path(__file__)),
        audit='same GT qualification and reference scope; successful chosen target must be eligible; independent sweep and 2–8m terminal hold',
        scope='exploratory paired comparison; largest-scene vs other-scenes stratification, single exploratory policy derived from full-cohort endpoint failure inspection; no holdout confirmation',
        effective_max_runtime_s=600))
    frames=load_frames([meta[r['task_id']] for r in qualified],sources)
    source_frames={(f['scene'],f['sample_token']):f for f in frames}
    official=annotations({r['sample_token'] for r in qualified})
    prev={r['task_id']:r for r in map(json.loads,gzip.open(old_cases_path,'rt')) if r['task_id'] in input_ids}
    all_records=[]
    prior_cache={}
    maps={}
    context_cache={}
    mapping_cache={}
    used_plans={}
    vehicle=read_json(PLANNER/'manifest.json')['vehicle']
    for index, ref in enumerate(qualified):
        scene,sample=ref['scene'],ref['sample_token']
        key=scene,sample
        tid=ref['task_id']
        allowed=set(ref['eligible_target_instances'])
        data=poses[key]
        f=source_frames[key]
        rear=np.asarray(data['rear_axle_pose'])
        map_name=data['map_location']
        if map_name not in maps:
            maps[map_name]=planner.MethodMap(map_name)
            prior_cache[map_name]=load_reference_prior(map_name)
        if key not in context_cache:
            payload,road,lanes,obstacles=make_context(prior_cache[map_name],data,official[sample],RegionPolicy())
            official_footprints={o['instance_token']:shape(o['polygon_geojson']) for o in payload['objects']}
            context_cache[key]=road,lanes,official_footprints,obstacles
        context=context_cache[key]
        pred=f['methods']['S2_6']['predictions']
        # One scoring reference for all four configurations, so expansion of
        # scope cannot create a new allowed identity. Include scene distractors
        # from the original front-camera scoring scope.
        view_truth=front_truth_for_sample(key)
        aggregate={}
        for method in CONFIGS:
            records, obstacle_records=select_nodes(f,rear[:2,3],method)
            local_objects={}
            for n in obstacle_records:
                i=n['original_index']
                assert n['node_id']==pred[i]['node_id']
                if geometry_available(pred[i]):
                    local_objects[i]=pred[i]
            key_mapping=key,method
            if key_mapping not in mapping_cache:
                match=object_frame_metrics([dict(category=n['category'], center=n['center_world_m']) for n in records],
                                           view_truth,threshold_m=3.)['matches']
                mapping_cache[key_mapping]={records[j['prediction_index']]['original_index']:view_truth[j['truth_index']]['instance_token']
                                            for j in match}
            mapping=mapping_cache[key_mapping]
            ids={pred[i]['node_id']:identity for i,identity in mapping.items()}
            task=dict(task_id=tid, scene=scene, issue_frame_idx=ref['frame_idx'], sample_token=sample,
                map_location=map_name,instruction=ref['query'],rear_axle_reference_world_pose=rear.tolist(),
                rear_axle_yaw_rad=float(np.arctan2(rear[1,0],rear[0,0])),initial_speed_mps=0.,initial_steering_rad=0.,
                prediction_frame=dict(camera_pose=data['camera_pose'],frame_idx=ref['frame_idx'],objects=list(local_objects.values())))
            index_by_original={i:n for n,i in enumerate(local_objects)}
            ablation={}
            order=ARMS if index%2==0 else ARMS[::-1]
            for arm in order:
                selected=choose(ref['query'],records,f,pred,arm)
                chosen=selected['selected_original_index']
                if method=='front_20m':
                    old=prev[tid]['configs']['front_20m'][arm]
                    assert selected==old['relation_choice']
                    omit={'assigned_identity','correct_target','top_ranked_correct','route_generated','body_clear','control_valid',
                          'terminal_2_to_8_m','correct_clear_near_route','accepted_target_in_ranked_candidates',
                          'relation_choice','retrieval_correct','retrieval_identity','target_in_scope','target_in_eligible_candidates'}
                    route={k:v for k,v in old.items() if k not in omit}
                elif chosen is None:
                    route=unavailable(task,'RETRIEVAL_'+selected['status'])
                elif chosen not in index_by_original:
                    route=unavailable(task,'SELECTED_PREDICTED_TARGET_HAS_NO_VALID_EXTENT')
                else:
                    plan_key=key,tuple(local_objects),chosen
                    if plan_key not in used_plans:
                        original_run=planner.run_task
                        def limited_goal(task_input, road_map):
                            return original_run(task_input, road_map, policy=dict(planner.POLICY, maximum_approach_distance_m=6.))
                        with patch.object(planner,'run_task',side_effect=limited_goal):
                            used_plans[plan_key]=run_selected(task,maps[map_name],index_by_original[chosen],.05)
                    route=dict(used_plans[plan_key],task_id=tid)
                e=evaluate(route,task,allowed,ids,context,vehicle)
                e.update(relation_choice=selected,retrieval_correct=mapping.get(chosen) in allowed,
                    retrieval_identity=mapping.get(chosen),target_in_scope=bool(allowed & set(mapping.values())),
                    target_in_eligible_candidates=any(mapping.get(i) in allowed for i in selected['candidate_ids']))
                ablation[arm]=e
            aggregate[method]=ablation
        all_records.append(dict(task_id=tid,scene=scene,sample_token=sample,frame_idx=ref['frame_idx'],
                                query=ref['query'],eligible_target_instances=sorted(allowed),configs=aggregate))
        print(f"{index+1}/{len(qualified)} {tid}",flush=True)
    with gzip.open(out/'by_task.jsonl.gz','wt',encoding='utf-8') as stream:
        for r in all_records:
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    result=report_configuration(all_records)
    summary=dict(configurations=result, qualified_tasks=len(qualified), seconds=monotonic()-begun)
    dump(out/'summary.json',summary)
    print(json.dumps(result['all'],ensure_ascii=False,indent=2),flush=True)


from functools import lru_cache


@lru_cache(maxsize=1)
def front_truth():
    return {(r['scene'],r['sample_token']):r['objects'] for r in jsonl(TASKS/'evaluation_only/frame_truth.jsonl')
            if r['protocol']=='legacy1115'}


def front_truth_for_sample(key):
    return front_truth()[key]


if __name__=='__main__':
    main()

"""Replay review-only parking candidates from native S2_6 predictions and shared HD map."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import shutil
from time import monotonic
from types import SimpleNamespace

import numpy as np
from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.strtree import STRtree

from conceptgraph.completion.map_constraint_ablation import polygon_with_holes
from conceptgraph.completion.navbench_stage1_20261124 import dump, sha
from conceptgraph.completion.navsemantic_tasks_20261124 import META, yaw
from conceptgraph.completion.reference_regions import object_polygon
from conceptgraph.navigation.navstage2_20261124 import prediction_polygon
from conceptgraph.navigation import parking_candidate_replay_20261211 as planner
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from conceptgraph.scenegraph.relation_single8_20261125 import axes, query_pair
from scripts.lane_instruction_batch_20261211 import MAPS, read_prior
from scripts.prepare_follow_ground_truth_20261211 import SOURCE, SOURCE_DATA, load, request

SOURCES = experiment_directory('nuscenes','validation',SOURCE)
COHORT = experiment_directory('nuscenes','validation','selected69_range50_20261210_v1')/'protocol.json'
MANIFEST = SOURCE_DATA/'manifest.json'
KINDS = {'behind_vehicle':'停在右前方那辆停着的车后面。',
         'pedestrian_curb':'在前面行人最近的路边停一下。',
         'between_vehicles':'停进前面那两辆并排车中间的空位。'}
MAX_WALL = 850.
MAX_OUTPUT = 100_000_000


@lru_cache(maxsize=4)
def map_model(location):
    base=read_prior(location)
    layer=load(base.path); nodes={n['token']:n for n in layer['node']}; polygons={p['token']:p for p in layer['polygon']}
    def areas(name):
        shapes=[]
        for r in layer[name]:
            if r['polygon_token'] not in polygons:
                continue
            row=polygons[r['polygon_token']]
            ring=lambda tokens: [(nodes[t]['x'],nodes[t]['y']) for t in tokens]
            polygon=Polygon(ring(row['exterior_node_tokens']),[ring(h['node_tokens']) for h in row.get('holes',[])])
            polygon=make_valid(polygon) if not polygon.is_valid else polygon
            if not polygon.is_empty:
                shapes.append(polygon)
        return shapes
    walks=areas('walkway'); forbidden=walks+areas('ped_crossing')
    bounds=list(base.road.geoms) if base.road.geom_type=='MultiPolygon' else [base.road]
    centerlines=list(base.lines.values())
    return SimpleNamespace(base=base, walks=walks, walk_tree=STRtree(walks), forbidden=forbidden,
                           forbidden_tree=STRtree(forbidden), bounds=bounds,bounds_tree=STRtree(bounds),
                           centerlines=centerlines,lane_tree=STRtree(centerlines))


def truth_rows(annotations, categories, attributes):
    result=[]
    for r in annotations:
        raw=categories[r['instance_token']]
        cat='pedestrian' if raw.startswith('human.pedestrian') else raw.removeprefix('vehicle.')
        motion=[attributes[a] for a in r['attribute_tokens']]
        result.append(dict(id=r['instance_token'],category=cat,raw_category=raw,polygon=object_polygon(r),
                           center=np.array(r['translation'][:2]), stationary='vehicle.parked' in motion,
                           yaw=yaw(r), annotation=r, attributes=motion))
    return result


def graph_rows(frame):
    method=frame['methods']['S2_6']; rows=method['predictions']
    nodes={str(n['node_id']):n for n in method['nodes']}
    results=[]
    for r in rows:
        key=str(r['node_id']); state=nodes[key]
        if (r['state_measurement_age_s']>1.05 or not r.get('extent')):
            continue
        try:
            geom=prediction_polygon(r)
        except (TypeError,ValueError):
            continue
        results.append(dict(id=key, category=r['category'],polygon=geom,
                            center=np.array(r['center'][:2]),
                            stationary=(r.get('velocity_mps') is not None and r['velocity_mps']<.65
                                        and (r.get('num_detections') or 0)>=3),
                            yaw=state.get('body_heading_world_rad'), current_measurement=True,
                            age_s=r['state_measurement_age_s']))
    relations=method['relation_node_registry']
    edges=[dict(e,source=relations[str(e['source'])],target=relations[str(e['target'])]) for e in method['edges']]
    return results,edges


def goal_is_clear(candidate, drive, forb_tree, obs_tree):
    cost, ctr, direction, refs, lane, fact=candidate
    goal=VehicleState(*(ctr-planner.CENTER_SHIFT*planner.axis(direction)),direction)
    body=footprint_polygon(goal).buffer(planner.CLEARANCE/.998)
    return goal if drive.covers(body) and not len(forb_tree.query(body,predicate='intersects')) and not len(obs_tree.query(body,predicate='intersects')) else None


def match_truth_refs(refs, objects, kind):
    result=[]; used=set()
    for r in refs:
        options=sorted((np.linalg.norm(q['center']-r['center']), q['id'],q) for q in objects
                       if q['category']==r['category'] and q['id'] not in used and (kind=='pedestrian_curb' or q['stationary']))
        if not options or options[0][0] > (1.75 if kind=='pedestrian_curb' else 2.5):
            return None
        d,k,q=options[0]; used.add(k)
        result.append((r,q,float(d)))
    return result


def relation_audit(kind, goal, model, start, drive, matches):
    actual=[q for _,q,_ in matches]
    origin=np.array([start.x,start.y]); fwd=planner.axis(start.yaw_rad); point=Point(goal.x,goal.y)
    body=footprint_polygon(goal); ctr=np.array(body.centroid.coords[0]); u=planner.axis(goal.yaw_rad); v=planner.left(u)
    if kind=='behind_vehicle':
        q=actual[0]; f=planner.axis(q['yaw']); left=planner.left(f)
        back,_,_=planner.support(q,f,left)
        along=(ctr-q['center'])@f; lateral=abs((ctr-q['center'])@left)
        gap=float(back-max((np.array(body.exterior.coords)-q['center'])@f))
        valid=planner.direction_for_delta(q['center']-origin,fwd)=='front_right' and along<0 and lateral<=1.15 and .17<=gap<=4.3 and abs(planner.signed_angle(goal.yaw_rad,q['yaw']))<=math.radians(17)
        return dict(passed=bool(valid), official_rear_gap_m=gap, lateral_error_m=float(lateral))
    if kind=='pedestrian_curb':
        person=actual[0]; p=Point(person['center']); curb=drive.boundary.interpolate(drive.boundary.project(p))
        walk_match=bool(len(model.walk_tree.query(p,predicate='dwithin',distance=.6)))
        heading=(person['center']-origin)@fwd>2
        valid=walk_match and heading and p.distance(body)<=5. and body.distance(curb)<=2.8
        return dict(passed=bool(valid), distance_body_to_person_m=p.distance(body), distance_body_to_nearest_road_boundary_m=body.distance(curb), official_person_near_walkway=walk_match)
    a,b=sorted(actual,key=lambda o:o['center']@v)
    one=np.array(a['polygon'].exterior.coords); other=np.array(b['polygon'].exterior.coords)
    left_edge=float(max(one@v)); right_edge=float(min(other@v)); body_v=np.array(body.exterior.coords)@v
    longitudinal=abs(float((ctr-(a['center']+b['center'])/2)@u)); yaw_errors=[abs(math.sin(planner.signed_angle(goal.yaw_rad,z['yaw']))) for z in (a,b)]
    valid=left_edge+.10<=min(body_v) and right_edge-.10>=max(body_v) and longitudinal<=1.45 and max(yaw_errors)<=math.sin(math.radians(17))
    return dict(passed=bool(valid),official_gap_width_m=right_edge-left_edge,longitudinal_error_m=longitudinal,maximum_yaw_error_sine=max(yaw_errors))


def payload(candidate, trajectory, task, matches, audit, semantic_edge, model, drive):
    cost,center,direction,refs,lane,fact=candidate
    start=VehicleState(**task['start'])
    out=dict(task, task_id=f'{task["scene"]}:f{task["frame_idx"]}:{task["task_type"]}',
             instruction=KINDS[task['task_type']],status='pending_human_review',
             official_parking_label=False, actual_execution=False, uses_current_s2_6=True,
             static_object_audit=True, checks_nearby_future_motion=False,
             requests_parking_permission_review=True, language_parse='fixed small intent vocabulary',
             segments=trajectory, goal=dict(center_xy=center.tolist(),yaw_rad=direction),
             semantic_fact=fact, official_relation_audit=audit, native_object_edge=semantic_edge,
             length_m=sum(s['arc_length_m'] for s in trajectory),
             contains_reverse=any(s['gear']<0 for s in trajectory),
             goal_center_on_lane=bool(len(model.base.index.query(Point(center),predicate='covered_by'))),
             candidate_basis='prediction geometry and official shared road/map; reference identities and official boxes checked only after method plan selected',
             references=[dict(node_id=r['id'],category=r['category'],predicted_center=r['center'].tolist(),
                        official_instance=q['id'],official_center=q['center'].tolist(),source_match_distance_m=d,
                        official_annotation=q['annotation']) for r,q,d in matches])
    return out


def work(arg):
    task,frame,annotations,categories,attributes=args_unpack(arg)
    assert frame['GT_in_method'] is False
    model=map_model(task['map_location']); start=VehicleState(**task['start']); start_p=Point(start.x,start.y)
    drive=planner.local_road(model,start_p)
    if drive.is_empty or not drive.covers(footprint_polygon(start).buffer(planner.CLEARANCE/.998)):
        return [],Counter({'start_outside_static_road':1})
    forbidden=[model.forbidden[i] for i in model.forbidden_tree.query(drive,predicate='intersects')]
    if any(footprint_polygon(start).intersects(p) for p in forbidden):
        return [],Counter({'start_on_walkway_or_crossing':1})
    forbid_tree=STRtree(forbidden)
    preds,edges=graph_rows(frame)
    pg=[p['polygon'] for p in preds if p['polygon'].intersects(drive)]
    pred_tree=STRtree(pg)
    if len(pred_tree.query(footprint_polygon(start),predicate='intersects')):
        return [],Counter({'predicted_initial_collision':1})
    counters=Counter(); cases=[]
    truth=None
    for kind in WORK_KINDS:
        candidates=sorted(planner.target_candidates(kind,model,start,drive,preds),key=lambda v:v[0])
        counts=0; proposed=0
        for cand in candidates:
            goal=goal_is_clear(cand,drive,forbid_tree,pred_tree)
            if goal is None:
                continue
            refs=cand[3]
            edge=query_pair(edges,refs[0]['id'],refs[1]['id']) if kind=='between_vehicles' else None
            if kind=='between_vehicles' and edge is None:
                continue
            counts+=1
            counters[f'{kind}:eligible_predicted_pose']+=1
            maximum=24 if kind=='behind_vehicle' else 5
            review_more=REVIEW_POOL and kind=='behind_vehicle' and proposed<8 and counts<maximum
            plan=planner.plan(start,goal,kind,drive,forbidden,pg)
            if plan is None:
                if counts>=maximum:
                    break
                continue
            counters[f'{kind}:has_prediction_space_plan']+=1
            proposed+=1
            # The default is an untouched, first-plan evaluation. Review-pool
            # mode retains separate graph-origin alternatives for manual review.
            if truth is None:
                truth=truth_rows(annotations,categories,attributes)
            refs_truth=match_truth_refs(refs,truth,kind)
            if not refs_truth:
                counters[f'{kind}:official_reference_not_matched']+=1
                if review_more:
                    continue
                break
            audit=relation_audit(kind,goal,model,start,drive,refs_truth)
            if not audit['passed']:
                counters[f'{kind}:official_relation_failure']+=1
                if review_more:
                    continue
                break
            tg=[x['polygon'] for x in truth if x['polygon'].intersects(drive)]
            # Re-create the exact source curve and its conservative sweep.
            independent=[]
            for seg in plan:
                cp=np.array(seg['curve_control_xy']); v0=cp[1]-cp[0]; v1=cp[-1]-cp[-2]
                sg=planner.curve_segment(cp[0],cp[-1],math.atan2(v0[1],v0[0]),math.atan2(v1[1],v1[0]),np.linalg.norm(v0),np.linalg.norm(v1))
                if sg is None:
                    break
                proof=planner.audit_segment(sg,seg['gear'],drive,forbidden,tg)
                if proof is None:
                    break
                independent.append(min(proof['swept_intervals'],seg['swept_intervals']))
            if len(independent)==len(plan):
                item=payload(cand,plan,dict(task,task_type=kind),refs_truth,audit,edge,model,drive)
                item['independent_static_sweep_intervals']=sum(independent)
                if REVIEW_POOL:
                    item.update(audit_selected_from_predicted_alternatives=True, predicted_feasible_rank=proposed,
                        candidate_basis='all alternatives generated solely from predictions and shared HD map; review set found by independent official-box audit, not evaluated as autonomous top-one selection')
                cases.append(item)
                counters[f'{kind}:geometrically_passed_pending_review']+=1
            else:
                counters[f'{kind}:official_sweep_failure']+=1
                if review_more:
                    continue
            break
    return cases,counters


def official_work(arg):
    task,frame,annotations,categories,attributes=arg
    model=map_model(task['map_location']); start=VehicleState(**task['start']); start_p=Point(start.x,start.y)
    # The separately labeled review prototype may include contiguous mapped parking-area geometry.
    raw_road=planner.local_road(model,start_p)
    from shapely.ops import unary_union
    parking=[model.base.parking[i][1] for i in model.base.parking_index.query(raw_road,predicate='intersects')]
    local_bays=[p.intersection(start_p.buffer(55)) for p in parking if p.distance(start_p)<55.]
    drive=unary_union([raw_road,*local_bays])
    counters=Counter(); cases=[]; truth=None
    if drive.is_empty or not drive.covers(footprint_polygon(start).buffer(planner.CLEARANCE/.998)):
        return cases,Counter({'start_outside_static_road':1})
    forbidden=[model.forbidden[i] for i in model.forbidden_tree.query(drive,predicate='intersects')]
    forbid_tree=STRtree(forbidden)
    if len(forbid_tree.query(footprint_polygon(start).buffer(planner.CLEARANCE/.998),predicate='intersects')):
        return cases,Counter({'start_on_walkway_or_crossing':1})
    truth=truth_rows(annotations,categories,attributes)
    tg=[x['polygon'] for x in truth if x['polygon'].intersects(drive)]
    truth_tree=STRtree(tg)
    if len(truth_tree.query(footprint_polygon(start).buffer(planner.CLEARANCE/.998),predicate='intersects')):
        return cases,Counter({'official_initial_collision':1})
    predictions,edges=graph_rows(frame)
    for kind in OFFICIAL_KINDS:
        candidates=sorted(planner.target_candidates(kind,model,start,drive,truth,official=True),key=lambda v:v[0])
        for cand in candidates:
            goal=goal_is_clear(cand,drive,forbid_tree,truth_tree)
            if goal is None:
                continue
            audit=relation_audit(kind,goal,model,start,drive,[(None,q,0) for q in cand[3]])
            if not audit['passed']:
                continue
            counters[f'{kind}:eligible_official_pose']+=1
            plan=planner.plan(start,goal,kind,drive,forbidden,tg)
            if plan is None:
                continue
            used=set(); metadata=[]
            for q in cand[3]:
                options=sorted((np.linalg.norm(q['center']-o['center']),o['id'],o) for o in predictions
                    if o['category']==q['category'] and o['id'] not in used)
                d,key,pred=options[0] if options and options[0][0] <= 2.5 else (None,None,None)
                if key is not None:
                    used.add(key)
                metadata.append(dict(node_id=key,category=q['category'],predicted_center=pred['center'].tolist() if pred else q['center'].tolist(),
                    graph_match_available=pred is not None,official_instance=q['id'],official_center=q['center'].tolist(),
                    source_match_distance_m=float(d) if d is not None else None,official_annotation=q['annotation']))
            edge=query_pair(edges,*[t['node_id'] for t in metadata]) if len(metadata)==2 and all(t['node_id'] for t in metadata) else None
            output=payload(cand,plan,dict(task,task_type=kind),[(q,q,0.) for q in cand[3]],audit,edge,model,drive)
            output.update(uses_current_s2_6=False, references=metadata, independent_static_sweep_intervals=sum(s['swept_intervals'] for s in plan),
                candidate_basis='official current boxes guide the parking pose and obstacle checks; S2_6 nodes plotted only',
                official_geometry_assisted=True)
            cases.append(output); counters[f'{kind}:geometrically_passed_pending_review']+=1
            break
    return cases,counters


def args_unpack(job):
    task,frame,annotations,instances,attrs=job
    return task,frame,annotations,instances,attrs


def schedule(stride):
    records={r['scene']:request(r) for r in load(MANIFEST)['scenes'] if r['scene'] in load(COHORT)['kept_scenes']}
    samples={g['sample_token'] for r in records.values() for g in r['groups'] if g['frame_idx']%stride==0}
    lidar = {r['sample_token']:r for r in iter_records(META/'sample_data.json') if r['is_key_frame'] and '/LIDAR_TOP/' in r['filename'] and r['sample_token'] in samples}
    pose_ids={r['ego_pose_token'] for r in lidar.values()}
    poses={r['token']:r for r in iter_records(META/'ego_pose.json') if r['token'] in pose_ids}
    locs={r['token']:r['location'] for r in iter_records(META/'log.json')}
    labels=defaultdict(list)
    for r in iter_records(META/'sample_annotation.json'):
        if r['sample_token'] in samples:
            labels[r['sample_token']].append(r)
    instances={r['instance_token'] for l in labels.values() for r in l}
    categories={r['token']:r['name'] for r in iter_records(META/'category.json')}
    instances={r['token']:categories[r['category_token']] for r in iter_records(META/'instance.json') if r['token'] in instances}
    attrs={r['token']:r['name'] for r in iter_records(META/'attribute.json')}
    return records,samples,lidar,poses,locs,labels,instances,attrs


def jobs(data):
    from scripts.run_follow_graph_20261211 import compressed_rows
    records, samples, lidar, poses, locs, labels, instances, attrs=data
    for scene,r in sorted(records.items()):
        directory=SOURCES/scene
        path=next(p for p in (directory/'frames.jsonl.xz',directory/'frames.jsonl.gz') if p.is_file())
        for frame in compressed_rows(path):
            token=frame['sample_token']
            if token in samples:
                pose=poses[lidar[token]['ego_pose_token']]
                t=dict(scene=scene,frame_idx=frame['frame_idx'],sample_token=token,
                       map_location=locs[r['log_token']], issue_time_s=lidar[token]['timestamp']/1e6,
                       start=asdict(VehicleState(*pose['translation'][:2],yaw(pose))),
                       frame_source=str(path))
                yield t,frame,labels[token],{a['instance_token']:instances[a['instance_token']] for a in labels[token]},attrs


def main():
    global OFFICIAL_KINDS, WORK_KINDS, REVIEW_POOL
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--run-id',required=True); args.add_argument('--workers',type=int,default=12)
    args.add_argument('--stride',type=int,default=3); args.add_argument('--official-geometry-review',action='store_true')
    args.add_argument('--official-only',choices=('behind_vehicle','between_vehicles'))
    args.add_argument('--behind-review-pool',action='store_true'); args=args.parse_args()
    if args.behind_review_pool and args.official_geometry_review:
        raise ValueError('review pool generates alternatives from predictions only')
    OFFICIAL_KINDS=(args.official_only,) if args.official_only else ('behind_vehicle','between_vehicles')
    REVIEW_POOL=args.behind_review_pool
    WORK_KINDS=('behind_vehicle',) if REVIEW_POOL else tuple(KINDS)
    if shutil.disk_usage(ROOT).free<20*1024**3:
        raise RuntimeError('require at least 20 GiB free')
    started=monotonic(); dest=experiment_directory('nuscenes','validation',args.run_id,create=True)
    source_files=[Path(__file__),Path(planner.__file__)]
    dump(dest/'protocol.json',dict(seed=17, tasks=KINDS, stride=args.stride, maximum_wall_s=MAX_WALL,
         maximum_new_bytes=MAX_OUTPUT, official_geometry_review=args.official_geometry_review, official_kinds=OFFICIAL_KINDS if args.official_geometry_review else None,
         audit_selected_review_pool=REVIEW_POOL, scopes='static snapshot. pending review of parking permission, unknown occupancy, road topology and dynamic conflicts',
         versions={str(p.resolve()):sha(p) for p in [*source_files,MANIFEST,COHORT,*sorted(MAPS.glob('*.json'))]}))
    snapshot=dest/'source_snapshot'; snapshot.mkdir()
    for p in source_files:
        shutil.copy2(p,snapshot/p.name)
    data=schedule(args.stride)
    print('BEGIN',len(data[1]),flush=True)
    for loc in sorted({data[4][r['log_token']] for r in data[0].values()}):
        map_model(loc)
    tally=Counter(); retained=Counter(); prior_refs=set(); picks=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (dest/'pending_cases.jsonl').open('w') as out:
        for i,(cases,counts) in enumerate(pool.map(official_work if args.official_geometry_review else work,jobs(data),chunksize=3),1):
            tally.update(counts)
            for c in cases:
                key=(c['task_type'],c['scene'],tuple(sorted(r['official_instance'] for r in c['references'])))
                if key in prior_refs:
                    continue
                prior_refs.add(key); retained[c['task_type']]+=1; picks.append(c)
                out.write(json.dumps(c,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');out.flush()
            if i%40==0:
                print('CHECKED',i,'retained',dict(retained),'diagnostics',dict(tally),round(monotonic()-started,1),flush=True)
                if monotonic()-started>MAX_WALL or out.tell()>MAX_OUTPUT or shutil.disk_usage(ROOT).free<20*1024**3:
                    raise RuntimeError('budget exhausted, partial progress has been retained')
    summary=dict(checked_frames=i, pending_review={k:retained[k] for k in KINDS},
                 diagnostics=tally, rows=[{k:c[k] for k in ('task_id','task_type','scene','frame_idx','instruction','length_m','status','contains_reverse','goal_center_on_lane')} for c in picks],
                 runtime_s=monotonic()-started, repeated_cases_excluded=sum(v for k,v in tally.items() if k.endswith('pending_review'))-len(picks))
    dump(dest/'summary.json',summary); print('DONE',summary['pending_review'],len(picks),flush=True)


if __name__=='__main__':
    main()

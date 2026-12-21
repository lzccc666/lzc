"""固定Qwen2-VL原答，复算六项图示和67次接近任务。"""
import sys,json,gzip,hashlib,shutil,math,time
from pathlib import Path
from collections import Counter
from functools import lru_cache
from unittest.mock import patch
import numpy as np
from shapely.geometry import Point,shape,Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from conceptgraph.project_paths import PROJECT_ROOT as P,experiment_directory,resolve_project_path
from conceptgraph.navigation import navstage2_20261124 as approach
from conceptgraph.navigation.types import ParsedNavigationQuery
from conceptgraph.completion import selection_ablation as links
from conceptgraph.completion.reference_reachability_audit import audit_body_rows,audit_control_rows
from conceptgraph.nuscenes.benchmark_ground_truth import associate_nodes
from scripts import vehicle_center_navigation_20261208 as vc,lane_straight_natural_20261211 as straight,lane_smooth_batch_20261211 as turn,run_follow_graph_20261211 as follow,parking_candidate_batch_20261211 as park
from scripts.vehicle_center_geometry_20261208 import rows as compressed_rows
def rows(path):return compressed_rows(path) if path.suffix in (".xz",".gz") else map(json.loads,path.open())
N=P/'outputs/results/nuscenes/validation/iterations';Q=P/'outputs/results/qwen/validation/iterations';out=experiment_directory('nuscenes','validation',sys.argv[1],create=True);src=out/'source_snapshot';src.mkdir();hashes={};starttime=time.monotonic()
def use(p):
 p=Path(p);hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):return json.loads(use(p).read_text())
def save(k,v):(out/k).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
for p in [Path(__file__)]+[Path(m.__file__) for m in [vc,links,approach,straight,turn,follow,follow.current,follow.kinematic,park,park.planner]]:shutil.copy2(use(p),src/p.name)
inputs=read(Q/'thesis_route_intents_20261215_v1/replay.json')['items'];fig=read(P/'paper/修订稿_v49/sources/figures.json');answers={k:json.loads(v['response'])for k,v in inputs.items() if k.startswith(('reference:','4.'))};selections={};proof={};
@lru_cache(2)
def scene_frames(scene):return {r['frame_idx']:r for r in rows(use(N/'nuscenes_selected99_single8_local_v1'/scene/'frames.jsonl.xz'))}
def check(tag,old,new):
 same=old==new;print(tag,'identical',same,flush=True);proof[tag]=same
for tag,key,mod in [('4.4','navigation_keep_lane',straight),('4.5','navigation_turn_right',turn)]:
 a=answers[tag];intent={'action':{'直行':'keep_lane_forward','右转':'turn_right'}[a['动作']],'distance_m':None};prev=read(fig[key]['source'][0])['result_record'];task={k:prev[k]for k in ['task_id','task_type','scene','frame_idx','map_location','sample_token','issue_time_s','start']};task['instruction']=inputs[tag]['text'];assert intent['action']==task['task_type'];fr=scene_frames(task['scene'])[task['frame_idx']];assert fr['sample_token']==task['sample_token'];job=(task,fr['methods']['S2_6']['predictions'],intent,str(use(prev['ground_truth_reference'])));result=(straight.replay_frame if tag=='4.4'else turn.replay_task)(job);save(tag+'.json',result);check(tag,prev['states'],result.get('states'));assert result['passed']
prev=read(fig['navigation_follow_lead']['source'][0])['result_record'];task=next(r for r in rows(use(P/'dataset/processed/follow_qwen3_full_kinematic_20261211_v2/eligible_method_tasks.jsonl')) if r['task_id']==prev['task_id']);a=answers['4.6'];lang=dict(status='parsed',intent=dict(action={'本车道跟车':'follow_vehicle'}[a['动作']],target_category={'车辆':'vehicle'}[a['目标']],lane_relation='same_lane',direction={'前方':'ahead'}[a['方位']],rank=None));task['instruction']=inputs['4.6']['text'];r=follow.kinematic.finalize(follow.current.infer(next(follow.method_inputs([task])),lang));save('4.6.json',r);check('4.6',prev['final_states'],r['predicted_states']);assert r['selected_node_id']==prev['selected_node_id']
parklist=list(rows(use(N/'parking_candidate_review_20261211_release_v1/pending_cases.jsonl')))
for tag,key in [('4.7','navigation_park_gap'),('4.8','navigation_park_pedestrian')]:
 a=answers[tag];kind={('两车间泊车','两辆车','中间'):'between_vehicles',('靠边停车','行人','无'):'pedestrian_curb'}[a['动作'],a['参照'],a['方位']];old=next(x for x in parklist if x['task_id']==fig[key]['task_id']);fr=scene_frames(old['scene'])[old['frame_idx']];assert fr['sample_token']==old['sample_token'];start=park.VehicleState(**old['start']);model=park.map_model(old['map_location']);drive=park.planner.local_road(model,Point(start.x,start.y));forbidden=[model.forbidden[i]for i in model.forbidden_tree.query(drive,predicate='intersects')];pred,edges=park.graph_rows(fr);obs=[x['polygon']for x in pred if x['polygon'].intersects(drive)];n=0
 for cand in sorted(park.planner.target_candidates(kind,model,start,drive,pred),key=lambda v:v[0]):
  goal=park.goal_is_clear(cand,drive,STRtree(forbidden),STRtree(obs));refs=cand[3]
  if goal is None or (kind=='between_vehicles' and park.query_pair(edges,refs[0]['id'],refs[1]['id'])is None):continue
  n+=1;traj=park.planner.plan(start,goal,kind,drive,forbidden,obs)
  if traj or n>=5:break
 assert traj and [o['id']for o in refs]==[o['node_id'] for o in old['references']];save(tag+'.json',dict(query=inputs[tag],kind=kind,segments=traj,fact=cand[-1],goal=park.asdict(goal),nodes=[x['id'] for x in refs]));check(tag,old['segments'],traj)
# 入口只消费模型返回的字段。位置、方位和静止证据沿用原查询程序。
names={'小汽车':'car','行人':'pedestrian','卡车':'truck'};directions={'无':None,'左侧':'left_of','右侧':'right_of','前方':'in_front_of','后方':'behind'}
def decode(x,_):
 a=answers[x];target=a['目标'].removeprefix('静止');rel=directions[a['方位']];anchor=a['参照'] if rel else None
 return ParsedNavigationQuery(raw_text=a['动作']+a['目标'],target_text=target,anchor_text=anchor,relation=rel,target_categories=[names[target]],query_mode='class',requires_static='静止'in a['动作']+a['目标'],min_target_distance_m=0. if rel else 6.)
records=[];maps={};contexts={};captured=[];orig=approach.audit_executed_states
def capture(states,*args):
 captured.append([vars(x)for x in states]);return orig(states,*args)
manifest=read(vc.PLANNER/'manifest.json');lookup=lambda path,k:{r[k]:r for r in rows(use(path))};labels=lookup(vc.NAVBENCH/'evaluation_only/conditional_reference_labels.jsonl','task_id');certs=lookup(vc.NAVBENCH/'evaluation_only/certificates.jsonl','certificate_id');official={(r['scene'],r['frame_idx']):r['objects']for r in rows(use(next(resolve_project_path(p) for p in manifest['evaluation_only_sha256'] if p.endswith('evaluation_only_frames.jsonl'))))};oldrows={r['task_id']:r['arms']['baseline']for r in rows(use(N/'vehicle_center_planning_20261208_v1/planning_by_task.jsonl.gz'))}
for t in rows(use(vc.PLANNER/'method_inputs.jsonl')):
 k=t['task_id']
 if k not in answers:continue
 assert t['instruction']==inputs[k]['text'];fr=scene_frames(t['scene'])[t['issue_frame_idx']];task=next(vc.prepare_planning_tasks([t],[fr]));location=t['map_location'];captured.clear();
 if location not in maps:maps[location]=approach.MethodMap(location)
 with patch.object(links,'parse_navigation_query',decode),patch.object(approach,'audit_executed_states',capture):result=approach.run_task(dict(task,instruction=k),maps[location])
 label=labels[k];accepted=set(label['source_query']['accepted_instance_tokens']);matches=associate_nodes(task['prediction_frame']['objects'],official[t['scene'],t['issue_frame_idx']],maximum_distance_m=3.,ambiguity_margin_m=.5)['matches'];ident={m['node_id']:m['instance_token']for m in matches}.get(result['selected_node_id']);correct=ident in accepted;states=result['predicted_rows'];body=control=near=False
 if states:
  cp=resolve_project_path(certs[label['certificate_ids'][0]]['artifacts']['static_context']['path']);
  if cp not in contexts:
   context=read(cp);foot={o['instance_token']:shape(o['polygon_geojson'])for o in context['objects']};contexts[cp]=(shape(context['drivable_geojson']),shape(context['lane_union_geojson']),foot,unary_union(list(foot.values())))
  road,lanes,foot,obs=contexts[cp];body=not audit_body_rows(states,manifest['vehicle'],road,lanes,obs);control=not audit_control_rows(states,manifest['vehicle'],np.array(t['rear_axle_reference_world_pose']));near=any(all(2<=foot[x].distance(Point(i['state']['x'],i['state']['y']))<=8 for i in states[-21:])for x in accepted.intersection(foot))
 result.update(qwen_used=True,model_input=inputs[k],model_intent=answers[k],correct_target=correct,body_clear=body,control_valid=control,terminal_2_to_8_m=near,correct_clear_near_route=bool(correct and body and control and near),assigned_identity=ident);records.append(result)
 if k=='reference:scene-0386-main-06':
  assert inputs[k]==inputs['4.3'];check('4.3',oldrows[k]['predicted_rows'],states);save('4.3.json',dict(result=result,attempt_states=captured));print('approach',len(captured),flush=True)
with gzip.open(out/'approach.jsonl.gz','wt')as f:
 for r in records:print(json.dumps(r,ensure_ascii=False),file=f)
counts={k:sum(bool(r[k])for r in records)for k in ('predicted_rows','body_clear','control_valid','terminal_2_to_8_m','correct_clear_near_route')};print(len(records),counts);save('summary.json',dict(matched_original_trajectories=proof,counts=counts,num_tasks=len(records),seed=17,model='Qwen2-VL-2B-Instruct',wall_seconds=time.monotonic()-starttime,inputs=hashes))

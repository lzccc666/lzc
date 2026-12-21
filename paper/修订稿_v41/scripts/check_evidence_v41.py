"""复核第五章新增的三张表及逐场景、逐任务分析。只读既有回放数据。"""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,hashlib,math,statistics
from shapely.geometry import Point,shape
D=Path(__file__).resolve().parents[1];P=D.parents[1];S=D/'sources';N=P/'outputs/results/nuscenes/validation/iterations'
read=lambda p:json.loads(Path(p).read_text());tables=read(S/'tables.json');inputs=set();out={}
def src(path):
    path=Path(path);inputs.add(path);return path
def verify(name,rows):
    expected=[row[1:] for row in tables[name]['rows']]
    assert [[str(v) for v in row] for row in rows]==expected,(name,rows,expected)
    out[tables[name]['title']]=tables[name]['rows']
summary=read(src(N/'structure_subset_development_navigation_20261209_v1/summary.json'));excluded=set(summary['excluded_scene_ids'])
scenes=read(src(tables['identity_by_view']['source']));assert len(scenes)==69 and not set(scenes)&excluded
for radius in (20,50):
    changes=[]
    for name,scene in scenes.items():
        a,b=[scene['center'][m]['union6_ego'+str(radius)]['all'][u]['counts'] for m,u in [('complete','baseline'),('current','compensated')]]
        assert a['gt']==b['gt']; f=lambda v:200*v['tp']/(v['pred']+v['gt'])
        changes.append((f(b)-f(a),name,a['gt'],a['pred'],b['pred'],a['tp'],b['tp']))
    changes.sort();values=[row[0] for row in changes];delta=[min(values),statistics.median(values),max(values),max(values)-min(values)]
    assert [round(z,2)for z in delta]=={20:[6.34,15.01,28.43,22.09],50:[4.19,14.81,35.14,30.96]}[radius]
    if radius==20:
        assert changes[0][1:]==('scene-0916',747,1137,827,686,623) and changes[-1][1:]==('scene-0271',94,206,105,87,86)
        assert (sum(i[-1]<i[-2] for i in changes),sum(i[-1]==i[-2] for i in changes))==(64,5)
    out[f'{radius} m 场景F1变化（百分点）']={'最小值、中位数、最大值、极差':delta,'最小值和最大值场景（增幅、场景、标注数、两组预测数、两组配对数）':[changes[0],changes[-1]]}
rows=[];reg=[]
for key in ('S2_1','S2_3','S2_6'):
    counts=Counter()
    for scene in scenes.values():counts.update(next(r['counts'] for r in scene['full'] if r['method']==key and r['scope']=='union6'))
    c=counts;assert c['GT_instances']==3561 and c['official_return_opportunities']==2536
    a,b=c['adjacent_matched_transitions'],c['adjacent_identity_changes'];idf=200*c['IDTP']/(c['predictions']+c['truth'])
    rows.append([3561-c['never_matched_instances'],a,b,f'{100*b/a:.2f}',f'{idf:.2f}']);reg.append([c['official_return_'+k] for k in ('both_matched','same_id','changed_id','unknown_id')])
verify('identity_by_view',rows);assert [v[0]for v in reg]==[75,341,1136] and reg[-1]==[1136,727,409,1400];assert [c[k]for k in ['IDTP','predictions','truth']]==[24506,83920,45014]
out['重现记录（两端均配对、同号、换号、无法判定）']=reg
casepath=src(tables['search_termination']['source']);assert read(src(casepath.parent/'release.json'))['case_wall_budget_s']==3
cases=defaultdict(dict)
for r in map(json.loads,casepath.open()):
    if r['scene'] not in excluded:cases[r['condition']][(r['scene'],r['frame_idx'],r['query_index'])]=r
modes=['free_space','drivable_area','lane_area','lane_direction','lane_connection','lane_direction_connection'];rows=[]
for mode in modes:
    data=cases[mode];assert len(data)==143 and len({(v['scene'],v['frame_idx'],v['target_instance']) for v in data.values()})==118
    c=Counter(v['planner']['failure'] for v in data.values());rows.append([c[k] for k in ['COMMON_ENDPOINT_PROJECTION_FAILED','ENDPOINT_NOT_FREE_IN_CONDITION','PLANNING_WALL_BUDGET','EXHAUSTED_SEARCH_NOT_PROOF_OF_UNREACHABILITY',None]])
verify('search_termination',rows)
before,after=[cases[m] for m in modes[-2:]];status=lambda v:v['evaluation']['full_lane_legal'];cross=Counter((status(v),status(after[k])) for k,v in before.items());assert cross=={(True,True):51,(False,True):6,(False,False):3,(False,None):19,(None,None):64}
out['车道连接与增加方向条件的配对（空值为未生成）']=[[a,b,n] for (a,b),n in cross.items()]
routes=[v for v in after.values() if v['evaluation']['path_generated']];assert len(routes)==60;violations=Counter()
for v in routes:
    e=v['evaluation'];assert e['initial_body_pose_legal'] and not e['body_pose_legal'];bad=e['body_pose_violations'];last=len(v['planner']['path'])-1
    reasons={z for pose in bad for z in pose['reasons']};violations.update(reasons);violations.update(起点=int(bad[0]['index']==0),终点=int(bad[-1]['index']==last),三种均有=int(len(reasons)==3),点和车道均通过=int(e['full_lane_legal'] and e['continuous_point_drivable']))
    assert bad[0]['index']<last
assert violations==dict(起点=12,终点=58,三种均有=18,点和车道均通过=30,rectangle_outside_drivable=56,rectangle_outside_lane_union=39,rectangle_intersects_observed_obstacle=36);out['60条路线的重复计数']=violations
one,two=[after['scene-0016',28,i] for i in (0,2)];assert one['target_instance']==two['target_instance'] and one['planner']['path']==two['planner']['path'];path=one['planner']['path'];e=one['evaluation'];assert len(path)==54 and e['full_lane_legal'] and e['continuous_point_drivable'] and e['body_pose_violations'][0]==dict(index=41,reasons=['rectangle_intersects_observed_obstacle']);remain=sum(.5*math.dist(a,b)for a,b in zip(path[41:],path[42:]));assert round(remain,2)==7.04;out['scene-0016剩余路程（m）']=remain
with gzip.open(src(tables['approach_outcomes']['source']),'rt') as stream:tasks=[v['arms']['baseline'] for v in map(json.loads,stream) if v['scene'] not in excluded]
assert len(tasks)==67; reasons=Counter(v['status'] for v in tasks);selected=[v for v in tasks if v['predicted_rows']];assert len(selected)==15 and all(v['control_valid'] and v['body_clear'] for v in selected)
failed=[v for v in tasks if v['status']=='NO_VERIFIED_PREDICTED_ROUTE'];assert all(len(v['semantic_candidates'])==1 and len(v['planning_attempts'])==2 for v in failed);assert Counter(a['failure'] for v in failed for a in v['planning_attempts'])=={'MAP_GEOMETRY_UNCERTIFIABLE':5,'INVALID_INITIAL_BODY_OR_ENTRY_LANE':1}
unconfirmed=[v for v in selected if not v['correct_target']];assert all(v['scene']=='scene-0248' and v['assigned_identity']==None and v['terminal_2_to_8_m'] and v['selected']['category']=='pedestrian' for v in unconfirmed)
far=[v for v in selected if v['correct_target'] and not v['terminal_2_to_8_m']];values=[reasons[k] for k in ['EMPTY_PREDICTED_GRAPH','NO_SEMANTIC_CANDIDATES','NO_VERIFIED_PREDICTED_ROUTE']]+[len(unconfirmed),len(far),sum(v['correct_clear_near_route'] for v in selected)];assert sum(values)==67
verify('approach_outcomes',[[row[1],v,f'{100*v/67:.2f}']for row,v in zip(tables['approach_outcomes']['rows'],values)])
v=far[0];assert v['task_id']=='reference:scene-0252-main-16';target=v['selected'];end=v['predicted_rows'][-1]['state'];dist=math.hypot(*[max(abs(end[k]-target['center'][i])-target['extent'][i]/2,0) for i,k in enumerate('xy')]);case=read(src(P/'outputs/project_v2/thesis_completion_v1/annotation/reference_regions_reserved_full_003/contexts/scene-0252_0016.json'));poly=next(shape(o['polygon_geojson']) for o in case['objects'] if o['instance_token']==v['assigned_identity']);gt=poly.distance(Point(end['x'],end['y']));chosen=next(a['proposal']['distance_to_predicted_target_m'] for a in v['planning_attempts'] if a['independently_verified']);assert [round(d,2) for d in [chosen,dist,gt]]==[7.47,7.83,8.35];out['scene-0252候选、停车预测框、停车标注距离（m）']=[chosen,dist,gt]
follow=list(map(json.loads,src(N/'vehicle_center_follow_20261208_v1/baseline/evaluation.jsonl').open()));assert len(follow)==12 and {r['task_id'].split(':')[0]for r in follow}==set(summary['follow']['baseline']['retained']['scene_ids'])
assert Counter(r['method_status'] for r in follow)=={'NO_CURRENT_GRAPH':6,'NO_FORWARD_PREDICTED_VEHICLE':4,'PREDICTED_GEOMETRY_TIME_TRAJECTORY':2} and all((':f0:' in r['task_id'])==(r['method_status']=='NO_CURRENT_GRAPH') for r in follow)
a,b=sorted((r for r in follow if r['predicted_trajectory_emitted']),key=lambda r:r['task_id']);assert a['trajectory_geometry_time_passed'] and not a['selected_identity_correct'] and b['selected_identity_correct'] and b['failures']==['no_forward_progress'];assert [round(a['checks'][i]['gap_m'],2) for i in (0,-1)]==[25.24,28.81] and min(r['gap_m'] for r in b['checks'])>5
out['跟车案例']=[{k:v for k,v in r.items() if k!='checks'}for r in (a,b)]
for k in ['conceptgraph/completion/temporal_identity_evaluation.py','conceptgraph/completion/map_constraint_ablation.py','conceptgraph/completion/follow_rule_20261124_experiment.py','scripts/vehicle_center_navigation_20261208.py']:src(P/k)
out['来源SHA256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(inputs)};(S/'第五章补充依据.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('表5.12至表5.14及69个场景、143条地图搜索、67条接近任务、12条跟车任务核对通过。')

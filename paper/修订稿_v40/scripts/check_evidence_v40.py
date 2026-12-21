"""从冻结记录复算第三、四章新增表格及主要案例，不运行模型。"""
from pathlib import Path
import json, math, gzip, lzma, hashlib
from collections import Counter
D=Path(__file__).resolve().parents[1]; P=D.parents[1]; S=D/'sources'
N=P/'outputs/results/nuscenes/validation/iterations'; Q=P/'outputs/results/qwen/validation/iterations'
read=lambda p:json.loads(p.read_text()); tables=read(S/'tables.json'); figures=read(S/'figures.json'); files=set()
def use(path):
    p=Path(path);files.add(p);return p
def match(key,rows):
    expected=tables[key]['rows']; assert expected==rows,(key,expected,rows)
raw=read(use(N/'structure_subset_development_navigation_20261209_v1/summary.json'))
summary=next(v for v in raw['selected99_relations']['retained']['conditions'] if v['method']=='S2_6' and v['scope']=='union6' and v['kind']=='geometry')
c=summary['counts']; t=c['TP']; scores=[round(f*100,2) for f in [2*t/(c['all_pred']+c['all_truth']),2*t/(c['resolved_pred']+c['conditional_truth']),t/c['corresponding_endpoint_pairs']]]
assert scores==[20.73,80.12,83.83] and c['corresponding_endpoint_pairs']-t==5825 and c['conditional_truth']-c['corresponding_endpoint_pairs']==1249
trace=[]
with lzma.open(use(tables['motion_trace']['source']),'rt') as stream:
    for frame in map(json.loads,stream):
        i=frame['frame_idx']
        if i<8:continue
        g=frame['methods']['S2_6']; node=next(a for a in g['nodes'] if a['node_id']=='sparse-00000032'); m=node['measurement']
        trace.append([str(i),str(m['current_points']),f"{100*m['current_support_fraction']:.1f}",str(m['independent_groups']),f"{node['motion_time']['span_s']:.2f}",f"{m['measured_raw_speed_mps']:.3f}",{'static':'静止','unknown':'未知'}[node['motion_state']]])
        if i==14:break
match('motion_trace',trace)
assert (len(g['raw_observations']),len(g['nodes']),sum(n['motion_time']['current_update'] for n in g['nodes']),len(g['edges']))==(48,65,42,462)
terms=[]
for label,v in zip(['近簇','远簇'],g['raw_observations'][0]['depth_evidence']['cluster_scores']):
    parts=[.5*math.log1p(v['points']),v['core'],-.15*v['spread_m']/max(1,.03*v['median_m']),-.5*v['past_depth_cost']]
    assert math.isclose(sum(parts),v['score'])
    terms.append([label]+[f'{a:.3f}'.replace('-','−') for a in parts+[sum(parts)]])
match('depth_terms',terms)
queries={v['query']:json.loads(v['raw']) for v in map(json.loads,use(tables['qwen_examples']['source']).open())}
examples=[]
for row,rank in zip(tables['qwen_examples']['rows'],[1,2,2]):
    q=row[0];v=queries[q];name={'car':'小汽车','motorcycle':'摩托车'}[v['targets'][0]]
    assert v['anchor']==v['relation']==None and v['rank']==rank
    examples.append([q,name,str(v['rank']),'均正确' if name=='小汽车' else '类别错误'])
match('qwen_examples',examples)
variants=read(use(Q/'qwen_navigation_scope_20261209_v1/summary.json'))['three_task']['variants'];assert len(variants)==5
for item in variants.values():assert [sum(t[f] for t in item.values()) for f in ('original','kept')]==[603,500] and item['object_attributes']['kept']==140
counts=[[0,0,0] for _ in range(4)];status=Counter();protos=Counter();targets=0
with gzip.open(use(tables['selection_pairs']['source']),'rt') as stream:
    for item in map(json.loads,stream):
        if item['scene'] in raw['excluded_scene_ids']:continue
        a,b=[item['channels'][k]['baseline'] for k in ['retrieval','confirmation']];x,y=a['selected_node_id'],b['selected_node_id']
        assert x or not y
        j=0 if not x else 1 if not y else 2 if x==y else 3
        counts[j][0]+=1;counts[j][1]+=bool(a['correct']);counts[j][2]+=bool(b['correct']);targets+=a['correct'] is not None
        status[a['status']]+=1;protos[item['protocol']]+=1
        if item['task_id']=='unified1200:scene-0019:10:3':assert j==3 and b['correct'] and not a['correct']
assert targets==608 and status['NO_REFERENCE_CANDIDATE']==376 and status['NEED_REFERENCE_CLARIFICATION']==76 and protos=={'legacy1115':744,'unified1200':1200}
counts.append([sum(v) for v in zip(*counts)]);match('selection_pairs',[[line[0],*map(str,cnt)] for line,cnt in zip(tables['selection_pairs']['rows'],counts)])
choices=[]
for channel in ('retrieval','confirmation'):
    path=use(N/f'nu_task_selected99_20261126_{channel}_local_v1/scene-0019/method_predictions.jsonl')
    rec=next(r for r in map(json.loads,path.open()) if r['task_id']=='unified1200:scene-0019:10:3' and r['method']=='S2_6'); choices.append(rec['inference']['candidate_scores'])
assert [len(v) for v in choices]==[7,1] and [round(v[0]['distance_m'],2) for v in choices]==[23.03,38.67] and choices[0][3]['original_index']==choices[1][0]['original_index']
with gzip.open(use(tables['route_proposals']['source']),'rt') as stream:
    route=next(r for r in map(json.loads,stream) if r['task_id']=='reference:scene-0394-main-16')['arms']['baseline']
rows=[]
for label,r in zip(['第一处','第二处'],route['planning_attempts']):
    prop=r['proposal']; assert r['independently_verified'];rows.append([label,f"{prop['map_length_m']:.2f}",f"{prop['distance_to_predicted_target_m']:.2f}",str(r['expanded']),str(r['independent_sweep']['audited_intervals']),'通过'])
match('route_proposals',rows)
target=route['selected'];states=[x['state'] for x in route['predicted_rows']];end=states[-1];goal=route['planning_attempts'][0]['proposal']
length=sum(math.hypot(a['x']-b['x'],a['y']-b['y']) for a,b in zip(states,states[1:]));distance=math.hypot(*[max(abs(end[k]-target['center'][i])-target['extent'][i]/2,0) for i,k in enumerate('xy')]); error=math.dist([end['x'],end['y']],goal['goal_xy']);yaw=math.degrees(abs(end['yaw_rad']-goal['goal_yaw']))
assert [len(states),round(length,2),round(distance,3),round(error,2),round(yaw,3)]==[180,15.05,7.993,.37,.063]
def nav(key):
    r=read(use(figures['navigation_'+key]['source'][0]));return r.get('result_record',r)
straight=nav('keep_lane'); turn=nav('turn_right'); check=nav('follow_lead')['checks'];gaps=[x['gap_m'] for x in check];parking=nav('park_pedestrian')['audit']
assert [round(straight['goal'][k],2) for k in ['start_arc_m','goal_arc_m','terminal_inset_m']]==[18.51,46.78,4.2]
assert round(turn['goal']['connector_heading_change_deg'],2)==-88.72 and turn['final_audit']['audited_intervals']==632
assert [len(check),round(min(gaps),2),round(max(gaps),2)]==[31,16.21,22.2] and gaps==sorted(gaps)
assert nav('park_gap')['audit']['passed'] and parking['passed'] and round(parking['distance_body_to_nearest_road_boundary_m'],2)==.52
for name in ('navigation/vehicle_geometry.py','navigation/navstage2_20261124.py','navigation/lane_instruction_replay_20261211.py','navigation/parking_candidate_replay_20261211.py','completion/follow_independent_audit_20261211.py'):use(P/'conceptgraph'/name)
out={'新增表格':['表3.2','表3.3','表4.2','表4.3','表4.4'],'关系计数':c,'整图F1、条件F1、共有对象对方向正确率（%）':scores,'帧内关系':g['relation_statistics'],'任务分组':protos,'检索状态':status,'行人距离序列':choices,'轨迹长度与终点到框距离（m）':[length,distance],'直行':straight['final_audit'],'右转':turn['final_audit'],'跟车净距（m）':gaps,'行人附近停车':parking,'来源SHA256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}
(S/'第三四章补充依据.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('新增5张表、关系指标、查询案例及轨迹数据核对通过。')

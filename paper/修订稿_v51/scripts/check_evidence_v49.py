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
evidence=read(use(S/'第三章逐帧核验_v44.json'))
for path,expected in evidence['sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
trace=[[str(x['frame']),str(x['points']),f"{100*x['support']:.1f}",f"{x['speed']:.3f}",f"{x['ref']:.3f}",{'static':'静止','dynamic':'运动'}[x['state']]] for x in evidence['trace']]
match('motion_trace',trace)
assert round(evidence['mae'],3)==.035 and [r[-1] for r in trace]==['静止']*4+['运动']*4
assert [x['attribute'][0]for x in evidence['trace']]==['vehicle.stopped']*2+['vehicle.moving']*6
with lzma.open(use(tables['depth_terms']['source']),'rt') as stream:
    g=next(frame for frame in map(json.loads,stream) if frame['frame_idx']==14)['methods']['S2_6']
assert (len(g['raw_observations']),len(g['nodes']),sum(n['motion_time']['current_update'] for n in g['nodes']),len(g['edges']))==(48,65,42,462)
terms=[]
for label,v in zip(['近簇','远簇'],g['raw_observations'][0]['depth_evidence']['cluster_scores']):
    parts=[.5*math.log1p(v['points']),v['core'],-.15*v['spread_m']/max(1,.03*v['median_m']),-.5*v['past_depth_cost']]
    assert math.isclose(sum(parts),v['score'])
    terms.append([label]+[f'{a:.3f}'.replace('-','−') for a in parts+[sum(parts)]])
match('depth_terms',terms)
prior=read(D.parent/'修订稿_v48/sources/tables.json')
queries={v['query']:json.loads(v['raw']) for v in map(json.loads,use(prior['qwen_examples']['source']).open())}
qtab=prior['qwen_examples'];qdir=Path(qtab['source']).parent
inputs={x['sample_id']:x for x in map(json.loads,use(qtab['inputs']).open())}
pred={x['sample_id']:x for x in map(json.loads,use(qtab['predictions']).open()) if x['task']=='language_parse'}
assert set(inputs)==set(pred) and len(inputs)==16 and sum(x['exact_correct'] for x in pred.values())==8
assert 'Qwen2-VL-2B-Instruct' in use(qdir/'source_snapshot/qnext_20261124.py').read_text()
assert 'previous.load_model()' in use(qdir/'source_snapshot/qwen_intent_graph_20261208.py').read_text()
commands=[];results=[]
for ident in qtab['sample_ids']:
    v=inputs[ident];txt=v['query_text'];response=pred[ident]['normalized_output'];raw_intent=queries[txt];action=raw_intent['action']
    assert pred[ident]['exact_correct'] and response==v['response'] and action==response['action']
    conditions=[i['requested_value'] for i in response['target_conditions']];side=raw_intent['side'];assert side==response['requested_constraints'].get('side')
    c=['右侧'] if side=='right' else []
    if action=='follow_vehicle':
        assert conditions==['vehicle','same_lane_ahead'];a='跟车';obj='车辆';c+=['本车道前方']
    elif action=='park_nearest':
        assert conditions==['individual_parking_space','free'] and raw_intent['free'];a='泊车';obj='停车位';c+=['空闲','最近']
    else:
        assert action=='pull_over' and conditions==['stopping_region'];a='靠边停车';obj='路边停靠区域'
    commands.append([txt,a,obj,'、'.join(c) or '—']);results.append(dict(id=ident,query=txt,raw=raw_intent,normalized=response))
assert commands==prior['qwen_examples']['rows']
with lzma.open(use(tables['motion_trace']['source']),'rt') as stream:
    frame8=next(x for x in map(json.loads,stream) if x['frame_idx']==8)['methods']['S2_6']
node8=next(x for x in frame8['nodes'] if x['node_id']=='track-00000000');key8=node8['measurement']['observation_keys'][-1]
depth8=next(x['depth_evidence'] for x in frame8['raw_observations'] if x['key']==key8);num=depth8['retained_pixels'];den=depth8['valid_pixels']
assert (num,den)==(252,273) and math.isclose(depth8['support_fraction'],num/den) and [str(num),f'{100*num/den:.1f}']==trace[4][1:3]
replay=read(use(P/'outputs/reports/chapter4_navigation_figures_20261212/language_model_outputs.json'));assert replay['model_id']=='Qwen/Qwen3-1.7B'
parsed={i['instruction']:i['intent'] for i in replay['lane']+replay['follow_short_variants'] if i['intent']}; texts=['沿当前车道继续直行。','前面路口右转。','跟着本车道的前车。']
assert [parsed[t]['action'] for t in texts]==['keep_lane_forward','turn_right','follow_vehicle']
park=read(use(P/'outputs/reports/chapter4_parking_figures_20261212/figure_sources.json'));assert all(i['language_parse']=='fixed small intent vocabulary' for i in park.values())

variants=read(use(Q/'qwen_navigation_scope_20261209_v1/summary.json'))['three_task']['variants'];assert len(variants)==5
for item in variants.values():assert [sum(t[f] for t in item.values()) for f in ('original','kept')]==[603,500] and item['object_attributes']['kept']==140
counts=[[0,0,0] for _ in range(4)];status=Counter();protos=Counter();targets=0
with gzip.open(use(prior['selection_pairs']['source']),'rt') as stream:
    for item in map(json.loads,stream):
        if item['scene'] in raw['excluded_scene_ids']:continue
        a,b=[item['channels'][k]['baseline'] for k in ['retrieval','confirmation']];x,y=a['selected_node_id'],b['selected_node_id']
        assert x or not y
        j=0 if not x else 1 if not y else 2 if x==y else 3
        counts[j][0]+=1;counts[j][1]+=bool(a['correct']);counts[j][2]+=bool(b['correct']);targets+=a['correct'] is not None
        status[a['status']]+=1;protos[item['protocol']]+=1
        if item['task_id']=='unified1200:scene-0019:10:3':assert j==3 and b['correct'] and not a['correct']
assert targets==608 and status['NO_REFERENCE_CANDIDATE']==376 and status['NEED_REFERENCE_CLARIFICATION']==76 and protos=={'legacy1115':744,'unified1200':1200}
counts.append([sum(v) for v in zip(*counts)]);assert prior['selection_pairs']['rows']==[[line[0],*map(str,cnt)] for line,cnt in zip(prior['selection_pairs']['rows'],counts)]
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
assert rows==prior['route_proposals']['rows']
match('route_proposals',[[letter,*row[1:3],'通过','是' if letter=='A' else '否'] for letter,row in zip('AB',rows)])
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
(S/'第三四章补充依据.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('原有表格、关系指标、查询案例及轨迹数据核对通过。')
# 复核本版新增的连续帧、三条指令和两段轨迹。只读既有模型结果。
import sys
import numpy as np
sys.path.insert(0,str(P))
from conceptgraph.scenegraph.vehicle_center import world_points_xy
from conceptgraph.vlm.qwen_navigation_intent import read_ranking_intent,ground_ranking
for name in ('scenegraph/vehicle_center.py','vlm/qwen_navigation_intent.py'):use(P/'conceptgraph'/name)
assert not set(raw['excluded_scene_ids']).intersection({'scene-0075','scene-0916','scene-0012','scene-0095','scene-0394'})
report={'表3.3第8帧':dict(key=key8,points=num,total=den,support=num/den),'原16条车载文本示例':results,'图4.4至4.6':{t:parsed[t]for t in texts},'图4.7及4.8':{key:i['source_task_instruction']for key,i in park.items()}}
def samples(scene,node_id,indices):
    base=N/'nuscenes_selected99_single8_local_v1'
    with gzip.open(use(base/f'evaluation/{scene}.jsonl.gz'),'rt') as stream:
        ev={x['frame_idx']:x for x in map(json.loads,stream)}
    ids=set()
    with lzma.open(use(base/scene/'frames.jsonl.xz'),'rt') as stream:
        for row in map(json.loads,stream):
            i=row['frame_idx']
            if i not in indices:continue
            graph=row['methods']['S2_6'];node=next(x for x in graph['nodes'] if x['node_id']==node_id)
            match_data=ev[i]['result']['union6']['S2_6']
            pair=next(x for x in match_data['metrics']['matches'] if match_data['prediction_node_ids'][x['prediction_index']]==node_id)
            truth=ev[i]['evaluation_only_official'][pair['truth_index']];ids.add(truth['instance_token'])
            yield i,row,graph,node,truth
    assert len(ids)==1
    report[scene+'对应标注实例']=ids.pop()
f=figures['center_example']; track=f['node_id']; centers=[]
with gzip.open(use(f['source'][0]),'rt') as stream:
    offsets={r['frame']:np.array(r['offsets'][track]) for r in map(json.loads,stream) if r['scene']==f['scene'] and track in r['offsets']}
for i,row,graph,node,truth in samples(f['scene'],track,range(14,17)):
    o=next(x for x in graph['raw_observations'] if x['key']==node['measurement']['observation_keys'][-1]);assert o['source_key'][0]=='CAM_FRONT'
    pts=world_points_xy(o,row['views']['CAM_FRONT']);vals,axes=np.linalg.eigh(np.cov(pts.T));off=offsets[i];unit=off/np.linalg.norm(off)
    c=np.array(node['center_world_m'][:2]);bias=c-np.array(truth['center'][:2]);width,length_axis=[np.ptp(np.quantile(pts@axis,[.1,.9])) for axis in axes.T]
    projection=c@unit-np.median(pts@unit);amount=(1.2-width)/2-projection
    assert abs(axes[:,0]@unit)>.999999 and np.isclose(np.clip(amount,0,.6),np.linalg.norm(off))
    centers.append(dict(frame=i,points=len(pts),normal_span=width,tangent_span=length_axis,projection=projection,offset=np.linalg.norm(off),before=bias.tolist(),after=(bias+off).tolist(),errors=[np.linalg.norm(bias),np.linalg.norm(bias+off)]))
clusters=o['depth_evidence']['cluster_scores'];assert [r['points'] for r in clusters]==[1,1,18,4,5] and round(max(v['score'] for v in clusters),2)==2.12
means=np.mean([z['errors'] for z in centers],axis=0);assert np.round(means,3).tolist()==[.89,.411];assert [round(x['offset'],3)for x in centers]==[.34,.59,.6]
report['图3.2连续三帧']={'frames':centers,'averages_m':means.tolist(),'clusters':clusters}
views=[]
for i,row,g,n,truth in samples('scene-0916','track-00000317',range(19,41)):
    m=n['measurement'];key,=[k.split(':') for k in m['observation_keys'] if int(k.split(':')[1])==i]
    pose=np.asarray(row['views']['CAM_FRONT']['camera_pose']);xy=np.array(n['center_world_m'][:2])-pose[:2,3];front=pose[:2,2]/np.linalg.norm(pose[:2,2]);right=np.array([front[1],-front[0]])
    views.append(dict(frame=i,view=key[2],timestamp=float(key[3]),forward_m=xy@front,right_m=xy@right,distance_m=np.linalg.norm(xy),points=m['current_points'],groups=m['independent_groups']))
assert [z['view'][4:]for z in views]==['FRONT']*5+['FRONT_RIGHT']*4+['BACK_RIGHT']*3+['BACK']*10
assert [z['points']for z in views if z['frame'] in [19,23,24,27,28,31,40]]==[12,75,111,529,545,220,14]
switches=[b['timestamp']-a['timestamp'] for a,b in zip(views,views[1:])if a['view']!=b['view']];assert np.round(switches,3).tolist()==[.508,.508,.51]
report['跨相机编号延续']={'frames':views,'intervals_s':switches}
qroot=Path(prior['qwen_examples']['source']).parent
validation=use(P/'dataset/qwen/qnext_20261124_v1/validation_full.jsonl'); outs=use(qroot/'qwen_intent_graph_predictions.jsonl')
def qrecords(file):return {x['sample_id']:x for x in map(json.loads,file.open()) if 'scene-0095_006' in x['sample_id']}
inputs=qrecords(validation);preds=qrecords(outs);examples=[];cases=[]
for name in ['similar_instances','multiple_targets','complex_relation']:
    k='real_graph_validation_scene-0095_006_'+name;rec=inputs[k];prediction=preds[k];text=rec['query_text'];intent=read_ranking_intent(json.dumps(queries[text]));nodes=rec['candidate_nodes'];edges=rec['relation_metadata'];selected=json.loads(ground_ranking(intent,nodes,edges))['selected_node_id']
    assert prediction['target_correct'] and selected==prediction['normalized_output']['selected_node_id'] and selected in rec['acceptable_node_ids']
    assert rec['candidate_ids']==[333,191,301,504,759,961,350,497]
    names={'pedestrian':'行人','car':'小汽车'};examples.append([text,'、'.join(names[t] for t in intent['targets']),str(intent['rank']),str(selected)])
    cases.append(dict(sample=k,query=text,intent=intent,selected=selected))
cars={x['node_id']for x in nodes if x['category']=='car'};right_ids={x['source'] for x in edges if x['target'] in cars and x['relation']=='right_of'}&cars
ordered=sorted(nodes,key=lambda x:x['distance_m']);assert [x['node_id']for x in ordered if x['node_id'] in right_ids]==[350,961,504,333,759]
report['scene-0095候选排序']={'examples':cases,'distances_m':[(x['node_id'],x['distance_m']) for x in ordered],'relations':edges}
base=N/'nu_task_selected99_20261126_retrieval_local_v1/scene-0012';answers=[]
for file in ('evaluation','method_predictions'):
    pairs={item['task_id']:item for item in map(json.loads,use(base/(file+'.jsonl')).open()) if item['method']=='S2_6'}
    for suffix,expected in [('3',[0,2,3]),('4',[2,3,4])]:
        record=pairs['legacy1115:scene-0012:12:'+suffix]
        if file=='evaluation':assert record['selected_correct'];continue
        inf=record['inference'];assert inf['selected_original_index']==expected[0] and not inf['motion_filter_applied']
        assert [x['original_index'] for x in inf['candidate_scores']]==expected
        answers.append({'task':record['task_id'],'query':record['query_text'],'candidates':inf['candidate_scores']})
report['八方向目标检索']=answers
def gap(s):return math.hypot(*[max(abs(s[k]-target['center'][i])-target['extent'][i]/2,0)for i,k in enumerate('xy')])
steps=[(a['speed_mps']+b['speed_mps'])*(b['time_s']-a['time_s'])/2 for a,b in zip(states,states[1:])];stages=[sum(steps[a:b])for a,b in [(0,10),(10,153),(153,158),(158,179)]]
assert np.allclose(stages,[.5,14.3,.25,0]) and np.allclose(steps[153:158],[.09,.07,.05,.03,.01]);distances=[gap(x)for x in states];assert next(i for i,d in enumerate(distances) if 2<=d<=8)==157
report['图4.3制动与停车']={'lengths_m':stages,'braking_distances_m':distances[153:159],'speeds_mps':[v['speed_mps']for v in states[153:159]],'relative_centers':[[states[i][k]-target['center'][j] for j,k in enumerate('xy')]for i in (153,158)]}
assert straight['states'][-1]['speed_mps']==1
curve=turn['states'];peak=max(curve,key=lambda x:abs(x['steering_rad']));rho=2.7/math.tan(abs(peak['steering_rad']));outer=math.hypot(rho+.925,3.7);angles=[math.degrees(curve[i]['yaw_rad'])for i in [240,360,480,600,632]]
assert np.round([peak['time_s'],rho,outer,angles[0]-angles[1],angles[1]-angles[2]],2).tolist()==[23.5,8.15,9.8,15.17,37.2]
assert all(abs(s['speed_mps']-1)<1e-6 for s in curve[240:481]);report['图4.5右转']={'peak':peak,'radii_m':[rho,outer],'angles_deg':angles,'audit':turn['final_audit']}
case_inputs=read(use(tables['qwen_examples']['source']))['items']; examples=tables['qwen_examples'];replayed={j:json.loads(v['response'])for j,v in case_inputs.items() if ':' not in j}
assert [replayed[f'4.{n}']['动作'] for n in range(3,9)]==['接近','直行','右转','本车道跟车','两车间泊车','靠边停车']
assert replayed['4.3']['目标']=='静止小汽车' and replayed['4.7']['参照']=='两辆车' and replayed['illustration1']==replayed['4.8'] and replayed['4.8']['参照']=='行人'
assert [case_inputs[k]['text']for k in examples['sample_ids']]==[v[0]for v in examples['rows']]
report['表4.2及图4.3至图4.8']=replayed
cases=list(map(json.loads,use(tables['selection_pairs']['source']).open()));assert len(cases)==1944 and len(set(r['query']for r in cases))==69 and sum(r['matched']for r in cases)==1467 and len(set(r['query']for r in cases if r['matched']))==29
assert set(x['task']for x in cases)=={k for k in case_inputs if ':' in k}
for row,k in zip(tables['navigation_v5']['rows'],['model_retrieval','model_confirmation','rule_retrieval','rule_confirmation']):
 positive,negative,pending=[[r[k] for r in cases if r['label']==label]for label in ['positive','negative','pending']];assert list(map(len,[positive,negative,pending]))==[608,1276,60]
 correct=sum(r['correct']for r in positive);false=sum(r['node'] is not None for r in negative);unknown=sum(r['node'] is not None for r in pending)
 assert row[2:]==[f'{correct}/608（{correct/608:.2%}）',f'{false}/1276（{false/1276:.2%}）',f'{unknown}/60']
 if k.startswith('model'):
  chose=sum(r['node']is not None for r in positive);assert tables['selection_pairs']['rows'][int(k.endswith('confirmation'))][1:]==[correct,chose-correct,608-chose,608]
changed=[(a,b)for r in cases if r['label']=='positive' for a,b in [(r['model_retrieval'],r['model_confirmation'])] if b['node'] and a['node']!=b['node']];assert [len(changed),sum(b['correct']for a,b in changed),sum(b['correct']and not a['correct']for a,b in changed)]==[45,10,8]
report['表4.3与表5.4']=read(use(tables['navigation_v5']['source']))
for file,h in read(S/'图4.3原始证据_v49.json')['file_sha256'].items():assert hashlib.sha256(use(file).read_bytes()).hexdigest()==h
parking_example=next(r for r in map(json.loads,use(N/'parking_candidate_review_20261211_release_v1/pending_cases.jsonl').open()) if r['task_id']=='scene-0128:f10:between_vehicles');assert round(parking_example['semantic_fact']['gap_width_m'],2)==6.23
report['图4.7估计间距']=parking_example['semantic_fact']
corpus=P/'dataset/qwen/structured_supervision_history/structured_supervision_002'
for j,split in enumerate(['train','validation'],1):
 samples=list(map(json.loads,use(corpus/(split+'.jsonl')).open()));items=[r for r in samples if r['task']=='query_parse'];assert len({r['query_text']for r in items})==[1400,180][j-1] and len({r['expression_family'] for r in items})==[6,5][j-1]
 assert [sum(r['task']==task for r in samples)for task in ['query_parse','object_attributes','candidate_rerank']]+[len(samples)]==[row[j]for row in tables['qwen_data']['rows']]
assert [row[-1]for row in tables['qwen_data']['rows']]==[180,140,180,500]
report['来源SHA256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(S/'方法案例复核_v49.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('v49 车载指令、支持率、连续帧、Qwen选车、八方向查询、停车和右转数据全部核对通过。')

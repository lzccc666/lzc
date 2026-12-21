"""对同一帧、同一批节点分别输入固定解析和独立模型解析的条件。"""
import json,sys,gzip,lzma,hashlib,shutil,types
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from conceptgraph.project_paths import PROJECT_ROOT as P,experiment_directory
from conceptgraph.navigation import single8_task_20261125 as rule
from conceptgraph.completion import nu_task_replay_20261125 as rp
from conceptgraph.completion.quality import object_frame_metrics
N=P/'outputs/results/nuscenes/validation/iterations';T=P/'dataset/processed/nu_task_single8_20261125_v1';Q=P/'outputs/results/qwen/validation/iterations/thesis_intent_20261215_v5';out=experiment_directory('qwen','validation',sys.argv[1],create=True);hashes={}
def use(p):hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def save(k,v):(out/k).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
source=out/'source_snapshot';source.mkdir()
for p in [Path(__file__),Path(rule.__file__),Path(rp.__file__),P/'conceptgraph/completion/relation_nav_runtime_20261125.py']:shutil.copy2(use(p),source/p.name)
items=json.load(use(Q/'replay.json').open())['items'];phrases={v['text']:json.loads(v['response'])for k,v in items.items() if ':' in k};nav=json.load(use(N/'structure_subset_development_navigation_20261209_v1/summary.json').open());scenes=nav['retrieval']['retained']['scene_ids'];keys='target_categories anchor_categories relation requires_static'.split();names=dict(小汽车='car',卡车='truck',行人='pedestrian',摩托车='motorcycle',公交车='bus',自行车='bicycle');directions={'无':None,'左侧':'left','右侧':'right','前方':'front','后方':'back'}
def parse(text):
 v=phrases[text];r=directions[v['方位']];anchor=v['参照'];ok=(r is None)==(anchor=='无');return dict(supported=ok,target_categories=[names[v['目标']]],anchor_categories=[] if anchor=='无' else [names[anchor]],relation=r,requires_static=v['动作']=='接近静止目标',near_m=6.,reason='incomplete_reference')
# 在独立的函数命名空间内仅替换文本入口，复用完全相同的图检索和运动筛选程序。
select=types.FunctionType(rule.select.__code__,dict(rule.select.__globals__,parse_query=parse));select.__kwdefaults__=rule.select.__kwdefaults__
reference={r['task_id']:r for r in map(json.loads,gzip.open(use(N/'vehicle_center_selection_20261208_v1/selection_by_task.jsonl.gz'),'rt'))};tasks=defaultdict(list)
for t in map(json.loads,use(T/'method_tasks.jsonl').open()):
 if t['task_id'] in items:tasks[t['scene'],t['sample_token']].append(t)
answers={t['task_id']:t for t in map(json.loads,use(T/'evaluation_only/task_labels.jsonl').open())};truth={(t['protocol'],t['scene'],t['original_frame_idx']):t['objects']for t in map(json.loads,use(T/'evaluation_only/frame_truth.jsonl').open())};allrows=[]
for scene in scenes:
 fpath=use(N/'nuscenes_selected99_single8_local_v1'/scene/'frames.jsonl.xz');
 for f in map(json.loads,lzma.open(fpath,'rt')):
  key=(scene,f['sample_token']);payload=f['methods']['S2_6'];pose=np.array(f['views']['CAM_FRONT']['camera_pose']);
  for t in tasks.get(key,[]):
   k=t['task_id'];protocol=t['protocol'];q=t['query_text'];assert q==items[k]['text'];records=[n for n in payload['nodes'] if any(rp.visible(n['center_world_m'],f['views'][cam])for cam in rp.POLICY['scopes'][protocol])];objects=truth[protocol,scene,t['original_frame_idx']];matches=object_frame_metrics([dict(category=n['category'],center=n['center_world_m'])for n in records],objects,threshold_m=3.)['matches'];ids={records[m['prediction_index']]['original_index']:objects[m['truth_index']]['instance_token']for m in matches};a=answers[k];label='pending' if a['label_status']!='scorable' else 'positive' if a['positive'] else 'negative';row=dict(scene=scene,task=k,protocol=protocol,query=q,label=label,matched=all(parse(q)[z]==rule.parse_query(q)[z]for z in keys))
   for method,func in [('rule',rule.select),('model',select)]:
    for check,channel in [(False,'retrieval'),(True,'confirmation')]:
     b=func(protocol,q,records,payload['predictions'],pose,f['frame_idx'],f['render_timestamp_s'],confirmed=check);idx=b['selected_original_index'];ok=ids.get(idx) in a['acceptable_instances'] if label=='positive' else None;node=b['selected_source_node_id'];row[method+'_'+channel]=dict(node=node,correct=ok,status=b['status']);
     if method=='rule':
      old=reference[k]['channels'][channel]['baseline'];assert (node,ok)==(old['selected_node_id'],old['correct']),k
   allrows.append(row)
 print(scene,len(allrows),flush=True)
assert len(set(r['task']for r in allrows))==len(allrows)==1944
with (out/'results.jsonl').open('x') as stream:
 for r in allrows:print(json.dumps(r,ensure_ascii=False),file=stream)
summary={};
for k in ['rule_retrieval','rule_confirmation','model_retrieval','model_confirmation']:
 summary[k]={}
 for proto in ['legacy1115','unified1200','all']:
  sub=[r for r in allrows if proto=='all'or r['protocol']==proto];s=Counter()
  for r in sub:
   label=r['label'];b=r[k];s[label]+=1;s[label+'_selected']+=b['node'] is not None;s['correct']+=bool(b['correct']);s['agreement']+=r['matched']
  summary[k][proto]=dict(s)
summary['texts']=len(phrases);summary['agreed_texts']=len({r['query']for r in allrows if r['matched']});print(summary);save('summary.json',summary);save('inputs.json',dict(hashes=hashes,seed=17,protocol='same visible nodes; with and without static gate independently; incomplete anchor-relation pairs rejected; development replay'))

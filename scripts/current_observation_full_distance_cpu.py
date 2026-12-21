import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,gzip,lzma,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.slam.multiview_20261123_fusion import in_view
B=Path('/home/lzc/lzc');R=B/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1';N=R.parent/'nuscenes_selected99_near20_cpu_20261127_v1';O=B/'outputs/reports/thesis_v7_metrics_20261127/current_observation_full_distance_fixed_rule';O.mkdir(exist_ok=False);start=time.monotonic();tot=defaultdict(Counter);audit=Counter();sources=defaultdict(Counter)
def rows(p):
 if p.with_suffix('.xz').exists():p=p.with_suffix('.xz')
 with (lzma.open if p.suffix=='.xz' else gzip.open)(p,'rt') as f:yield from map(json.loads,f)
def decomposition(pred,gt,m):
 used={x['prediction_index'] for x in m['matches']};c=Counter()
 for j,p in enumerate(pred):
  if j in used:continue
  ds=[np.linalg.norm(np.array(p['center'])[:2]-np.array(g['center'])[:2]) for g in gt]
  same=any(d<=3 and p['category']==g['category'] for d,g in zip(ds,gt));other=any(d<=3 for d in ds);c['duplicate' if same else 'different_class_only' if other else 'no_GT_3m']+=1
 assert c['duplicate']==m['duplicate_nodes'];assert sum(c.values())==m['unmatched_predictions']
 for k in ['predictions','truth','true_positive','unmatched_predictions','false_negative']:c[k]=m[k]
 return c
with gzip.open(O/'per_frame.jsonl.gz','xt') as f:
 for scene in json.loads((B/'dataset/processed/nuscenes_selected99_single8_local_v1/manifest.json').read_text())['scenes']:
  name=scene['scene'];truth={x['frame_idx']:x for x in rows(R/'evaluation'/f'{name}.jsonl.gz')};old={x['frame_idx']:x for x in rows(R/'evaluation'/f'{name}.jsonl.gz')}
  for frame in rows(R/name/'frames.jsonl.gz'):
   i=frame['frame_idx'];origin=np.array(frame['views']['CAM_FRONT']['camera_pose'])[:2,3];near=lambda x:True;payload=frame['methods']['S2_6'];nodes={x['node_id']:x for x in payload['nodes']};gt=[x for x in truth[i]['evaluation_only_official'] if near(x)];pred=[x for x in payload['predictions'] if near(x) and any(in_view(x['center'],v) for v in frame['views'].values())];current=[];history=[]
   for p in pred:
    flag=nodes[p['node_id']]['motion_time']['current_update'];assert isinstance(flag,bool);src=p.get('position_source','missing');sources[src]['current' if flag else 'history']+=1
    if 'last_seen_frame' not in p:audit['last_seen_missing']+=1
    else:audit['last_seen_disagree']+=int((p['last_seen_frame']==i)!=flag);audit['last_seen_present']+=1
    (current if flag else history).append(p)
   baseline=old[i]['result']['union6']['S2_6']['metrics'];assert len(pred)==baseline['predictions'];record=dict(scene=name,log=scene['log_token'],frame_idx=i)
   for label,ps in [('original',pred),('current_only',current),('history_only',history)]:
    m=object_frame_metrics(ps,gt,threshold_m=3.);c=decomposition(ps,gt,m);tot[label].update(c);record[label]=dict(c)
    if label=='original':assert m==baseline
   used={x['prediction_index'] for x in baseline['matches']}
   for j,p in enumerate(pred):audit[('current' if nodes[p['node_id']]['motion_time']['current_update'] else 'history')+('_original_TP' if j in used else '_original_FP')]+=1
   audit['frames']+=1;f.write(json.dumps(record)+'\n')
result={}
for k,c in tot.items():
 tp,pr,gt=c['true_positive'],c['predictions'],c['truth'];result[k]=dict(counts=dict(c),precision=tp/pr if pr else None,recall=tp/gt,F1=2*tp/(pr+gt))
assert audit['frames']==3943
frozen=next(x for x in json.loads((R/'evaluation/summary.json').read_text())['node'] if x['method']=='S2_6' and x['scope']=='union6')
assert tot['original']['true_positive']==39409 and tot['original']['truth']==61640
for k in ['predictions','truth','true_positive','unmatched_predictions','false_negative']:assert tot['original'][k]==frozen['counts'][k],k
out=dict(rule='Keep sealed node motion_time.current_update==True; raw current-render observation trace; no tuning',range='S2_6 union6 full distance; original visibility unchanged',results=result,field_audit=dict(audit),position_source={k:dict(v) for k,v in sources.items()},wall_s=time.monotonic()-start,gpu_calls=0,regression=True,limits=['motion_time.current_update denotes raw trace update at render, not necessarily dense position update','history_only is separately rematched, not additive TP with current_only','No physical safety or calibrated confidence claim'])
(O/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

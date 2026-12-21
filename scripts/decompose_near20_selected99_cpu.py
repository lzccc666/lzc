import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,gzip,lzma,csv,time,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from conceptgraph.slam.multiview_20261123_fusion import in_view
ROOT=Path('/home/lzc/lzc');BASE=ROOT/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1';NEAR=BASE.parent/'nuscenes_selected99_near20_cpu_20261127_v1';OUT=ROOT/'outputs/reports/thesis_v7_metrics_20261127';OUT.mkdir(exist_ok=True);start=time.monotonic()
def rows(p):
 if p.with_suffix('.xz').exists():p=p.with_suffix('.xz')
 with (lzma.open if p.suffix=='.xz' else gzip.open)(p,'rt') as f:yield from map(json.loads,f)
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
manifest=json.loads((ROOT/'dataset/processed/nuscenes_selected99_single8_local_v1/manifest.json').read_text());tot=Counter();logs=defaultdict(Counter);errors=defaultdict(list);frames=0
with gzip.open(OUT/'unmatched_prediction_evidence.jsonl.gz','xt') as evidence:
 for scene in manifest['scenes']:
  name=scene['scene'];truthrows={x['frame_idx']:x for x in rows(BASE/'evaluation'/f'{name}.jsonl.gz')};nr={x['frame_idx']:x for x in rows(NEAR/f'{name}.jsonl.gz')}
  for frame in rows(BASE/name/'frames.jsonl.gz'):
   i=frame['frame_idx'];origin=np.array(frame['views']['CAM_FRONT']['camera_pose'])[:2,3];near=lambda x:np.linalg.norm(np.array(x['center'])[:2]-origin)<=20
   gt=[x for x in truthrows[i]['evaluation_only_official'] if near(x)];pred=[x for x in frame['methods']['S2_6']['predictions'] if near(x) and any(in_view(x['center'],v) for v in frame['views'].values())];metric=nr[i]['result']['union6']['S2_6']['metrics'];assert len(pred)==metric['predictions'] and len(gt)==metric['truth'];used={x['prediction_index'] for x in metric['matches']};occupied={x['truth_index'] for x in metric['matches']};c=Counter();
   for j,p in enumerate(pred):
    if j in used:continue
    ds=np.array([np.linalg.norm(np.array(p['center'])[:2]-np.array(t['center'])[:2]) for t in gt]);same=[k for k,t in enumerate(gt) if t['category']==p['category'] and ds[k]<=3];other=[k for k,t in enumerate(gt) if t['category']!=p['category'] and ds[k]<=3]
    if same:
     assert all(k in occupied for k in same);label='same_class_3m_GT_occupied'
    elif other:label='different_class_only_within_3m'
    else:label='no_GT_within_3m'
    c[label]+=1;samed=[float(ds[k]) for k,t in enumerate(gt) if t['category']==p['category']]
    evidence.write(json.dumps(dict(scene=name,log=scene['log_token'],frame_idx=i,prediction_index=j,node_id=p['node_id'],category=p['category'],center=p['center'],classification=label,same_class_neighbors=same,different_class_neighbors=other,nearest_same_class_m=min(samed) if samed else None),separators=(',',':'))+'\n')
   assert c['same_class_3m_GT_occupied']==metric['duplicate_nodes'];assert sum(c.values())==metric['unmatched_predictions']
   for key in ['predictions','truth','true_positive','unmatched_predictions','false_negative','duplicate_nodes']:c[key]=metric[key]
   c['frames']=1;tot.update(c);logs[scene['log_token']].update(c);frames+=1
   for scope,methods in nr[i]['result'].items():
    for m,v in methods.items():errors[m,scope].extend(x['distance_m'] for x in v['metrics']['matches'])
assert frames==3943
summary=dict(scope='S2_6 union6 <=20m XY to current CAM_FRONT, matching-before-filter prohibited',counts=dict(tot),logs=len(logs),wall_s=time.monotonic()-start,limits=['Categories are mutually exclusive geometric diagnostics, not verified detection error causes','Repeated observations are not unique physical objects','Same-class occupied count equals original duplicate_nodes in every frame'])
dump(OUT/'precision_decomposition.json',summary);dump(OUT/'precision_decomposition_by_log.json',{k:dict(v) for k,v in logs.items()})
table=json.loads((NEAR/'summary.json').read_text())['table']
for x in table:
 e=errors[x['method'],x['scope']];assert len(e)==x['TP'];x['matched_error_mean_m']=float(np.mean(e)) if e else None;x['matched_error_median_m']=float(np.median(e)) if e else None
with (OUT/'near20_all_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
dump(OUT/'near20_all_metrics.json',table)
print(summary)

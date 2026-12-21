"""Post-hoc 20m XY evaluation of sealed predictions; no model inference."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
import argparse,csv,gzip,json,lzma,math,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.completion.temporal_identity_evaluation import prepare_sequence,identity_counts
SCOPES={'front':['CAM_FRONT'],'front3':['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'],'union6':['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']}
from conceptgraph.slam.multiview_20261123_fusion import in_view
from conceptgraph.project_paths import PROJECT_ROOT,experiment_directory
p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
start=time.monotonic();base=PROJECT_ROOT/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1';data=PROJECT_ROOT/'dataset/processed/nuscenes_selected99_single8_local_v1';out=experiment_directory('nuscenes','validation',a.run_id,create=True)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def actual(p):return p.with_suffix('.xz') if p.with_suffix('.xz').exists() else p
def rows(p):
 p=actual(p)
 with (lzma.open if p.suffix=='.xz' else gzip.open)(p,'rt') as f:
  yield from map(json.loads,f)
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
manifest=read(data/'manifest.json');complete=read(base/'comparison_complete.json')
for rel,h in complete['receipts'].items():assert sha(base/rel)==h
methods=['single_frame','original_fusion','R1','S2_1','S2_3','S2_6','S2_6_sharedscan'];total=defaultdict(Counter);bylog=defaultdict(Counter);scene_rows=[];sources={};nframes=0
protocol=dict(distance='finite 3D center XY Euclidean distance to current CAM_FRONT camera_pose[:2,3] <=20m; both prediction and GT before matching',visibility='original front/front3/union6 scopes retained',matching='same category 3m one-to-one, original object_frame_metrics',scope=dict(scenes=99,frames=3943),posthoc=True,seed=17,GT_only_evaluation=True,gpu_calls=0,script_sha256=sha(Path(__file__)),comparison_sha256=sha(base/'comparison_complete.json'),manifest_sha256=sha(data/'manifest.json'),no_new_navigation_labels=True)
dump(out/'protocol.json',protocol)
for scene in manifest['scenes']:
 name=scene['scene'];root=base/name;paths=[actual(root/'frames.jsonl.gz'),actual(root/'sharedscan_frames.jsonl.gz'),base/'evaluation'/f'{name}.jsonl.gz'];sources[name]={str(x):sha(x) for x in paths}
 assert sources[name][str(paths[0])]==read(root/'complete.json')['frames_sha256'];assert sources[name][str(paths[1])]==read(root/'sharedscan_complete.json')['frames_sha256']
 controls={x['frame_idx']:x for x in rows(paths[1])};truths={x['frame_idx']:x for x in rows(paths[2])};cc=defaultdict(Counter);sequences=defaultdict(list);count=0
 with gzip.open(out/f'{name}.jsonl.gz','xt') as f:
  for frame in rows(paths[0]):
   idx=frame['frame_idx'];truthrow=truths[idx];control=controls[idx];assert frame['sample_token']==truthrow['sample_token']==control['sample_token'];assert frame['render_timestamp_s']==control['render_timestamp_s']
   origin=np.asarray(frame['views']['CAM_FRONT']['camera_pose'])[:2,3]
   def near(obj):
    v=np.asarray(obj['center'],dtype=float);assert v.shape==(3,) and np.isfinite(v).all();return float(np.linalg.norm(v[:2]-origin))<=20.
   truth=[x for x in truthrow['evaluation_only_official'] if near(x)];record=dict(scene=name,log=scene['log_token'],frame_idx=idx,sample_token=frame['sample_token'],CAM_FRONT_xy=origin.tolist(),result={})
   for scope,cameras in SCOPES.items():
    gt=[x for x in truth if set(x['visible_cameras'])&set(cameras)];record['result'][scope]={}
    for m in methods:
     pred=control['payload']['predictions'] if m=='S2_6_sharedscan' else frame['methods'][m]['predictions'];pred=[x for x in pred if near(x) and any(in_view(x['center'],frame['views'][c]) for c in cameras)];metric=object_frame_metrics(pred,gt,threshold_m=3.);key=m,scope;c=cc[key]
     for k in ['predictions','truth','true_positive','unmatched_predictions','false_negative','duplicate_nodes']:c[k]+=metric[k]
     c['frames']+=1;c['error_sum_m']+=sum(x['distance_m'] for x in metric['matches'])
     sequences[key].append(dict(frame_idx=idx,camera_timestamp_s=frame['render_timestamp_s'],predictions={m:pred},evaluation_only_official=gt,metrics={m:metric}))
     record['result'][scope][m]=dict(metrics=metric,prediction_node_ids=[x['node_id'] for x in pred],GT_instance_tokens=[x['instance_token'] for x in gt])
   f.write(json.dumps(record,separators=(',',':'))+'\n');count+=1
 assert count==scene['frames'];nframes+=count
 for (m,s),seq in sequences.items():
  cc[m,s].update(identity_counts(prepare_sequence(seq,m),'all_gated')['counts']);total[m,s].update(cc[m,s]);bylog[scene['log_token'],m,s].update(cc[m,s]);scene_rows.append(dict(scene=name,log=scene['log_token'],method=m,scope=s,counts=dict(cc[m,s])))
 print(json.dumps(dict(scene=name,frames=nframes,elapsed_s=time.monotonic()-start)),flush=True)
assert nframes==3943 and len(manifest['scenes'])==99
for s in SCOPES:assert len({total[m,s]['truth'] for m in methods})==1
full={ (x['method'],x['scope']):x for x in read(base/'evaluation/summary.json')['node']}
full.update({('S2_6_sharedscan',x['scope']):x for x in read(base/'sharedscan_evaluation/summary.json')['node']})
table=[]
for (m,s),c in total.items():
 tp,gt,pred=c['true_positive'],c['truth'],c['predictions'];v=dict(method=m,scope=s,frames=c['frames'],TP=tp,GT=gt,predictions=pred,FP=c['unmatched_predictions'],FN=c['false_negative'],precision=tp/pred if pred else None,recall=tp/gt if gt else None,F1=2*tp/(gt+pred) if gt+pred else None,IDF1=2*c['IDTP']/(c['GT_observations']+c['prediction_observations']) if c['GT_observations']+c['prediction_observations'] else None,IDTP=c['IDTP'],IDFN=c['IDFN'],IDFP=c['IDFP'],center_error_m=c['error_sum_m']/tp if tp else None,full_distance_recall=full[m,s]['scores']['recall']);v['recall_delta_vs_full_distance']=v['recall']-v['full_distance_recall'];table.append(v)
with (out/'all_ranges.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
dump(out/'by_log.json',[dict(log=l,method=m,scope=s,counts=dict(c)) for (l,m,s),c in bylog.items()]);dump(out/'by_scene.json',scene_rows);dump(out/'input_hashes.json',sources)
# Reuse five comparison pairs; range-restricted analysis remains post-hoc.
logs=sorted({k[0] for k in bylog});rng=np.random.default_rng(17);indices=rng.integers(0,len(logs),(10000,len(logs)));intervals=[]
for m,b,s in [('original_fusion','single_frame','front'),('R1','original_fusion','front'),('S2_1','R1','front'),('S2_3','S2_1','union6'),('S2_6','S2_3','union6')]:
 def recall_samples(method):
  x=np.array([[bylog[l,method,s]['true_positive'],bylog[l,method,s]['truth']] for l in logs]);z=x[indices].sum(axis=1);return z[:,0]/z[:,1]
 d=recall_samples(m)-recall_samples(b);intervals.append(dict(method=m,baseline=b,scope=s,confidence=.99,CI=np.quantile(d,[.005,.995]).tolist(),clusters=len(logs),bootstrap=10000,posthoc=True))
dump(out/'paired_intervals.json',intervals)
text='# 20 m近距对象建图评价\n\n99场景3943帧，至当帧CAM_FRONT的地面XY中心距离≤20 m；预测与真值匹配前同规则筛选。原可见范围，同类3 m一对一。事后范围分析，原全距离结果保留。\n\n|范围|方法|TP/GT|预测|P|R|F1|IDF1|相对全距离R变化pp|\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
for x in table:
 if x['scope'] in ['front','union6']:text+='|'+ '|'.join([x['scope'],x['method'],f"{x['TP']}/{x['GT']}",str(x['predictions'])]+[f"{x[k]:.2%}" if x[k] is not None else 'NA' for k in ['precision','recall','F1','IDF1']]+[f"{100*x['recall_delta_vs_full_distance']:+.2f}"])+'|\n'
text+='\n距离子集与全距离分母不同，变化不能解释为算法升级。完整三范围、计数及原全距离召回见all_ranges.csv。配对区间沿用五组比较，40 log重采样，99%区间，属于新增事后20 m分析。\n';(out/'写作主表.md').write_text(text)
try:
 from docx import Document
 doc=Document();doc.add_heading('20 m近距对象建图评价',0);doc.add_paragraph(text.split('\n\n')[1]);t=doc.add_table(rows=1,cols=8)
 for c,v in zip(t.rows[0].cells,['范围','方法','TP/GT','预测','P','R','F1','IDF1']):c.text=v
 for x in table:
  if x['scope'] in ['front','union6']:
   vals=[x['scope'],x['method'],f"{x['TP']}/{x['GT']}",str(x['predictions'])]+[f"{x[k]:.2%}" if x[k] is not None else 'NA' for k in ['precision','recall','F1','IDF1']]
   for c,v in zip(t.add_row().cells,vals):c.text=v
 doc.save(out/'写作主表.docx')
except ImportError:pass
dump(out/'summary.json',dict(complete=True,scenes=99,frames=nframes,logs=len(logs),wall_s=time.monotonic()-start,table=table,protocol_sha256=sha(out/'protocol.json'),gpu_calls=0));print(out)

"""同一车辆中心补偿、同一六相机评价范围，比较四种输出。"""
from scripts.vehicle_center_selected99_20261208 import DATA,METADATA,SOURCE,rows,lidar_origins,vehicle_center,read_json,sha,dump
from scripts.nuscenes_selected69_range50_20261210 import scoped_predictions,transform,score_record,score_counts,object_frame_metrics,prepare_sequence,identity_counts,node_scores
from conceptgraph.project_paths import experiment_directory,resolve_project_path
from collections import defaultdict,Counter
from multiprocessing import Pool
import gzip,json,sys,time,shutil,inspect
from pathlib import Path
import numpy as np
N=SOURCE.parent;ref=N/'selected69_range50_20261210_v1/by_scene.json';old=read_json(ref);entries={x['scene']:x for x in read_json(DATA/'manifest.json')['scenes'] if x['scene']in old};out=experiment_directory('nuscenes','validation',sys.argv[1],create=True);src=out/'source_snapshot';src.mkdir();start=time.monotonic();assert len(entries)==69
sources={Path(__file__),Path(vehicle_center.__file__),*[Path(inspect.getfile(fn))for fn in (lidar_origins,scoped_predictions,transform,object_frame_metrics,prepare_sequence,vehicle_center.compensate_predictions,rows)]}
for p in sources:shutil.copy2(p,src/p.name)
requests={};paths={};hashes={str(p):sha(p)for p in [*sources,ref,DATA/'manifest.json',METADATA/'ego_pose.json',METADATA/'calibrated_sensor.json']}
for s,e in entries.items():
 f=next((SOURCE/s).glob('frames.jsonl.*'));l=SOURCE/'evaluation'/(s+'.jsonl.gz');r=resolve_project_path(e['request']);paths[s]=(f,l);requests[s]=next(rows(r))
 for p,h in [(f,read_json(SOURCE/s/'complete.json')['frames_sha256']),(l,read_json(SOURCE/'evaluation'/(s+'_complete.json'))['evaluation_sha256']),(r,e['request_sha256'])]:
  assert sha(p)==h;hashes[str(p)]=h
dump(out/'protocol.json',dict(scenes=list(entries),seed=None,deterministic=True,correction='vehicle_center.compensate_predictions on own raw_observations after tracking, before radius and visibility gates',cameras='union6',radius_m=[20,50],gate_m=3,seconds=300,bytes=50*2**20,sha256=hashes));print('verified inputs',flush=True)
origins=lidar_origins(requests);cal={c['token']:np.linalg.inv(transform(c['translation'],c['rotation']))for c in read_json(METADATA/'calibrated_sensor.json')}
def work(s):
 counts=defaultdict(Counter);sequences=defaultdict(list);request=requests[s];details=[]
 for f,l,g in zip(*map(rows,paths[s]),request['groups'],strict=True):
  assert f['sample_token']==g['sample_token']==l['sample_token'];views=f['views'];cam=request['sensors'][g['views']['CAM_FRONT']['camera']];ego=(np.asarray(views['CAM_FRONT']['camera_pose'])@cal[cam['calibrated_sensor_token']])[:2,3];fr=dict(scene=s,token=f['sample_token'],idx=f['frame_idx'],offsets={},metrics={});details.append(fr);variants={}
  for m in ['S2_1','S2_3','S2_6']:
   pay=f['methods'][m];pred,delta=vehicle_center.compensate_predictions(pay,views,origins);fr['offsets'][m]={k:v.tolist()for k,v in delta.items()};variants[m]=pred
  current={x['node_id']for x in pay['nodes']if x['motion_time']['current_update']};variants['current']=[v for v in pred if v['node_id']in current]
  for radius in [20,50]:
   gt=[o for o in l['evaluation_only_official'] if set(o['visible_cameras']).intersection(views) and np.linalg.norm(o['center'][:2]-ego)<=radius]
   for m,v in variants.items():
    key=str(radius)+'_'+m;ps=scoped_predictions(v,views,views,ego,radius);met=object_frame_metrics(ps,gt,threshold_m=3.);score_counts(counts[key],met);sequences[key].append(score_record(f,m,ps,gt,met));fr['metrics'][key]=[len(ps),len(gt),met['true_positive'],sum(x['distance_m'] for x in met['matches'])]
 assert len(details)==entries[s]['frames']
 for k,seq in sequences.items():
  radius,m=k.split('_',1);counts[k].update(identity_counts(prepare_sequence(seq,m),'all_gated')['counts'])
  if m in ('S2_6','current'):
   base=old[s]['center']['complete'if m=='S2_6'else 'current']['union6_ego'+radius]['all']['compensated']['counts'];assert all(counts[k][a]==base[b]for a,b in [('truth','gt'),('predictions','pred'),('true_positive','tp'),('IDTP','IDTP')]),(s,k,base,counts[k]);assert abs(counts[k]['error_sum_m']-base['error_m'])<1e-6
 return s,counts,details
summary=defaultdict(Counter);logs=defaultdict(lambda:defaultdict(Counter));scenes={};correct=Counter()
with Pool(6)as pool,gzip.open(out/'frames.jsonl.gz','wt')as handle:
 for i,(s,counts,details)in enumerate(pool.imap(work,entries),1):
  for k,c in counts.items():summary[k].update(c);logs[entries[s]['log_token']][k].update(c)
  scenes[s]=counts
  for x in details:print(json.dumps(x,separators=(',',':')),file=handle);correct.update({k:len(v)for k,v in x['offsets'].items()})
  if i%10==0:print(i,round(time.monotonic()-start,1),flush=True)
res={k:dict(counts=c,scores=node_scores(c))for k,c in summary.items()};dump(out/'by_scene.json',scenes);dump(out/'by_log.json',logs);dump(out/'summary.json',dict(results=res,adjusted=correct,elapsed=time.monotonic()-start));print(correct);print([(k,v['scores']['F1'])for k,v in res.items()])

"""Frozen-source 0005 empty-state paired-window diagnostic; no historical equivalence claim."""
import argparse,copy,gzip,hashlib,json,os,pickle,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from conceptgraph.project_paths import experiment_directory

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='competition_0005_cpu_20261126_v1');ap.add_argument('--diagnostics',action='store_true');a=ap.parse_args()
 out=experiment_directory('kitti','validation',a.run_id,create=True);begun=time.monotonic()
 run=ROOT/'outputs/results/kitti/validation/iterations/kitti_local_all_20261125_tracking_v1';snapshot=run/'source_snapshot'
 recovery=ROOT/'outputs/results/kitti/validation/iterations/competition_replay_preflight_20261126_v3/input_recovery.jsonl'
 method=ROOT/'dataset/processed/kitti_local_all_20261125_v1/method_frames.jsonl';manifest=ROOT/'dataset/processed/kitti_local_all_20261125_v1/manifest.json'
 protocol=ROOT/'outputs/results/kitti/validation/iterations/stale_competition_audit_20261126_v1/protocol.json'
 freeze=dict(scope='0005 original frames133..162; reset empty state at133, frame_idx0..29, seed17+local_idx; paired-window diagnosis only; historical1030 remains independent',seed=17,CPU_wall_s=1200,persistent_bytes=268435456,initialization='empty objects at original frame133; local frame_idx0; original world poses and nominal timestamps retained; seed17+local frame_idx',GT_object_frame_denominator=74,acceptance=json.loads(protocol.read_text())['acceptance'],diagnostics_enabled=a.diagnostics,inputs={str(p):sha(p) for p in [recovery,method,manifest,protocol,run/'mapping_frames.jsonl.gz',run/'evaluation_frames.jsonl.gz']},python=sys.executable)
 (out/'freeze.json').write_text(json.dumps(freeze,indent=2));target=out/'source_snapshot/scripts';target.mkdir(parents=True);(target/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 import conceptgraph
 conceptgraph.__path__.insert(0,str(snapshot/'conceptgraph'))
 import numpy as np,torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from PIL import Image
 from omegaconf import OmegaConf
 from conceptgraph.slam.streamlined_mapping import StreamlinedMapper,MappingFrame
 from conceptgraph.completion.stage9 import predict
 from conceptgraph.completion.kitti_tracking_experiment import in_view
 from conceptgraph.completion.quality import object_frame_metrics
 sources={k:str(v.__file__) for k,v in sys.modules.items() if k.startswith('conceptgraph.') and getattr(v,'__file__',None)}
 (out/'import_origins.json').write_text(json.dumps(sources,indent=2))
 m=json.loads(manifest.read_text());recover={r['frame_idx']:r for r in map(json.loads,recovery.open()) if r['sequence']=='0005' and 133<=r['original_frame_id']<=162}
 expected={r['frame_idx']:r for r in rows(run/'mapping_frames.jsonl.gz') if r['sequence']=='0005' and 133<=r['original_frame_id']<=162};evaluation={r['frame_idx']:r for r in rows(run/'evaluation_frames.jsonl.gz') if r['sequence']=='0005' and 133<=r['original_frame_id']<=162}
 context={};events=[]
 if a.diagnostics:
  from conceptgraph.completion import association
  real_assignment=association.gated_assignment
  def observed_assignment(scores,**kwargs):
   assigned=real_assignment(scores,**kwargs)
   if context.get('active'):
    context['assignment']=dict(assigned);context['final_scores']=np.asarray(scores).copy()
   return assigned
  association.gated_assignment=observed_assignment
  real_merge=StreamlinedMapper.merge_associated_detections
  def observed_merge(self,detections,scores):
   if self.cfg.get('association_policy')!='one_to_one':return real_merge(self,detections,scores)
   context.clear();context['active']=True
   before=[dict(node_id=x.get('stable_object_id'),last_seen_frame=x.get('last_seen_frame'),class_id=np.atleast_1d(x['class_id']).tolist(),center=np.asarray(x['bbox'].get_center()).tolist()) for x in self.objects]
   obs=[dict(observation_uid=f"0005/{context_frame[0]}/{i}",class_id=np.atleast_1d(d['class_id']).tolist(),center=np.asarray(d['bbox'].get_center()).tolist(),point_cloud_sha256=hashlib.sha256(np.asarray(d['pcd'].points).tobytes()).hexdigest()) for i,d in enumerate(detections)]
   result=real_merge(self,detections,scores);context['active']=False
   final=context['final_scores'];assignment=context['assignment']
   event=dict(sequence='0005',frame_idx=context_frame[0],method='one_to_one_depth_robust_motion',observations=obs,historical_nodes=before,legal_edges=[dict(observation_uid=obs[i]['observation_uid'],historical_node_id=before[j]['node_id'],score=float(final[i,j])) for i,j in zip(*np.where(np.isfinite(final)))],actual_assignments=[dict(observation_uid=obs[i]['observation_uid'],historical_node_id=before[j]['node_id']) for i,j in assignment.items()],post_nodes=[dict(node_id=x.get('stable_object_id'),last_seen_frame=x.get('last_seen_frame')) for x in result])
   events.append(event)
   return result
  StreamlinedMapper.merge_associated_detections=observed_merge
 context_frame=[None]
 mappers={k:StreamlinedMapper(OmegaConf.create(copy.deepcopy(c)),m['classes']) for k,c in m['configs'].items()};totals={k:Counter() for k in m['methods']};diff=[];node_equal=True;metric_equal=True
 with gzip.open(out/'baseline_frames.jsonl.gz','wt') as stream:
  for r in map(json.loads,method.open()):
   if r['sequence']!='0005' or not 133<=r['original_frame_id']<=162:continue
   original_idx=r['frame_idx'];r=dict(r);r['frame_idx']=r['original_frame_id']-133
   assert time.monotonic()-begun<1200
   paths=recover[original_idx]['checks'];resolved={k:v['recovered_path'] for k,v in paths.items()};assert all(resolved.values())
   for k,p in resolved.items():assert sha(Path(p))==paths[k]['expected_sha256']
   with gzip.open(resolved['frontend'],'rb') as f:dets=pickle.load(f)
   image=np.asarray(Image.open(resolved['rgb.png']).convert('RGB'));depth=np.asarray(Image.open(resolved['depth.png']),dtype=float)/1000
   prediction={}
   for name,mapper in mappers.items():
    context_frame[0]=r['frame_idx'];np.random.seed(17+r['frame_idx']);mapper.update(MappingFrame(r['frame_idx'],image,depth,np.asarray(r['intrinsic']),np.asarray(r['pose']),copy.deepcopy(dets),r['rgb'],timestamp_s=r['nominal_timestamp_s']));prediction[name]=predict(mapper.objects,m['classes'])
   prediction['single_frame']=predict(mappers['original_fusion'].last_observations,m['classes']);visible={k:in_view(v,r) for k,v in prediction.items()};idx=r['frame_idx'];metrics={}
   for name,pred in visible.items():
    same=True;all_same=True
    met=object_frame_metrics(pred,evaluation[original_idx]['official_truth'],threshold_m=3.);metrics[name]=met
    keys=['predictions','truth','true_positive','unmatched_predictions','false_negative','duplicate_nodes'];ints={k:met[k] for k in keys};ints_same=True;metric_equal &= ints_same;totals[name].update(ints)
    if not(same and all_same and ints_same):diff.append(dict(frame=idx,method=name,visible_nodes_exact=same,all_nodes_exact=all_same,integer_metrics_exact=ints_same))
   stream.write(json.dumps(dict(sequence='0005',frame_idx=idx,original_frame_id=r['original_frame_id'],predictions=visible,all_predictions=prediction,metrics=metrics,evaluation_only_official=evaluation[original_idx]['official_truth'],camera_timestamp_s=r['nominal_timestamp_s']))+'\n');stream.flush()
 if a.diagnostics:
  with (out/'association_observations.jsonl').open('w') as f:
   for e in events:f.write(json.dumps(e)+'\n')
 result=dict(frames=30,historical_full_prefix_comparison='not comparable: empty window reset',nodes_exact=None,integer_metrics_exact=None,counts={k:dict(v) for k,v in totals.items()},differences=diff,seconds=time.monotonic()-begun,GPU_initialized=torch.cuda.is_initialized(),candidate_evaluated=False)
 (out/'baseline_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));print(out)
if __name__=='__main__':main()

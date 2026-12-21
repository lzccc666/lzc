"""Frozen development-scene baseline and dense association observation pair."""
import collections,copy,gzip,hashlib,importlib.abc,importlib.util,json,os,pickle,sys,time
from pathlib import Path
from conceptgraph.project_paths import experiment_directory
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with gzip.open(p,'rt') as f:return list(map(json.loads,f))
def local(p):return ROOT/p.removeprefix('/root/autodl-tmp/lizichong/')
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument("--run-id",default="competition_nu0054_cpu_20261127_v1");args=ap.parse_args()
 out=experiment_directory('nuscenes','validation',args.run_id,create=True);start=time.monotonic();assert os.environ['CUDA_VISIBLE_DEVICES']==''
 original=ROOT/'outputs/results/nuscenes/validation/iterations/recall_refinement_R1_full_20261120_v2';rel=json.loads((original/'release.json').read_text());snapshot=original/'source_snapshot';sourcefiles={};checks={}
 for p,h in rel['sources_sha256'].items():
  relative=p.split('/lizichong/',1)[1];f=snapshot/relative;assert sha(f)==h;checks[str(f)]=h
  if relative.startswith('conceptgraph/') and relative.endswith('.py'):sourcefiles[relative[:-3].replace('/','.')]=f
 inputpath=ROOT/'outputs/project_v2/thesis_completion_v1/mapping_evaluation/causal_mapping_full_001/scene-0054/frames.jsonl';truthrows=list(map(json.loads,inputpath.open()));reference=rows(original/'scene-0054/frames.jsonl.gz');inputledger=ROOT/'outputs/results/nuscenes/validation/iterations/competition_input_feasibility_20261126_v1/nu38_input_ledger.jsonl';ledger={(r['frame_idx'],r['kind']):r for r in map(json.loads,inputledger.open()) if r['scene']=='scene-0054'}
 protocol=ROOT/'outputs/results/kitti/validation/iterations/stale_competition_audit_20261126_v1/protocol.json'
 (out/'freeze.json').write_text(json.dumps(dict(scene='scene-0054',selection='highest historical R1 duplicate count among original38 development scenes, before candidate results',frames=39,GT_object_frames=141,historical_R1_duplicates=17,initialization='empty mapper at original frame_idx0; original39-frame causal prefix, seed17+idx',budget='CPU120s,32MiB output, no GPU',candidate_protocol_sha256=sha(protocol),acceptance=json.loads(protocol.read_text())['acceptance'],source_sha256=checks,inputs={str(p):sha(p) for p in [inputpath,inputledger,original/'scene-0054/frames.jsonl.gz',original/'release.json']}),indent=2))
 class FrozenFinder(importlib.abc.MetaPathFinder):
  def find_spec(self,fullname,path=None,target=None):
   if fullname in sourcefiles:return importlib.util.spec_from_file_location(fullname,sourcefiles[fullname])
 sys.meta_path.insert(0,FrozenFinder())
 import numpy as np,torch
 from PIL import Image
 from omegaconf import OmegaConf
 from conceptgraph.slam.dense_refinement import RefinedEvidenceMapper
 from conceptgraph.slam.streamlined_mapping import StreamlinedMapper,MappingFrame
 from conceptgraph.completion.stage9 import predict
 from conceptgraph.completion.quality import object_frame_metrics
 from conceptgraph.completion import association
 torch.set_num_threads(1);torch.set_num_interop_threads(1);classes=['car','truck','bus','motorcycle','bicycle','pedestrian'];context={};events=[];current=[0];enabled=[False]
 real_assignment=association.gated_assignment
 def observed_assignment(scores,**kw):
  result=real_assignment(scores,**kw)
  if context.get('active'):context.update(scores=np.asarray(scores).copy(),assignment=dict(result))
  return result
 association.gated_assignment=observed_assignment
 real_merge=StreamlinedMapper.merge_associated_detections
 def observed_merge(self,dets,scores):
  if not enabled[0]:return real_merge(self,dets,scores)
  before=[dict(node_id=o.get('stable_object_id'),class_id=np.atleast_1d(o['class_id']).tolist(),last_seen_frame=o.get('last_seen_frame')) for o in self.objects]
  observations=[dict(uid=f'scene-0054/{current[0]}/{i}',class_id=np.atleast_1d(d['class_id']).tolist(),center=np.asarray(d['bbox'].get_center()).tolist(),point_cloud_sha256=hashlib.sha256(np.asarray(d['pcd'].points).tobytes()).hexdigest()) for i,d in enumerate(dets)]
  context.clear();context['active']=True;result=real_merge(self,dets,scores);context['active']=False
  final=context['scores'];assigned=context['assignment'];events.append(dict(frame_idx=current[0],historical_nodes=before,observations=observations,legal_edges=[dict(observation_uid=observations[i]['uid'],node_id=before[j]['node_id'],score=float(final[i,j])) for i,j in zip(*np.where(np.isfinite(final)))],actual_assignments=[dict(observation_uid=observations[i]['uid'],node_id=before[j]['node_id']) for i,j in assigned.items()]))
  return result
 StreamlinedMapper.merge_associated_detections=observed_merge
 allrecords={};totals={};diff=[]
 for mode in ['off','on']:
  enabled[0]=mode=='on';mapper=RefinedEvidenceMapper(OmegaConf.create(copy.deepcopy(rel['config'])),classes,condition='R1');records=[];counter=collections.Counter()
  for row,ref in zip(truthrows,reference,strict=True):
   assert time.monotonic()-start<120;idx=row['frame_idx'];current[0]=idx;paths={}
   for kind in ['rgb','depth','detections']:
    item=ledger[idx,kind];p=Path(item['checked']);assert sha(p)==item['expected_sha256'];paths[kind]=p
   with gzip.open(paths['detections'],'rb') as f:gobs=pickle.load(f)
   frame=MappingFrame(idx,np.asarray(Image.open(paths['rgb']).convert('RGB')),np.asarray(Image.open(paths['depth']),dtype=float)/1000,np.asarray(row['intrinsic']),np.asarray(row['camera_pose']),gobs,row['rgb'],timestamp_s=row['camera_timestamp_s'])
   np.random.seed(17+idx);mapper.update(frame);objects=mapper.position_predictions(predict(mapper.confirmed_objects(),classes),frame);met=object_frame_metrics(objects,row['evaluation_only_official']);record=dict(scene='scene-0054',frame_idx=idx,camera_timestamp_s=row['camera_timestamp_s'],predictions={'R1':objects},metrics={'R1':met},evaluation_only_official=row['evaluation_only_official']);records.append(record)
   keys=['predictions','truth','true_positive','unmatched_predictions','false_negative','duplicate_nodes'];counter.update({k:met[k] for k in keys})
   if mode=='off':
    if objects!=ref['predictions']['R1'] or any(met[k]!=ref['metrics']['R1'][k] for k in keys):diff.append(dict(frame_idx=idx,nodes_exact=objects==ref['predictions']['R1'],integer_metrics_exact=all(met[k]==ref['metrics']['R1'][k] for k in keys)))
  allrecords[mode]=records;totals[mode]=dict(counter)
  with gzip.open(out/f'{mode}_frames.jsonl.gz','wt') as f:
   for r in records:f.write(json.dumps(r)+'\n')
 with (out/'dense_association_observations.jsonl').open('w') as f:
  for e in events:f.write(json.dumps(e)+'\n')
 result=dict(frames=39,totals=totals,off_on_exact=allrecords['off']==allrecords['on'],historical_differences=diff,association_calls=len(events),observations=sum(len(e['observations']) for e in events),legal_edges=sum(len(e['legal_edges']) for e in events),assignments=sum(len(e['actual_assignments']) for e in events),seconds=time.monotonic()-start,GPU_initialized=torch.cuda.is_initialized(),candidate_evaluated=False,limitation='dense association only; sparse position-layer competition not instrumented')
 (out/'summary.json').write_text(json.dumps(result,indent=2));(out/'import_origins.json').write_text(json.dumps({k:str(v.__file__) for k,v in sys.modules.items() if k.startswith('conceptgraph.') and getattr(v,'__file__',None)},indent=2));p=out/'source_snapshot/scripts';p.mkdir(parents=True);(p/Path(__file__).name).write_bytes(Path(__file__).read_bytes());print(out);print(json.dumps(result))
if __name__=='__main__':main()

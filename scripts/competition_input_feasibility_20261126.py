"""One bounded local-only feasibility audit; no mapper/model imports."""
import collections,gzip,hashlib,json,time,shutil
from pathlib import Path
from conceptgraph.project_paths import experiment_directory
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def local(p):
 return ROOT/p.removeprefix('/root/autodl-tmp/lizichong/') if p.startswith('/root/autodl-tmp/lizichong/') else Path(p)
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument("--run-id",default="competition_input_feasibility_20261126_v1");args=ap.parse_args()
 out=experiment_directory('nuscenes','validation',args.run_id,create=True);start=time.monotonic()
 kroot=ROOT/'outputs/results/kitti/validation/iterations';nroot=ROOT/'outputs/results/nuscenes/validation/iterations';baseline=nroot/'recall_refinement_R1_full_20261120_v2';release=json.loads((baseline/'release.json').read_text());causal=ROOT/'dataset/processed/preparation_history/development_causal_inputs_full_001';complete=json.loads((causal/'complete.json').read_text());verification=nroot/'association_R1_unknown_ttl_verification_20261123_v1'
 freeze=dict(scope='KITTI existing1030 frames; nuScenes original38 development scenes only; no selected99 outputs',budget='120s CPU, 16MiB persistent, no GPU/download',unchanged_protocol_sha256=sha(kroot/'stale_competition_audit_20261126_v1/protocol.json'),inputs_sha256={str(p):sha(p) for p in [baseline/'release.json',baseline/'input_fingerprints.json',causal/'complete.json',ROOT/'outputs/reports/kitti_local_all_20261125/duplicate_proxy_diagnosis_v1.json']})
 (out/'freeze.json').write_text(json.dumps(freeze,indent=2));cache={}
 def check(p,expected):
  if p not in cache:cache[p]=sha(p) if p.is_file() else None
  return cache[p]==expected
 recovery={};kitti=collections.defaultdict(collections.Counter);dups=collections.defaultdict(list)
 for r in map(json.loads,(kroot/'competition_replay_preflight_20261126_v3/input_recovery.jsonl').open()):recovery[r['sequence'],r['frame_idx']]=r
 for f,e in zip(rows(kroot/'kitti_local_all_20261125_tracking_v1/mapping_frames.jsonl.gz'),rows(kroot/'kitti_local_all_20261125_tracking_v1/evaluation_frames.jsonl.gz'),strict=True):
  s=f['sequence'];c=kitti[s];c['frames']+=1;c['GT_object_frames']+=len(e['official_truth']);c['R1_duplicates']+=e['metrics']['one_to_one_depth_robust_motion']['duplicate_nodes'];c['mapper_input_ready']+=recovery[s,f['frame_idx']]['mapper_input_ready']
  matched={x['prediction_index'] for x in e['metrics']['one_to_one_depth_robust_motion']['matches']}
  import math
  for i,p in enumerate(f['predictions']['one_to_one_depth_robust_motion']):
   if i not in matched and p['last_seen_frame']<f['frame_idx'] and any(p['category']==g['category'] and math.dist(p['center'][:2],g['center'][:2])<=3 for g in e['official_truth']):dups[s].append(dict(frame_idx=f['frame_idx'],original_frame_id=f['original_frame_id']))
 krows=[]
 for s,c in sorted(kitti.items(),key=lambda v:-v[1]['R1_duplicates']):
  prefix=[]
  if dups[s]:
   end=min(x['frame_idx'] for x in dups[s]);prefix=[recovery[s,i] for i in range(end+1)]
  missing=[dict(sequence=s,original_frame_id=r['original_frame_id'],kind=k,expected_sha256=v['expected_sha256'],original_or_checked_paths=[x['path'] for x in v['tested']]) for r in prefix for k,v in r['checks'].items() if k in ['rgb.png','depth.png'] and not v['recovered_path']]
  krows.append(dict(sequence=s,**c,earliest_stale_duplicate=dups[s][0] if dups[s] else None,min_prefix_frames=len(prefix),min_prefix_missing_RGB_depth_files=len(missing)))
  if s=='0002':(out/'kitti_0002_minimum_restore.json').write_text(json.dumps(dict(selection='highest saved R1 duplicate count, earliest stale duplicate; no claim this is actual competition',sequence=s,prefix_original_frames=[r['original_frame_id'] for r in prefix],missing=missing),indent=2))
 nrows=[];inputledger=[];association_keys=collections.Counter();association_count=0
 for scene in release['scenes']:
  name=scene['scene'];c=collections.Counter();p=baseline/name/'frames.jsonl.gz'
  assert time.monotonic()-start<120
  for r in rows(p):
   idx=r['frame_idx'];c['frames']+=1;c['GT_object_frames']+=len(r['evaluation_only_official']);c['R1_duplicates']+=r['metrics']['R1']['duplicate_nodes'];ready=True
   for kind in ['rgb','depth','detections']:
    original=local(r['input'][kind]);candidate=original
    if kind in ['rgb','depth']:
     rel=f"converted/{name}/{'color' if kind=='rgb' else 'depth'}/{idx:06d}.{'jpg' if kind=='rgb' else 'png'}";expected=complete['files_sha256'].get(rel)
     if not candidate.is_file():candidate=causal/rel
    else:expected=r['input']['detections_sha256']
    exact=expected is not None and check(candidate,expected);ready &= exact;c[kind+'_exact']+=exact
    inputledger.append(dict(scene=name,frame_idx=idx,kind=kind,original=str(original),checked=str(candidate),expected_sha256=expected,exists=candidate.is_file(),exact=exact))
   c['mapper_frame_ready']+=ready
  v=verification/name/'association_confirmation.jsonl.gz'
  if v.is_file():
   for r in rows(v):
    for a in r['associations']:association_keys.update(a.keys());association_count+=1
  c['pose_exact']=check(causal/f'converted/{name}/poses.txt',complete['files_sha256'][f'converted/{name}/poses.txt']);c['intrinsics_exact']=check(causal/f'converted/{name}/intrinsics.txt',complete['files_sha256'][f'converted/{name}/intrinsics.txt'])
  nrows.append(dict(scene=name,log_token=scene['log_token'],**c,full_input_prefix_ready=c['mapper_frame_ready']==c['frames'] and bool(c['pose_exact']) and bool(c['intrinsics_exact'])))
 with (out/'nu38_input_ledger.jsonl').open('w') as f:
  for r in inputledger:f.write(json.dumps(r)+'\n')
 fingerprints=json.loads((baseline/'input_fingerprints.json').read_text());fp=[dict(path=str(local(p)),exact=check(local(p),h)) for p,h in fingerprints.items()]
 result=dict(kitti=krows,nuscenes38=nrows,nu38_frames=sum(x['frames'] for x in nrows),nu38_GT=sum(x['GT_object_frames'] for x in nrows),nu38_full_input_prefix_scenes=sum(x['full_input_prefix_ready'] for x in nrows),baseline_fingerprints=fp,verification_association_records=association_count,verification_association_key_counts=dict(association_keys),seconds=time.monotonic()-start,candidate_evaluated=False)
 (out/'summary.json').write_text(json.dumps(result,indent=2));target=out/'source_snapshot/scripts';target.mkdir(parents=True);shutil.copy2(__file__,target/Path(__file__).name);print(out);print(json.dumps({k:v for k,v in result.items() if k not in ['kitti','nuscenes38','baseline_fingerprints']}))
if __name__=='__main__':main()

"""Check frozen shared-observation condition; do not evaluate an ineligible candidate."""
import argparse,collections,gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(p):
 with gzip.open(p/'baseline_frames.jsonl.gz','rt') as f:return list(map(json.loads,f))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--off-run',required=True);ap.add_argument('--on-run',required=True);a=ap.parse_args()
 base=ROOT/'outputs/results/kitti/validation/iterations';off=base/a.off_run;on=base/a.on_run
 plain,observed=load(off),load(on);events=list(map(json.loads,(on/'association_observations.jsonl').open()));assert plain==observed
 classes=json.loads((ROOT/'dataset/processed/kitti_local_all_20261125_v1/manifest.json').read_text())['classes']
 def category(x):
  counts=collections.Counter(x['class_id']);return classes[min(counts,key=lambda k:(-counts[k],k))]
 eligible=[];ledger=[]
 for e in events:
  f=observed[e['frame_idx']];pred=f['predictions']['one_to_one_depth_robust_motion'];allpred={p['node_id']:p for p in f['all_predictions']['one_to_one_depth_robust_motion']};hist={p['node_id']:p for p in e['historical_nodes']};obs={p['observation_uid']:p for p in e['observations']};assignment={x['observation_uid']:x['historical_node_id'] for x in e['actual_assignments']};byobs=collections.defaultdict(set);bynode=collections.defaultdict(set)
  for edge in e['legal_edges']:
   u,n=edge['observation_uid'],edge['historical_node_id']
   if category(obs[u])==category(hist[n]):byobs[u].add(n);bynode[n].add(u)
  for p in pred:
   if p['last_seen_frame']>=f['frame_idx']:continue
   n=p['node_id'];us=bynode[n];u=next(iter(us)) if len(us)==1 else None;t=assignment.get(u);q=allpred.get(t)
   passed=len(us)==1 and n not in assignment.values() and len(byobs[u])==2 and t in byobs[u] and t!=n and q is not None and q['last_seen_frame']==f['frame_idx'] and q['category']==p['category']
   case=dict(frame_idx=f['frame_idx'],original_frame_id=f['original_frame_id'],node_id=n,current_competing_observation_count=len(us),eligible=bool(passed),observation_uid=u,assigned_target=t)
   ledger.append(case)
   if passed:eligible.append(case)
 result=dict(frames=len(observed),GT_object_frames=sum(len(f['evaluation_only_official']) for f in observed),off_on_full_records_exact=plain==observed,association_calls=len(events),observations=sum(len(x['observations']) for x in events),legal_edges=sum(len(x['legal_edges']) for x in events),actual_assignments=sum(len(x['actual_assignments']) for x in events),R1_stale_exported_node_frames=len(ledger),eligible_stale_competition_node_frames=len(eligible),eligible=eligible,candidate_evaluated=False)
 (on/'eligibility_reproduced.json').write_text(json.dumps(result,indent=2))
 with (on/'stale_node_condition_ledger.jsonl').open('w') as f:
  for case in ledger:f.write(json.dumps(case)+'\n')
 target=on/'source_snapshot/scripts'/Path(__file__).name;target.write_bytes(Path(__file__).read_bytes());print(json.dumps(result))
if __name__=='__main__':main()

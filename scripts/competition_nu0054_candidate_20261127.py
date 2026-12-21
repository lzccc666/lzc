"""Evaluate the one preregistered export rule on the frozen CPU pair."""
import copy,collections,gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument("--run-id",default="competition_nu0054_cpu_20261127_v1");args=ap.parse_args()
 p=ROOT/'outputs/results/nuscenes/validation/iterations'/args.run_id
 def load(name):
  with gzip.open(p/name,'rt') as f:return list(map(json.loads,f))
 baseline=load('off_frames.jsonl.gz');observed=load('on_frames.jsonl.gz');assert baseline==observed
 protocol=ROOT/'outputs/results/kitti/validation/iterations/stale_competition_audit_20261126_v1/protocol.json'
 (p/'candidate_freeze.json').write_text(json.dumps(dict(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),pair_summary_sha256=hashlib.sha256((p/'summary.json').read_bytes()).hexdigest(),rule='exact preregistered same-class dense-association competition; sparse exports lacking such proof preserved',metrics_before_evaluation=False),indent=2))
 from conceptgraph.completion.quality import object_frame_metrics
 from conceptgraph.completion.temporal_identity_evaluation import prepare_sequence,identity_counts,return_diagnostics,metric_values,SUPPORTS
 events={r['frame_idx']:r for r in map(json.loads,(p/'dense_association_observations.jsonl').open())};classes=['car','truck','bus','motorcycle','bicycle','pedestrian'];cases=[];candidate=copy.deepcopy(baseline)
 def category(x):
  c=collections.Counter(x['class_id']);return classes[min(c,key=lambda k:(-c[k],k))]
 for frame in candidate:
  idx=frame['frame_idx'];e=events.get(idx);pred=frame['predictions']['R1'];allpred={x['node_id']:x for x in pred};remove=set()
  if e:
   hist={x['node_id']:x for x in e['historical_nodes']};obs={x['uid']:x for x in e['observations']};assignment={x['observation_uid']:x['node_id'] for x in e['actual_assignments']};byobs=collections.defaultdict(set);bynode=collections.defaultdict(set)
   for edge in e['legal_edges']:
    u,n=edge['observation_uid'],edge['node_id']
    if category(obs[u])==category(hist[n]):byobs[u].add(n);bynode[n].add(u)
   for n,x in allpred.items():
    if x.get('last_seen_frame',idx)>=idx:continue
    us=bynode[n]
    if len(us)!=1 or n in assignment.values():continue
    u=next(iter(us));t=assignment.get(u)
    if len(byobs[u])!=2 or t not in byobs[u] or t==n:continue
    q=allpred.get(t)
    if q is None:raise ValueError('target update/category unresolved; no candidate evaluation')
    if q.get('last_seen_frame')==idx and q['category']==x['category']:
     remove.add(n);cases.append(dict(frame_idx=idx,node_id=n,observation_uid=u,target=t))
  frame['predictions']['R1']=[x for x in pred if x['node_id'] not in remove];frame['metrics']['R1']=object_frame_metrics(frame['predictions']['R1'],frame['evaluation_only_official'],threshold_m=3.)
 def evaluate(records):
  counts=collections.Counter()
  for f in records:counts.update({k:f['metrics']['R1'][k] for k in ['predictions','truth','true_positive','unmatched_predictions','false_negative','duplicate_nodes']})
  prepared=prepare_sequence(records,'R1');ret=return_diagnostics(prepared)['counts'];ids={}
  for support in SUPPORTS:
   c=identity_counts(prepared,support)['counts'];ids[support]=dict(counts=dict(c)|dict(ret),metrics=metric_values(c))
  return dict(counts=dict(counts),recall=counts['true_positive']/counts['truth'],duplicate_rate=counts['duplicate_nodes']/counts['predictions'],identity=ids)
 b,c=evaluate(baseline),evaluate(candidate);limits=json.loads(protocol.read_text())['acceptance'];loss=b['recall']-c['recall'];reduction=(b['counts']['duplicate_nodes']-c['counts']['duplicate_nodes'])/b['counts']['duplicate_nodes'];rate_reduction=(b['duplicate_rate']-c['duplicate_rate'])/b['duplicate_rate']
 gates=dict(recall_loss=loss<=limits['R1_full_recall_loss_max'],sequence_recall_loss=loss<=limits['R1_each_sequence_recall_loss_max'],duplicate_count=reduction>=limits['R1_duplicate_count_reduction_min'],duplicate_rate=rate_reduction>=limits['R1_duplicate_rate_relative_reduction_min'])
 for support in SUPPORTS:
  bi,ci=b['identity'][support],c['identity'][support];gates[support+'_IDF1']=bi['metrics']['IDF1']-ci['metrics']['IDF1']<=limits['IDF1_absolute_loss_max']
  for key in ['adjacent_identity_changes','method_gap_changed_id']:gates[support+'_'+key]=ci['counts'][key]<=bi['counts'][key]
  key='adjacent_matched_transitions';den=bi['counts'][key];gates[support+'_transition_support']=((den-ci['counts'][key])/den<=limits['identity_transition_support_loss_relative_max']) if den else None
 result=dict(scope='one scene39frames141GT development diagnostic, not full1030 acceptance',baseline=b,candidate=c,removed_node_frames=cases,recall_loss=loss,duplicate_count_relative_reduction=reduction,duplicate_rate_relative_reduction=rate_reduction,gates=gates,local_all_gates_pass=all(x is True for x in gates.values()),full_scope_accepted=False)
 (p/'candidate_summary.json').write_text(json.dumps(result,indent=2));
 with gzip.open(p/'candidate_frames.jsonl.gz','wt') as f:
  for row in candidate:f.write(json.dumps(row)+'\n')
 target=p/'source_snapshot/scripts'/Path(__file__).name;target.write_bytes(Path(__file__).read_bytes());print(json.dumps(result))
if __name__=='__main__':main()

"""Audit saved evidence availability, without inferring shared observations from distance."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json,shutil
from pathlib import Path
from conceptgraph.project_paths import experiment_directory

ROOT=Path(__file__).resolve().parents[2]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='stale_competition_audit_20261126_v1');a=ap.parse_args()
    out=experiment_directory('kitti','validation',a.run_id,create=True)
    src=ROOT/'outputs/results/kitti/validation/iterations/kitti_local_all_20261125_tracking_v1'
    inputs=[src/'mapping_frames.jsonl.gz',src/'evaluation_frames.jsonl.gz',src/'identity_rows_v2.json']
    protocol=dict(status='preregistered_candidate_not_evaluated',scope='previously seen KITTI internal historical validation/regression; all 1030 saved frames, all 11 sequences',
      candidate='For an exported node not updated this frame, suppress only its current export iff exactly one current observation has a finite post-threshold association edge to it, that observation is assigned to another same-class node updated this frame, the observation has exactly these two feasible same-class historical nodes, and the stale node is unassigned this frame. Keep all other nodes; no deletion or ID merge; evaluate before memory mutation.',
      thresholds='Use each baseline frozen score threshold and feasibility gates unchanged; no added center-distance threshold. Reject ambiguous/many-to-one ownership. No GT in method. Seed17; one candidate only.',
      acceptance=dict(R1_full_recall_loss_max=.005,R1_each_sequence_recall_loss_max=.01,R1_duplicate_count_reduction_min=.25,R1_duplicate_rate_relative_reduction_min=.25,IDF1_absolute_loss_max=.005,adjacent_identity_change_count_increase_max=0,method_gap_changed_id_count_increase_max=0,identity_transition_support_loss_relative_max=.01,no_competition_nodes_removed=0),
      metrics='same-class XY<=3m maximum-cardinality then minimum-distance assignment from original evaluator; duplicate count and duplicates/prediction-node-frames; fixed GT object-frame recall; original identity all_gated and mutually_unique_gated both reported with IDTP/IDFP/IDFN and transition/return denominators; per-sequence and full aggregation. Zero denominators reported NA, never pass as zero. Require all gates for promotion.',
      baselines=['single_frame','original_fusion','one_to_one_depth_robust_motion'],negative_control='single_frame unchanged; retain full first-round negative results',
      budget=dict(CPU_seconds=120,persistent_bytes=10485760,GPU_calls=0),
      source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    counts=defaultdict(Counter);fields=defaultdict(Counter);ranges=defaultdict(list);framefields=Counter()
    with gzip.open(inputs[0],'rt') as f:
        for line in f:
            r=json.loads(line);s=r['sequence'];ranges[s].append(r['original_frame_id']);framefields.update(r.keys())
            for method,ps in r['predictions'].items():
                c=counts[s,method];c['frames']+=1;c['prediction_node_frames']+=len(ps)
                for p in ps:
                    fields[method].update(p.keys());c['stale_node_frames']+=p['last_seen_frame']<r['frame_idx']
                    for key in ['observation_uid','feasible_historical_node_ids','assigned_observation_uid','association_competition']:
                        c['present_'+key]+=key in p
    ledger=[dict(sequence=s,method=m,original_frame_min=min(ranges[s]),original_frame_max=max(ranges[s]),**v) for (s,m),v in sorted(counts.items())]
    audit=dict(status='insufficient_shared_observation_evidence',sequences=len(ranges),frames=sum(len(v) for v in ranges.values()),per_sequence=ledger,node_field_counts={m:dict(v) for m,v in fields.items()},frame_field_counts=dict(framefields),candidate_performance=None)
    (out/'evidence_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    for p in [Path(__file__),ROOT/'scripts/stale_competition_audit_20261126.py']:
        target=out/'source_snapshot'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    print(out);print(json.dumps(dict(frames=audit['frames'],sequences=audit['sequences'],status=audit['status'])))
if __name__=='__main__':main()

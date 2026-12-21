"""CPU-only frozen history export-policy regression; no model imports."""
import argparse,gzip,json,math,hashlib,time
from collections import defaultdict,Counter
from pathlib import Path
from conceptgraph.project_paths import experiment_directory

def rows(p):
    with gzip.open(p,'rt') as f:
        yield from map(json.loads,f)
def metric(pred,gt):
    edges=[[j for j,g in enumerate(gt) if p['category']==g['category'] and math.dist(p['center'][:2],g['center'][:2])<=3] for p in pred]
    owner={}
    def visit(i,seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen): owner[j]=i;return True
        return False
    for i in range(len(pred)): visit(i,set())
    matched=set(owner.values())
    return dict(predictions=len(pred),truth=len(gt),tp=len(owner),duplicates=sum(bool(e) and i not in matched for i,e in enumerate(edges)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='method_stale_export_cpu_20261126_v1');a=ap.parse_args()
    out=experiment_directory('kitti','validation',a.run_id,create=True)
    src=Path('outputs/results/kitti/validation/iterations/kitti_local_all_20261125_tracking_v1')
    inputs=[src/'mapping_frames.jsonl.gz',src/'evaluation_frames.jsonl.gz']
    freeze=dict(policy='retain iff last_seen_frame == frame_idx; no GT in filter',acceptance='duplicates reduce >=25%; absolute recall loss <=0.005 for R1; compare all three actual methods',scope='historical regression, all 1030 frames, 11 sequences; no parameter selection',inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},budget='CPU only; <=2 minutes; <10MiB output')
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2)); start=time.monotonic(); totals=defaultdict(Counter);seqs=set();n=0
    with (out/'per_frame.jsonl').open('w') as ledger:
        for f,e in zip(rows(inputs[0]),rows(inputs[1]),strict=True):
            assert (f['sequence'],f['frame_idx'])==(e['sequence'],e['frame_idx']);n+=1;seqs.add(f['sequence'])
            for m,p in f['predictions'].items():
                for policy,ps in [('saved',p),('current_only',[x for x in p if x['last_seen_frame']==f['frame_idx']])]:
                    v=metric(ps,e['official_truth']);totals[m,policy].update(v)
                    if policy=='saved':
                        assert v['tp']==e['metrics'][m]['true_positive'] and v['duplicates']==e['metrics'][m]['duplicate_nodes']
                    ledger.write(json.dumps(dict(sequence=f['sequence'],frame=f['frame_idx'],original_frame=f['original_frame_id'],method=m,policy=policy,**v))+'\n')
    result={}
    for m in f['predictions']:
        b=dict(totals[m,'saved']);c=dict(totals[m,'current_only']);loss=(b['tp']-c['tp'])/b['truth'];reduction=(b['duplicates']-c['duplicates'])/b['duplicates']
        result[m]=dict(saved=b,current_only=c,recall_loss=loss,duplicate_reduction=reduction,accepted=reduction>=.25 and loss<=.005)
    (out/'summary.json').write_text(json.dumps(dict(frames=n,sequences=sorted(seqs),seconds=time.monotonic()-start,methods=result),indent=2));print(out);print(json.dumps(result))
if __name__=='__main__': main()

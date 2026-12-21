"""Read-only recovery audit for the frozen KITTI CPU replay."""
import argparse,hashlib,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
from conceptgraph.project_paths import experiment_directory
ROOT=Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='competition_replay_preflight_20261126_v1');a=ap.parse_args()
    out=experiment_directory('kitti','validation',a.run_id,create=True)
    data=ROOT/'dataset/processed/kitti_local_all_20261125_v1';manifest=json.loads((data/'manifest.json').read_text())
    protocol=ROOT/'outputs/results/kitti/validation/iterations/stale_competition_audit_20261126_v1/protocol.json'
    freeze=dict(stage='input_recovery_before_mapper_import',budget='120 seconds CPU, 10MiB output, no GPU/dependency installation',candidate_protocol_sha256=digest(protocol),method_frames_sha256=digest(data/'method_frames.jsonl'),manifest_sha256=digest(data/'manifest.json'))
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2));totals=Counter();seq=defaultdict(Counter)
    with (out/'input_recovery.jsonl').open('w') as dest:
      for line in (data/'method_frames.jsonl').open():
        r=json.loads(line);s=r['sequence'];fid=f"{r['original_frame_id']:06d}";checks={}
        for kind,original,expected in [('frontend',r['cached_frontend']['path'],r['cached_frontend']['sha256'])]+[(Path(p).name,p,h) for p,h in r['input_sha256'].items()]:
          candidates=[Path(original)]
          if original.startswith('/root/autodl-tmp/lizichong/'):
            candidates.append(ROOT/original.removeprefix('/root/autodl-tmp/lizichong/'))
          if kind=='frontend':
            candidates.extend([ROOT/f'outputs/results/kitti/perception/frames/{s}/{fid}/detections.pkl.gz',ROOT/f'outputs/project_v2/thesis_completion_v1/mapping_evaluation/kitti_tracking_frontend_full_001/frames/{s}/{fid}/detections.pkl.gz'])
          else:
            candidates.extend([ROOT/f'dataset/processed/preparation_history/{name}/agent_inputs/{s}/{fid}/{kind}' for name in ['kitti_tracking_expanded_006','kitti_tracking_center90_002']])
            candidates.append(Path('/home/lzc/.local/share/lzc-thesis-1003/shared/thesis_completion_v1_bulk/kitti_tracking_expanded_006/agent_inputs')/s/fid/kind)
          tested=[];valid=None
          for p in dict.fromkeys(candidates):
            try:
              exists=p.is_file();h=digest(p) if exists else None;error=None
            except PermissionError as exc:
              exists=None;h=None;error=str(exc)
            tested.append(dict(path=str(p),exists=exists,sha256=h,exact=h==expected,error=error))
            if h==expected:valid=str(p);break
          checks[kind]=dict(expected_sha256=expected,recovered_path=valid,tested=tested)
          for c in [totals,seq[s]]:c[kind+('_exact' if valid else '_missing_or_mismatch')]+=1
        required=['frontend','rgb.png','depth.png'];ready=all(checks[k]['recovered_path'] for k in required)
        for c in [totals,seq[s]]:c['frames']+=1;c['mapper_input_ready']+=ready
        dest.write(json.dumps(dict(sequence=s,frame_idx=r['frame_idx'],original_frame_id=r['original_frame_id'],mapper_input_ready=ready,checks=checks))+'\n')
    sources=[]
    for old,h in manifest['source_sha256'].items():
      p=Path(old);rel=p.relative_to('/root/autodl-tmp/lizichong') if p.is_relative_to('/root/autodl-tmp/lizichong') else p
      if rel.is_absolute():
        for marker in ['conceptgraph/','scripts/']:
          if marker in old:
            rel=Path(marker+old.split(marker,1)[1]);break
      frozen=ROOT/'outputs/results/kitti/validation/iterations/kitti_local_all_20261125_tracking_v1/source_snapshot'/rel
      current=ROOT/rel
      sources.append(dict(original=old,expected=h,snapshot_exists=frozen.is_file(),snapshot_exact=frozen.is_file() and digest(frozen)==h,current_exact=current.is_file() and digest(current)==h))
    (out/'summary.json').write_text(json.dumps(dict(totals=dict(totals),per_sequence={s:dict(c) for s,c in seq.items()},frozen_sources=sources,baseline_replayed=False,candidate_evaluated=False),indent=2))
    for p in [Path(__file__),ROOT/'scripts/competition_replay_preflight_20261126.py']:
      dest=out/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    print(out);print(json.dumps(totals))
if __name__=='__main__':main()

"""复核两种含车道连接的规划配置中每条已生成路线，采用原连续路径校验器。"""
from scripts.thesis_lane_transitions_20261215 import context,N,base,lane_validation,lane_geometry,lane_constraints,experiment_directory,read,labels,tasks
from collections import Counter,defaultdict
from pathlib import Path
from multiprocessing import Pool
import sys,gzip,json,shutil,time,numpy as np
from scripts import thesis_lane_transitions_20261215 as source

def audit(r):
 ctx,heading=context(r);path=r['planner']['path'];a=base.validate_continuous_lane_path(path,ctx.topology,ctx.obstacle_grid,start_heading_xy=heading);assert r['legal']==a['valid'];return {k:r[k]for k in ['scene','log_token','frame_idx','query_index','condition','target_instance','replanned']}|{'audit':a}
if __name__=='__main__':
 start=time.monotonic();folder=N/'thesis_lane_transitions_20261215_v1';path=folder/'cases.jsonl.gz';records=list(map(json.loads,gzip.open(path,'rt')));assert len(records)==286;generated=[r for r in records if r['generated']];out=experiment_directory('nuscenes','validation',sys.argv[1],create=True);snap=out/'source_snapshot';snap.mkdir();inputs={}
 for p in [Path(__file__)]+[Path(m.__file__)for m in [source,base,lane_validation,lane_geometry,lane_constraints]]:shutil.copy2(p,snap/p.name);inputs[str(p)]=base.digest(p)
 for p in [path,folder/'protocol.json']:inputs[str(p)]=base.digest(p)
 for k,h in read(folder/'protocol.json')['hashes'].items():assert base.digest(k)==h
 base.dump(out/'protocol.json',dict(inputs=inputs,seed=None,independent_continuous_audit=True,estimated_seconds=180,estimated_bytes=3000000));result=defaultdict(Counter)
 with Pool(6)as pool,gzip.open(out/'audit.jsonl.gz','wt')as f:
  for i,x in enumerate(pool.imap(audit,generated),1):
   print(json.dumps(x),file=f);result[x['condition']].update(generated=1,passed=int(x['audit']['valid']));
   if i%30==0:print(i,time.monotonic()-start,flush=True)
 base.dump(out/'summary.json',dict(elapsed=time.monotonic()-start,results=result));print(result)

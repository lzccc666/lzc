"""在原地图栅格上重算车道连接约束，切换车道须随非零路径段发生。"""
from conceptgraph.completion import map_constraint_ablation as base
from conceptgraph.navigation import lane_geometry,lane_validation,lane_constraints
from conceptgraph.project_paths import experiment_directory,PROJECT_ROOT as P
from pathlib import Path
from collections import Counter,defaultdict
from multiprocessing import Pool
from scipy.spatial import cKDTree
import json,time,sys,shutil,gzip
import numpy as np
from shapely.geometry import shape
import shapely
from unittest.mock import patch
A=P/'outputs/project_v2/thesis_completion_v1/ablations/map_constraints_dev_full_001';N=P/'outputs/results/nuscenes/validation/iterations';cohort=N/'selected69_range50_20261210_v1/by_scene.json';read=lambda p:json.loads(p.read_text());sc=set(read(cohort));cases=A/'cases.jsonl';labels=['lane_connection','lane_direction_connection'];tasks=[x for x in map(json.loads,cases.open()) if x['scene']in sc and x['condition']in labels]
def context(x):
 p=A/'contexts'/Path(x['context']['path']).name;g=read(p/'context.json');z=np.load(p/'rasters.npz');obs=z['obstacle_grid'];pose=np.asarray(g['camera_pose']);heading=pose[:2,2]/np.linalg.norm(pose[:2,2]);geos={k:base.LaneGeometry(**dict(v,polygon=np.array(v['polygon']),centerline=np.array(v['centerline']))) for k,v in g['lane_geometries'].items()};tokens=list(geos)
 # 在各多边形外接矩形内计算原闭集判定，保持与原车道栅格一致。
 origin=z['origin_xy'];res=float(z['resolution']);size=obs.shape;top=base.LaneTopology(np.full(size,-1,dtype=np.int32),np.full(size,np.nan),np.full(size,np.inf),tokens,[v.lane_type for v in geos.values()],g['transitions'],{},dict(transition_endpoint_tolerance_m=2.),origin,res);top.geometries=geos
 for i,l in enumerate(geos.values()):
  tree=cKDTree(l.centerline[:,:2]);top._trees[i]=tree;lo=np.maximum(np.floor((l.polygon.min(axis=0)-origin)/res).astype(int),0);hi=np.minimum(np.ceil((l.polygon.max(axis=0)-origin)/res).astype(int)+1,size[::-1]);y,x0=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]];xy=np.column_stack([x0.ravel(),y.ravel()])*res+origin;inside=lane_geometry.contains_points(l.polygon,xy);rc=(i,y.ravel()[inside],x0.ravel()[inside]);top.memberships[rc]=True;d,k=tree.query(xy[inside]);top.headings[rc]=l.centerline[k,2];top.distances[rc]=d
 assert np.array_equal(top.lane_mask,z['lane_mask']);return base.Context(top,obs,z['drivable_mask'],shape(g['drivable_geojson']),list(map(shape,g['obstacles_geojson'])),None),heading

def run(x):
 c,h=context(x);start=tuple(x['common_start']['rc']);goal=tuple(x['common_goal']['rc']);condition=x['condition']
 with patch.object(base,'OFFSETS',tuple(d for d in base.OFFSETS if d!=(0,0))):
  plan=base.plan(c,start,goal,h,condition,wall_budget_s=3.,max_expansions=30000)
 path=plan['path'];audit=base.validate_continuous_lane_path(path,c.topology,c.obstacle_grid,start_heading_xy=h)if path else None
 return plan,audit
if __name__=='__main__' and len(sys.argv)==1:
 for x in tasks:
  if x['condition']==labels[1]and x['planner']['path'] and not x['evaluation']['full_lane_legal']:
   z,a=run(x);print(x['scene'],z['expanded'],z['failure'],z['elapsed_s'],a and a['valid'],a and a['illegal_transitions'],flush=True)

def replay(x):
 original=x['planner'];e=x['evaluation'];cond=x['condition'];changed=False;zero=bool(original['path'] and len(original['path'])<len(original['planner_lane_trace']));record={k:x[k]for k in ['scene','log_token','frame_idx','query_index','condition','target_instance','common_start','common_goal','context']}
 # 所有已输出的路线按同一规则检测原地切换，不使用复核结果决定是否重搜。
 if zero:
  result,a=run(x);changed=True
 else:
  result=original;a=e.get('independent_lane_audit')
 if result['path']:
  assert len(result['path'])==len(result['planner_lane_trace'])
  assert result['path'][0] and list(result['path'][0])==x['common_start']['rc'] and list(result['path'][-1])==x['common_goal']['rc']
 return dict(record,replanned=changed,old_legal=e.get('full_lane_legal'),old_path=original['path'] if changed else None,planner=result,independent_lane_audit=a,generated=bool(result['path']),legal=bool(a and a['valid']))
if __name__=='__main__' and len(sys.argv)>1:
 out=experiment_directory('nuscenes','validation',sys.argv[1],create=True);src=out/'source_snapshot';src.mkdir();hashes={};began=time.monotonic();assert len(tasks)==286
 for p in [Path(__file__)]+[Path(m.__file__)for m in [base,lane_geometry,lane_validation,lane_constraints]]:shutil.copy2(p,src/p.name);hashes[str(p)]=base.digest(p)
 for p in [cases,cohort,A/'release.json']:hashes[str(p)]=base.digest(p)
 for r in tasks:
  p=A/'contexts'/Path(r['context']['path']).name
  for file,key in [('rasters.npz','rasters_sha256'),('context.json','context_sha256')]:
   if str(p/file)not in hashes:hashes[str(p/file)]=base.digest(p/file)
   assert hashes[str(p/file)]==r['context'][key]
 base.dump(out/'protocol.json',dict(seed=None,deterministic_search=True,method='Reuse first search for all tasks. Replan any returned route having a lane switch at zero displacement, for both connection variants. Same 3s/30000 expansions per search. No outcome-dependent selection, threshold change or removal.',case_budget_s=3,wall_budget_s=180,bytes=30*2**20,hashes=hashes))
 with Pool(3)as pool:records=pool.map(replay,tasks,chunksize=1)
 counts=defaultdict(Counter);logs=defaultdict(lambda:defaultdict(Counter));scenes=defaultdict(lambda:defaultdict(Counter))
 with gzip.open(out/'cases.jsonl.gz','wt')as w:
  for r in records:
   w.write(json.dumps(r,ensure_ascii=False)+'\n');k=r['condition'];row=dict(tasks=1,replanned=int(r['replanned']),generated=int(r['generated']),passed=int(r['legal']));counts[k].update(row);logs[r['log_token']][k].update(row);scenes[r['scene']][k].update(row)
   if r['replanned']:print(k,r['scene'],r['query_index'],r['old_legal'],r['legal'],r['planner']['failure'],r['old_path']!=[list(x) for x in (r['planner']['path'] or [])])
 base.dump(out/'summary.json',dict(counts=counts,logs=logs,by_scene=scenes,elapsed=time.monotonic()-began));print(counts)

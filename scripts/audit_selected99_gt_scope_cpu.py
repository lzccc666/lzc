import json,gzip,lzma
from pathlib import Path
from collections import Counter
B=Path('/home/lzc/lzc');R=B/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1';M=B/'dataset/raw/nuscenes_trainval/v1.0-trainval';O=B/'outputs/reports/thesis_v8_metric_explain_20261127'
def rows(p):
 if p.with_suffix('.xz').exists():p=p.with_suffix('.xz')
 with (lzma.open if p.suffix=='.xz' else gzip.open)(p,'rt') as f:yield from map(json.loads,f)
manifest=json.loads((B/'dataset/processed/nuscenes_selected99_single8_local_v1/manifest.json').read_text());samples=set();c=Counter();first=Counter()
for s in manifest['scenes']:
 for f in rows(R/'evaluation'/f"{s['scene']}.jsonl.gz"):
  samples.add(f['sample_token']);c['frames']+=1
  for x in f['evaluation_only_official']:
   for scope,cams in [('front',{'CAM_FRONT'}),('front3',{'CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'}),('union6',set(x['visible_cameras']))]:
    if cams&set(x['visible_cameras']):c[scope]+=1;first[scope]+=int(f['frame_idx']==0)
 for f in rows(R/s['scene']/'frames.jsonl.gz'):
  if f['frame_idx']==0:
   first['frames']+=1;first['front_no_lidar']+=int(f['views']['CAM_FRONT']['lidar_token'] is None)
categories={x['token']:x['name'] for x in json.loads((M/'category.json').read_text())};instances={x['token']:categories[x['category_token']] for x in json.loads((M/'instance.json').read_text())}
for x in json.loads((M/'sample_annotation.json').read_text()):
 if x['sample_token'] not in samples:continue
 c['all_official_annotations']+=1;name=instances[x['instance_token']];accepted=name.startswith('human.pedestrian.') or name.startswith('vehicle.bus.') or name in {'vehicle.car','vehicle.truck','vehicle.motorcycle','vehicle.bicycle'}
 if accepted:c['class_whitelist']+=1;c['class_and_visibility_ge2']+=int(int(x['visibility_token'])>=2)
near=json.loads((R.parent/'nuscenes_selected99_near20_cpu_20261127_v1/summary.json').read_text());d=dict(counts=dict(c),first_frame=dict(first),near20={x['scope']:x['GT'] for x in near['table'] if x['method']=='S2_6'},meaning='object observations, same instance can repeat across frames')
(O/'gt_scope_counts.json').write_text(json.dumps(d,indent=2)+'\n');print(d)

"""Package parking records for review without counting repeated parking locations."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil

from conceptgraph.completion.navbench_stage1_20261124 import dump, sha
from conceptgraph.project_paths import experiment_directory


INPUTS=(('graph_full_v2','graph_first_feasible'),('behind_pool_v1','graph_candidate_pool'),
        ('behind_01','official_geometry_assisted'),('official_v1','official_geometry_assisted'))
OUTPUT='parking_candidate_review_20261211_release_v1'
THRESHOLD=2.0


def run(suffix):
    return experiment_directory('nuscenes','validation',f'parking_candidate_review_20261211_{suffix}')


def main():
    out=experiment_directory('nuscenes','validation',OUTPUT,create=True)
    records=[]; excluded=[]; seen=set(); versions={}
    for suffix,basis in INPUTS:
        root=run(suffix); path=root/'pending_cases.jsonl'; versions[str(path)]=sha(path)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if basis=='official_geometry_assisted':
            rows.sort(key=lambda row:(sum(ref['node_id'] is None for ref in row['references']),row['length_m'],row['task_id']))
        for row in rows:
            assert row['status']=='pending_human_review' and row['official_relation_audit']['passed']
            assert row['segments'] and all(len(s['poses'])>30 and s['swept_intervals']==len(s['poses'])-1 for s in row['segments'])
            assert row['independent_static_sweep_intervals']>0 and row['static_object_audit']
            duplicate=next((r for r in records if r['task_type']==row['task_type'] and r['map_location']==row['map_location'] and
                math.dist(r['goal']['center_xy'],row['goal']['center_xy'])<=THRESHOLD),None)
            if row['task_id'] in seen or duplicate:
                excluded.append(dict(excluded_task_id=row['task_id'],excluded_source=basis,
                                     retained_task_id=duplicate['task_id'] if duplicate else row['task_id']))
                continue
            seen.add(row['task_id'])
            row.update(input_source=basis, source_record=str(path), source_record_sha256=versions[str(path)])
            records.append(row)
    with (out/'pending_cases.jsonl').open('x',encoding='utf-8') as f:
        f.writelines(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n' for r in records)
    cols=['task_id','task_type','scene','frame_idx','instruction','status','input_source','length_m','contains_reverse',
          'independent_static_sweep_intervals','source_record']
    with (out/'pending_cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(records)
    groups=Counter((r['task_type'],r['input_source']) for r in records)
    dump(out/'summary.json',dict(pending_counts=Counter(r['task_type'] for r in records),
        source_breakdown={f'{task}/{source}':count for (task,source),count in sorted(groups.items())},
        duplicate_goal_distance_m=THRESHOLD, duplicates=excluded,total_pending_review=len(records),input_hashes=versions))
    snapshot=out/'source_snapshot'; snapshot.mkdir(); shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
    print(f'{out}: {dict(groups)} (removed {len(excluded)} duplicated stop locations)')


if __name__=='__main__':
    main()

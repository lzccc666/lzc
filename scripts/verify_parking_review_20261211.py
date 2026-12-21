"""Verify each selected parking curve against original map and full official boxes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from conceptgraph.completion.navbench_stage1_20261124 import dump, sha
from conceptgraph.navigation import parking_candidate_replay_20261211 as geometry
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from scripts.parking_candidate_batch_20261211 import jobs, map_model, schedule, truth_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path); args=parser.parse_args()
    records=[json.loads(line) for line in (args.run/'pending_cases.jsonl').read_text().splitlines()]
    indexed={r['sample_token'] for r in records}
    cohort=schedule(1)
    selection=cohort[0],indexed,*cohort[2:]
    evidence={task['sample_token']:(task,frame,truth_rows(ann,cats,attrs)) for task,frame,ann,cats,attrs in jobs(selection)}
    result=[]
    for r in records:
        task,frame,truth=evidence[r['sample_token']]
        assert task['start']==r['start'] and task['scene']==r['scene'] and task['frame_idx']==r['frame_idx']
        assert frame['GT_in_method'] is False and all(ref['official_annotation'] in [q['annotation'] for q in truth] for ref in r['references'])
        assert sha(Path(r['source_record']))==r['source_record_sha256']
        start=VehicleState(**r['start']); point=Point(start.x,start.y); model=map_model(r['map_location'])
        drive=geometry.local_road(model,point)
        if r.get('official_geometry_assisted'):
            area=[model.base.parking[i][1] for i in model.base.parking_index.query(drive,predicate='intersects')]
            drive=unary_union([drive,*(p.intersection(point.buffer(55)) for p in area if p.distance(point)<55.)])
        forb=[model.forbidden[i] for i in model.forbidden_tree.query(drive,predicate='intersects')]
        obs=[q['polygon'] for q in truth]
        prev=(start.x,start.y,start.yaw_rad); checked=0; maximum=0.
        for seg in r['segments']:
            cp=np.array(seg['curve_control_xy']); v0=cp[1]-cp[0]; v1=cp[-1]-cp[-2]
            assert math.dist(seg['poses'][0][:2],prev[:2])<1e-6
            assert abs(geometry.signed_angle(seg['poses'][0][2],prev[2]))<1e-6
            fit=geometry.curve_segment(cp[0],cp[-1],math.atan2(v0[1],v0[0]),math.atan2(v1[1],v1[0]),np.linalg.norm(v0),np.linalg.norm(v1))
            assert fit is not None and np.max(np.abs(fit[-1]-cp))<1e-6
            audit=geometry.audit_segment(fit,seg['gear'],drive,forb,obs)
            assert audit is not None, r['task_id']
            assert np.allclose(audit['poses'],seg['poses'],atol=1e-6,rtol=0)
            checked+=audit['swept_intervals']; maximum=max(maximum,audit['curvature_bound_per_m']);prev=seg['poses'][-1]
        stop=VehicleState(*prev)
        assert footprint_polygon(stop).centroid.distance(Point(r['goal']['center_xy']))<1e-6
        assert abs(geometry.signed_angle(stop.yaw_rad,r['goal']['yaw_rad']))<1e-6
        assert checked==r['independent_static_sweep_intervals']
        result.append(dict(task_id=r['task_id'],continuous_static_sweep_intervals=checked,
            maximum_curvature_per_m=maximum,official_obstacles=len(obs),walkways_and_crossings=len(forb),
            end_pose_matches=True, human_review_required=True))
    dump(args.run/'static_recheck.json',dict(all_passed=True,number_rechecked=len(result),
        all_official_same_frame_boxes=True,continuous_sweep_intervals=sum(r['continuous_static_sweep_intervals'] for r in result),
        cases=result))
    print(f'checked {len(result)} final candidates')


if __name__=='__main__':
    main()

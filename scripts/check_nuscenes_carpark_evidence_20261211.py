"""Check official carpark polygons against recorded rear-axle keyframes."""

import argparse
from collections import defaultdict
from pathlib import Path

from shapely.geometry import Point

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import experiment_directory
from scripts.lane_instruction_batch_20261211 import read_prior
from scripts.prepare_follow_ground_truth_20261211 import SOURCE_DATA, load, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cohort = set(load(experiment_directory('nuscenes','validation','selected69_range50_20261210_v1')
                      /'protocol.json')['kept_scenes'])
    requests = {r['scene']:request(r) for r in load(SOURCE_DATA/'manifest.json')['scenes'] if r['scene'] in cohort}
    ids={g['sample_token'] for r in requests.values() for g in r['groups']}
    lidar = {r['sample_token']:r for r in iter_records(ref.META/'sample_data.json')
             if r['sample_token'] in ids and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    ego_tokens = {p['ego_pose_token'] for p in lidar.values()}
    egos = {r['token']:r for r in iter_records(ref.META/'ego_pose.json') if r['token'] in ego_tokens}
    locations = {r['token']:r['location'] for r in iter_records(ref.META/'log.json')}
    maps = {k:read_prior(k) for k in {locations[r['log_token']] for r in requests.values()}}
    index_hits, contains, body_fits, transitions = [],[],[],[]
    for scene,r in sorted(requests.items()):
        loc = locations[r['log_token']]
        prior = maps[loc]
        history = defaultdict(list)
        for group in r['groups']:
            pose = egos[lidar[group['sample_token']]['ego_pose_token']]
            state = VehicleState(*pose['translation'][:2],ref.yaw(pose))
            point = Point(state.x,state.y)
            known = dict(scene=scene, frame_idx=group['frame_idx'], sample_token=group['sample_token'],
                         location=loc)
            near = prior.parking_index.query(point, predicate='dwithin', distance=30.)
            if len(near):
                index_hits.append(known)
            for i in prior.parking_index.query(point, predicate='covered_by'):
                tok, area = prior.parking[i]
                contains.append(dict(known,carpark_token=tok))
                if area.covers(footprint_polygon(state)):
                    body_fits.append(dict(known,carpark_token=tok))
                    history[tok].append(group['frame_idx'])
        for tok, at in history.items():
            if min(at)>0:
                transitions.append(dict(scene=scene,location=loc,carpark_token=tok,covered_frames=at))
    dump(args.output,dict(checks='static polygons, no entry/availability/permissions inferred',
                          official_polygons={k:len(v.parking) for k,v in maps.items()}, total_keyframes=len(ids),
                          near_30m=len(index_hits), rear_axle_inside=len(contains), entire_car_inside=len(body_fits),
                          rear_axle_details=contains, full_body_details=body_fits, recorded_entry_candidates=transitions))
    print(len(ids),len(index_hits),len(contains),len(body_fits),len(transitions),flush=True)


if __name__=='__main__':
    main()

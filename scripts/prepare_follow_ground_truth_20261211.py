"""Independently freeze feasible follow requests from official geometry."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import shutil
from time import monotonic
from unittest.mock import patch
import math

import numpy as np

from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.strtree import STRtree

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import dump, jsonl, sha
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from conceptgraph.nuscenes.expansion_benchmark import iter_records

RUN = 'follow_qwen3_directed_20261211_v1'
SOURCE = 'nuscenes_selected99_single8_local_v1'
DATA = ROOT / 'dataset/processed' / RUN
FRAMES = (5, 10, 15, 20, 25, 30)
INSTRUCTIONS = (
    '跟随本车道最近的前车。',
    '沿当前车道跟着前方最近的车辆。',
    '请跟随同车道前方最近的车辆。',
)
META = ref.META
SOURCE_DATA = ROOT / 'dataset/processed' / SOURCE


def load(path):
    return json.loads(path.read_text())


def request(scene):
    path = Path(scene['request'])
    assert sha(path) == scene['request_sha256']
    with gzip.open(path, 'rt') as stream:
        return json.loads(next(stream))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--expanded', action='store_true')
    cli.add_argument('--reuse-witnesses',type=Path)
    args = cli.parse_args()
    data = ROOT/'dataset/processed'/'follow_qwen3_full_kinematic_20261211_v2' if args.expanded else DATA
    indices = tuple(range(1,34)) if args.expanded else FRAMES
    started = monotonic()
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3
    scenes_path = experiment_directory('nuscenes', 'validation', 'selected69_range50_20261210_v1') / 'protocol.json'
    manifest_path = SOURCE_DATA / 'manifest.json'
    scene_ids = set(load(scenes_path)['kept_scenes'])
    manifest = {s['scene']: s for s in load(manifest_path)['scenes'] if s['scene'] in scene_ids}
    assert len(manifest) == 69
    data.mkdir(exist_ok=False)
    protocol = dict(scene_count=len(manifest), frames=indices, seed=17, instructions=INSTRUCTIONS,
        selection='existing GT nearest visible directed front vehicle and full recorded 3s geometry-time witness; all sampled frames and independent rejection reasons retained',
        candidate_frames='fixed keyframe indices, no predictions read', output_max_bytes=256*1024**2,
        geometry_budget_seconds=900, exact_existing_positive_witnesses=str(args.reuse_witnesses or ''), policy=ref.POLICY, scene_list_sha256=sha(scenes_path),
        source_manifest_sha256=sha(manifest_path), source_sha256=sha(Path(__file__)))
    dump(data/'protocol.json', protocol)
    requests = {s: request(row) for s,row in manifest.items()}
    samples = {g['sample_token'] for r in requests.values() for g in r['groups']}
    lidar = {r['sample_token']:r for r in iter_records(META/'sample_data.json')
             if r['sample_token'] in samples and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    camera_tokens = {r['sensors'][g['views'][c]['camera']]['ego_pose_token']
                     for r in requests.values() for g in r['groups'] if g['frame_idx'] in indices
                     for c in ref.POLICY['visible_front_channels']}
    ego_tokens = {r['ego_pose_token'] for r in lidar.values()} | camera_tokens
    poses = {r['token']:r for r in iter_records(META/'ego_pose.json') if r['token'] in ego_tokens}
    assert samples == set(lidar) and ego_tokens == set(poses)
    labels = defaultdict(list)
    for r in iter_records(META/'sample_annotation.json'):
        if r['sample_token'] in samples:
            labels[r['sample_token']].append(r)
    calibrations = {r['token']:r for r in iter_records(META/'calibrated_sensor.json')}
    categories = {r['token']:r['name'] for r in iter_records(META/'category.json')}
    instances = {r['token']:categories[r['category_token']] for r in iter_records(META/'instance.json')}
    locations = {r['token']:r['location'] for r in iter_records(META/'log.json')}
    priors = {loc: ref.load_reference_prior(loc) for loc in {locations[r['log_token']] for r in requests.values()}}
    lane_indices = {}
    for prior in priors.values():
        polygons = [Polygon(lane['polygon']) for lane in prior['lanes']]
        lines = [LineString(np.asarray(lane['centerline'])[:,:2]) for lane in prior['lanes']]
        lane_indices[id(prior)] = STRtree(polygons), lines

    def indexed_lane_at(xy, heading, prior):
        p=Point(xy)
        tree,lines=lane_indices[id(prior)]
        matches=[]
        for idx in tree.query(p,predicate='covered_by'):
            line=lines[idx]
            lane=prior['lanes'][idx]
            arc=line.project(p)
            a,b=line.interpolate(max(0.,arc-.25)),line.interpolate(min(line.length,arc+.25))
            tangent=math.atan2(b.y-a.y,b.x-a.x)
            if abs(ref.angle_difference(heading,tangent))<=math.radians(ref.POLICY['maximum_heading_difference_deg']):
                matches.append((line.distance(p),lane['token'],lane))
        return min(matches,key=lambda x:x[:2])[2] if matches else None

    print('官方真值与地图已载入', len(samples), flush=True)
    all_rows, methods = [], []
    evaluation = data/'evaluation_only'
    evaluation.mkdir()
    for name, r in sorted(requests.items()):
        assert monotonic()-started < protocol['geometry_budget_seconds']
        location = locations[r['log_token']]
        prior = priors[location]
        groups = {g['frame_idx']:g for g in r['groups']}
        frames = {}
        for index, group in groups.items():
            token = group['sample_token']
            row = lidar[token]
            frames[index] = dict(sample_token=token, lidar=row, timestamp_s=row['timestamp']/1e6,
                  ego_pose=poses[row['ego_pose_token']], objects=labels[token])
        for i in indices:
            if i not in groups:
                continue
            first = frames[i]
            view = {}
            for channel in ref.POLICY['visible_front_channels']:
                sensor = r['sensors'][groups[i]['views'][channel]['camera']]
                pose = poses[sensor['ego_pose_token']]
                cal = calibrations[sensor['calibrated_sensor_token']]
                view[channel] = dict(camera_pose=ref.transform(pose)@ref.transform(cal), intrinsic=cal['camera_intrinsic'],
                                     width=sensor['width'], height=sensor['height'])
            initial = ref.transform(first['ego_pose'])
            yaw = ref.yaw(first['ego_pose'])
            with patch.object(ref,'lane_at',indexed_lane_at):
                target, route, reason = ref.choose_target(first['objects'], initial[:2,3], yaw, dict(views=view), prior, instances)
            task_id = f'{name}:f{i}:follow-nearest-same-route-v2'
            item = dict(task_id=task_id, scene=name, log_token=r['log_token'], issue_frame_idx=i,
                        map_location=location, sample_token=first['sample_token'], reason=reason,
                        new_geometry_time_conditional_eligible=False, method_scores_used=False)
            if target:
                item['target_instance_token'] = target['instance_token']
                window = []
                for j in range(i, max(groups)+1):
                    window.append(frames[j])
                    if frames[j]['timestamp_s']-first['timestamp_s'] >= ref.POLICY['horizon_s']:
                        break
                previous = args.reuse_witnesses/'evaluation_only'/f'{name}_f{i}.json' if args.reuse_witnesses else None
                if previous is not None and previous.is_file():
                    existing=load(previous)
                    assert existing['task_id']==task_id and existing['initial_official_annotation']==target
                    assert existing['independent_audit']['passed']
                    audit,states,future=(existing[k] for k in ('independent_audit','reference_states','future_official_anchors'))
                else:
                    audit, states, future = ref.verify_witness(window, initial, target, route, prior, ref.VehicleSpec())
                item['reason'] = 'passed' if audit['passed'] else '+'.join(audit['failures'])
                if audit['passed']:
                    witness = dict(task_id=task_id, initial_official_annotation=target,
                       allowed_successor_routes=[dict(tokens=x['tokens'],line_xy=list(x['line'].coords),
                           polygon_geojson=mapping(x['polygon'])) for x in route['continuations']],
                       reference_states=states, future_official_anchors=future, independent_audit=audit)
                    path = evaluation/f'{name}_f{i}.json'
                    dump(path, witness)
                    item.update(new_geometry_time_conditional_eligible=True, witness=dict(path=str(path)))
                    methods.append(dict(task_id=task_id, scene=name, log_token=r['log_token'], issue_frame_idx=i,
                          issue_time_s=first['timestamp_s'], map_location=location, sample_token=first['sample_token'],
                          instruction=INSTRUCTIONS[indices.index(i)%len(INSTRUCTIONS)],
                          initial_rear_axle_world_pose=initial.tolist(), initial_yaw_rad=yaw))
            all_rows.append(item)
        if args.expanded and len(all_rows)%198==0:
            print('GT_FREEZE',len(all_rows),len(methods),round(monotonic()-started,1),flush=True)
    jsonl(evaluation/'all_candidate_labels.jsonl', all_rows)
    jsonl(data/'eligible_method_tasks.jsonl', methods)
    summary = dict(candidates=len(all_rows), target_available=sum('target_instance_token' in row for row in all_rows),
        admitted=len(methods), scenes=len({m['scene'] for m in methods}), logs=len({m['log_token'] for m in methods}),
        reasons=Counter(row['reason'] for row in all_rows), elapsed_s=monotonic()-started)
    assert sum(p.stat().st_size for p in data.rglob('*') if p.is_file()) < protocol['output_max_bytes']
    dump(data/'freeze_summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()

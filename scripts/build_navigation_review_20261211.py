"""Build the offline nuScenes review package from the frozen run outputs."""
from collections import defaultdict, Counter
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

from conceptgraph.completion.navsemantic_tasks_20261124 import yaw as annotation_yaw
from conceptgraph.completion.reference_regions import load_reference_prior
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from conceptgraph.project_paths import PROJECT_ROOT as ROOT, experiment_directory
from scripts.prepare_follow_ground_truth_20261211 import META, SOURCE_DATA, request
from scripts.run_follow_graph_20261211 import SOURCE_RUN, compressed_rows

LANE = 'lane_smooth_batch_20261211_v2'
STRAIGHT = 'lane_straight_natural_20261211_v1'
FOLLOW = 'follow_qwen3_continuous_20261211_full294_v1'
PARKING = ('parking_candidate_review_20261211_release_v1',)
PARKING_CURRENT_FIGURES = 'parking_candidate_review_20261211_release_v1'
OUT = 'navigation_review_portal_20261211_v2'
ART = Path(__file__).with_name('navigation_review')
ACTIONS = {
    'straight': '沿当前车道直行', 'follow': '沿当前车道跟随前车',
    'turn_left': '路口左转', 'turn_right': '路口右转',
    'pedestrian_curb': '在前方行人附近路边停靠',
    'behind_vehicle': '停在右前方车辆后方', 'vehicle_behind': '停在右前方车辆后方',
    'between_vehicles': '驶入并排车辆之间的空位',
}


def run(name):
    return experiment_directory('nuscenes', 'validation', name)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def csv_index(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    index = {row['task_id']: row for row in rows}
    assert len(rows) == len(index)
    return index


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def write_asset(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode() if isinstance(content, str) else content
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def put(build, run_name, action, record, row, group):
    task_id = record['task_id']
    input_source = record.get('input_source')
    if group == 'pending':
        assert input_source in ('graph_first_feasible', 'graph_candidate_pool', 'official_geometry_assisted')
        assert (input_source == 'official_geometry_assisted') == (record['uses_current_s2_6'] is False)
        if input_source == 'graph_candidate_pool':
            assert record['audit_selected_from_predicted_alternatives'] and record['predicted_feasible_rank'] >= 1
    variant = 'official' if input_source == 'official_geometry_assisted' else 'graph'
    review_id = f'{task_id}::{variant}'
    if group == 'automated':
        states = record.get('final_states') or record['states']
        segments = [{'gear':1, 'poses':[[s['x'], s['y'], s['yaw_rad']] for s in states]}]
    else:
        segments = [{'gear':s['gear'], 'poses':s['poses']} for s in record['segments']]
    length = record.get('length_m') or float(row['trajectory_length_m'])
    if variant == 'official' and f'{task_id}::graph' in build:
        return
    if variant != 'official':
        build.pop(f'{task_id}::official', None)
    build[review_id] = dict(
        review_id=review_id, task_id=task_id, scene=record['scene'], frame_idx=int(record['frame_idx']),
        sample_token=record['sample_token'], map_location=record['map_location'],
        instruction=record['instruction'], action=action, action_label=ACTIONS.get(action, action),
        group=group, run=run_name, input_source=input_source, length_m=length,
        predicted_feasible_rank=record.get('predicted_feasible_rank'),
        duration_s=float(row['duration_s']) if row.get('duration_s') else None,
        segments=segments, issue_time_s=record['issue_time_s'], evidence=record,
        reverse=bool(record.get('contains_reverse')), goal_on_lane=record.get('goal_center_on_lane'),
    )


def collected_cases(parking_specs):
    lanes = csv_index(run(LANE)/'success_cases.csv')
    build = {}
    jobs = [
        (STRAIGHT, 'review_trajectories.jsonl', csv_index(run(STRAIGHT)/'review_cases.csv'), 'straight'),
        (FOLLOW, 'success_cases.jsonl', csv_index(run(FOLLOW)/'success_cases.csv'), 'follow'),
        (LANE, 'successful_trajectories.jsonl', {key: row for key, row in lanes.items()
                                              if row['task_type'] in ('turn_left', 'turn_right')}, None),
    ]
    follow_dir = run(FOLLOW)
    follow_inputs = {r['task_id']: r for r in read_jsonl(follow_dir/'directed/audit_replay_inputs/method_inputs.jsonl')}
    follow_decisions = {r['task_id']: r for r in read_jsonl(follow_dir/'directed_inference.jsonl')}
    for name, filename, listed, action in jobs:
        imported = set()
        for record in read_jsonl(run(name)/filename):
            key = record['task_id']
            if key not in listed:
                continue
            row = listed[key]
            if action == 'follow':
                assert record['joint_success']
                ref = follow_inputs[key]
                decision = follow_decisions[key]
                record.update({k:ref[k] for k in ('sample_token','map_location','instruction','issue_time_s')})
                record.update({k:decision[k] for k in ('selected_lane_tokens','selected_node_id')})
            else:
                assert record['final_audit']['passed'] and record['continuous_curve']['continuous_curvature']
            put(build, name, action or record['task_type'], record, row, 'automated')
            imported.add(key)
        assert imported == listed.keys(), name
    # Later versions of the same case replace that case's preview, using the same review key.
    for name in parking_specs:
        for record in read_jsonl(run(name)/'pending_cases.jsonl'):
            assert record['status'] == 'pending_human_review' and record['static_object_audit']
            put(build, name, record['task_type'], record, {}, 'pending')
    return list(build.values())


def matching_images(cases):
    def current_preview(meta, name, case):
        return (name == PARKING_CURRENT_FIGURES and case['group'] == 'pending') or (
            meta.get('current_observation_only') and meta.get('recorded_ego_future_drawn') is False
        )

    by_key = {(c['run'],c['task_id']):c for c in cases}
    for name in {c['run'] for c in cases}:
        for evidence in sorted(run(name).glob('*scene_full_graph.json')):
            meta = read_json(evidence)
            c = by_key.get((name,meta['task_id']))
            if c and current_preview(meta, name, c):
                c['figure_source'] = evidence.with_suffix('.png')
        for c in cases:
            if c['run'] != name or c['group'] != 'pending':
                continue
            preview = run(name)/f"{c['action']}_{c['scene']}_{c['frame_idx']:02d}.png"
            if preview.is_file():
                meta = read_json(preview.with_suffix('.json'))
                assert meta['task_id'] == c['task_id']
                if current_preview(meta, name, c):
                    c['figure_source'] = preview
        index = run(name)/'previews.json'
        if index.is_file():
            for row in read_json(index):
                c = by_key.get((name,row['task_id']))
                if c:
                    path = Path(row['image'])
                    source = path if path.is_absolute() else ROOT / path
                    if source.is_file():
                        meta = read_json(source.with_suffix('.json'))
                        assert meta['task_id'] == c['task_id']
                        if current_preview(meta, name, c):
                            c['figure_source'] = source


def historical_ego(needed, cache_path):
    """Read only recorded ego poses from the review window."""
    cached = read_json(cache_path) if cache_path.is_file() else {}
    query = sorted(needed)
    if cached.get('query') == query:
        return cached['data']
    lidar = {r['sample_token']: r for r in iter_records(META/'sample_data.json')
             if r['sample_token'] in needed and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']}
    assert set(lidar) == set(needed)
    pose_keys = {r['ego_pose_token'] for r in lidar.values()}
    poses = {r['token']: r['translation'][:2] for r in iter_records(META/'ego_pose.json')
             if r['token'] in pose_keys}
    data = {token: [r['timestamp']/1e6, poses[r['ego_pose_token']]]
            for token,r in lidar.items()}
    write_asset(cache_path, encode({'query':query,'data':data}))
    return data


def current_observation_nodes(frame, graph):
    keyset = {r['key'] for r in graph['raw_observations']
              if (r['scene'], r['frame_idx']) == (frame['scene'], frame['frame_idx']) and r['current_points'] > 0}
    nodes = [n for n in graph['nodes'] if keyset.intersection(n['measurement']['observation_keys'])]
    assert {n['node_id'] for n in nodes} == {
        n['node_id'] for n in graph['nodes'] if n['motion_time']['current_update']
    }, (frame['scene'], frame['frame_idx'])
    return nodes


def current_references(case, nodes, local):
    raw = case['evidence']
    if case['action'] == 'follow':
        items = [(raw['selected_node_id'], '前车', None)]
    else:
        items = [(r.get('node_id'), f'参照物 {i+1}', r.get('official_annotation'))
                 for i, r in enumerate(raw.get('references', ()))]
    by_id = {n['node_id']: n for n in nodes}
    result = []
    for key, role, box3d in items:
        if key not in by_id:
            continue
        node = by_id[key]
        center = local(node['center_world_m'])
        frame = []
        if box3d and box3d['sample_token'] == case['sample_token']:
            x, y = box3d['translation'][:2]
            w, l = box3d['size'][:2]
            heading = annotation_yaw(box3d)
            u, v = math.cos(heading), math.sin(heading)
            frame = [local([x+u*a-v*b, y+v*a+u*b]) for a,b in
                     ((-l/2,-w/2),(l/2,-w/2),(l/2,w/2),(-l/2,w/2))]
            center = local([x,y])
        elif node['extent_world_aabb_m']:
            x, y = node['center_world_m'][:2]
            dx, dy = [d/2 for d in node['extent_world_aabb_m'][:2]]
            frame = [local([x+a,y+b]) for a,b in ((-dx,-dy),(dx,-dy),(dx,dy),(-dx,dy))]
        result.append(dict(node_id=key, role=role, center=center, footprint=frame))
    return result


def camera_images(group, sensors, frame, raw_dir, cache, out):
    pictures = []
    for view in ('CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_RIGHT','CAM_BACK_LEFT'):
        token = group['views'][view]['camera']
        name = f'{token}.webp'
        if token not in cache:
            filename = sensors[token]['filename']
            path = out/'camera'/name
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                expected = frame['views'][view]['rgb_sha256']
                source = next(p for p in raw_dir.glob(f'archive*/{filename}')
                              if hashlib.sha256(p.read_bytes()).hexdigest() == expected)
                with Image.open(source) as image:
                    image.thumbnail((640,360), Image.Resampling.LANCZOS)
                    image.save(path, 'WEBP', quality=77)
            cache[token] = f'camera/{name}'
        pictures.append([view,cache[token]])
    return pictures


def case_asset(case, frame, tracks, map_index, pictures):
    states = case['segments']
    start = states[0]['poses'][0]
    sin,cos = math.sin(start[2]),math.cos(start[2])

    def local(pos):
        x,y = pos[0]-start[0], pos[1]-start[1]
        return [round(sin*x-cos*y,3),round(cos*x+sin*y,3)]

    raw = case['evidence']
    route = [p[:2] for s in states for p in s['poses']]
    distance = sum(np.linalg.norm(np.diff(np.asarray(s['poses'])[:,:2],axis=0),axis=1).sum()
                   for s in states)
    assert math.isclose(distance, case['length_m'], abs_tol=.35), (case['task_id'], distance, case['length_m'])
    graph = frame['methods']['S2_6']
    assert {str(n['node_id']) for n in graph['nodes']} == {str(n['node_id']) for n in graph['predictions']}
    raw_nodes = current_observation_nodes(frame, graph)
    nodes = [[str(n['node_id']),n['category'],*local(n['center_world_m'])] for n in raw_nodes]
    bounds = np.asarray([*route, *(n['center_world_m'][:2] for n in raw_nodes)])
    window = box(*(bounds.min(axis=0)-5), *(bounds.max(axis=0)+5))
    index, records = map_index
    lane_tokens = set((raw.get('goal') or {}).get('lane_tokens', raw.get('selected_lane_tokens') or ()))
    lines = []
    for i in index.query(window,predicate='intersects'):
        token,line = records[int(i)]
        geom = line.intersection(window)
        parts = [geom] if geom.geom_type == 'LineString' else [
            g for g in getattr(geom, 'geoms', ()) if g.geom_type == 'LineString']
        for part in parts:
            pts = list(part.simplify(.08).coords)
            if len(pts) > 1 and part.length > .2:
                if line.project(part.interpolate(0)) > line.project(part.interpolate(part.length)):
                    pts.reverse()
                lines.append([token in lane_tokens, [local(p) for p in pts]])
    recorded_ego = []
    for token in case['relatives']:
        t, ego = tracks[token]
        relative_s = round(t-case['issue_time_s'],3)
        if not -3.10 <= relative_s < 0:
            continue
        recorded_ego.append([relative_s, *local(ego)])
    return dict(
        nodes=nodes, lanes=lines, path=[[s['gear'],[local(p) for p in s['poses']]] for s in states],
        end_heading_relative_rad=(states[-1]['poses'][-1][2]-start[2]+math.pi)%(2*math.pi)-math.pi,
        recorded_ego=recorded_ego, references=current_references(case, raw_nodes, local), images=pictures,
        current_observation_only=True, fused_nodes_count=len(graph['nodes']),
        local_axes='x: initial ego right; y: initial ego forward',
    )


def prepare(out, parking_specs):
    cases = collected_cases(parking_specs)
    matching_images(cases)
    by_scene = defaultdict(list)
    for case in cases:
        by_scene[case['scene']].append(case)
    manifest = {s['scene']: s for s in read_json(SOURCE_DATA/'manifest.json')['scenes']}
    requests = {scene: request(manifest[scene]) for scene in sorted(by_scene)}
    needed = set()
    for scene, group in by_scene.items():
        for c in group:
            c['relatives'] = [g['sample_token'] for g in requests[scene]['groups']
                              if -3.20 <= g['official_sample_timestamp_us']/1e6-c['issue_time_s'] < .10]
            needed.update(c['relatives'])
    print('Prepare recorded poses:',len(needed),flush=True)
    tracks = historical_ego(needed, out/'cache/historical_ego.json')
    map_geometry = {}
    image_cache = {}
    data = []
    raw_dir = SOURCE_DATA.parents[1]/'raw/nuscenes_selected99_single8_local_v1'
    for scene in sorted(by_scene):
        req = requests[scene]
        source_dir = SOURCE_RUN/scene
        path = next(p for p in (source_dir/'frames.jsonl.xz',source_dir/'frames.jsonl.gz') if p.is_file())
        selected = {case['sample_token'] for case in by_scene[scene]}
        frames = {f['sample_token']:f for f in compressed_rows(path) if f['sample_token'] in selected}
        for c in by_scene[scene]:
            frame = frames[c['sample_token']]
            assert not frame['GT_in_method'] and frame['frame_idx']==c['frame_idx']
            group = req['groups'][c['frame_idx']]
            assert group['sample_token'] == c['sample_token']
            pictures = camera_images(group,req['sensors'],frame,raw_dir,image_cache,out)
            loc = c['map_location']
            if loc not in map_geometry:
                rec = [(l['token'], LineString(np.asarray(l['centerline'])[:,:2]))
                       for l in load_reference_prior(loc)['lanes']]
                map_geometry[loc]=(STRtree([l[1] for l in rec]),rec)
            asset = case_asset(c,frame,tracks,map_geometry[loc],pictures)
            name = c['review_id'].replace('::','__').replace(':','_')
            c['asset'] = f'cases/{name}.js'
            c['evidence_path'] = f'evidence/{name}.json'
            write_asset(out/c['asset'],'window.receiveCase('+encode(c['review_id'])+','+encode(asset)+');\n')
            write_asset(out/c['evidence_path'], encode({
                'run': c['run'], 'result_record': c['evidence'], 'visualization': asset,
                'raw_frame_path': str(path), 'case_id': c['review_id'],
            }))
            if c.get('figure_source'):
                source = c['figure_source']
                c['figure'] = f'figures/{name}.png'
                write_asset(out/c['figure'],source.read_bytes())
                if source.with_suffix('.pdf').is_file():
                    c['figure_pdf'] = f'figures/{name}.pdf'
                    write_asset(out/c['figure_pdf'],source.with_suffix('.pdf').read_bytes())
            data.append({k:v for k,v in c.items() if k not in ('segments','evidence','figure_source','relatives')})
        print(scene,len(by_scene[scene]),flush=True)
    data.sort(key=lambda c:(c['group'] != 'pending', c['action'], c['scene'],c['frame_idx'],c['review_id']))
    write_asset(out/'manifest.js','window.REVIEW_CASES='+encode(data)+';\n')
    write_asset(out/'cases.json',encode(data))
    for filename in ('index.html','review.js','使用说明.md'):
        write_asset(out/filename,(ART/filename).read_bytes())
    launch = ('#!/usr/bin/env bash\ncd "$(dirname "$0")"\n'
              'exec /home/lzc/.cg1003/bin/python3.10 -m http.server --bind 127.0.0.1 8765\n')
    write_asset(out/'打开审核入口.sh',launch)
    (out/'打开审核入口.sh').chmod(0o755)
    print(out, dict(Counter(c['action'] for c in data)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-run',default=OUT)
    parser.add_argument('--parking-run',action='append',default=None,
                        help='A run with pending_cases.jsonl (repeat to combine batches).')
    args = parser.parse_args()
    out = run(args.output_run)
    out.mkdir(parents=True,exist_ok=True)
    prepare(out,args.parking_run or PARKING)


if __name__=='__main__':
    main()

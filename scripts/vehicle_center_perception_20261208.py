"""Run a sensor-to-map comparison of visible-face measurement correction."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import fcntl
import gzip
import inspect
import json
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from conceptgraph.completion import nuscenes_selected99_local as selected
from conceptgraph.completion import nuscenes_single8_local as runtime
from conceptgraph.completion.nuscenes_full_20261125_run import CHANNELS, CLASSES, FullS2, gpu_scene, sensor_transform
from conceptgraph.completion.nuscenes_vehicle_center_perception import VehicleCenterS2Mapper, export_corrected_centers
from conceptgraph.completion.quality import identity_metrics, object_frame_metrics
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scenegraph import node_motion_unified_20261125, vehicle_center
from conceptgraph.slam.multiview_20261123_fusion import in_view
from conceptgraph.slam.streamlined_mapping import MappingFrame
from scripts.multiview_20261123_prepare_inputs import projection
from scripts.vehicle_center_geometry_20261208 import rows
from scripts.vehicle_center_navigation_20261208 import dump
from scripts.vehicle_center_replay_20261203 import read_json, sha


ARMS = ('baseline', 'compensated')
SCENE_COUNT = 4
SECONDS_BUDGET = 900


def input_frames(group, request, temp, geometry, detections, receipts):
    poses, calibrations = geometry['poses'], geometry['calibrations']
    stamp = group['reference_timestamp_us'] / 1e6
    frames, views, contexts, projections, origins = [], {}, {}, {}, {}
    for camera in CHANNELS:
        view = group['views'][camera]
        camera_token, lidar_token = view['camera'], view['lidar']
        sensor = request['sensors'][camera_token]
        pose = sensor_transform(sensor, poses, calibrations)
        intrinsics = np.asarray(calibrations[sensor['calibrated_sensor_token']]['camera_intrinsic'])
        width, height = sensor['width'], sensor['height']
        path = temp / sensor['filename']
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        with gzip.open(detections[camera_token]['path'], 'rb') as stream:
            boxes = pickle.load(stream)
        if lidar_token is None:
            depth = np.zeros((height, width), np.uint16)
            pixels = dict(pixel_y=np.empty(0, int), pixel_x=np.empty(0, int), point_index=np.empty(0, int),
                          depth_m=np.empty(0, np.float32))
        else:
            lidar = request['sensors'][lidar_token]
            world = sensor_transform(lidar, poses, calibrations)
            points = np.fromfile(temp / lidar['filename'], np.float32).reshape(-1, 5)
            depth, pixels = projection(points, np.linalg.inv(pose) @ world, intrinsics, height, width)
            origins[lidar_token] = world[:2, 3]
        pixels['lidar_token'] = lidar_token
        projections[camera] = pixels
        contexts[camera] = dict(camera_token=camera_token, lidar_token=lidar_token,
                                rgb_sha256=receipts[camera_token]['sha256'],
                                lidar_sha256=receipts.get(lidar_token, {}).get('sha256'))
        views[camera] = dict(camera_pose=pose, intrinsic=intrinsics, width=width, height=height, lidar_token=lidar_token,
                             camera_timestamp_s=sensor['timestamp_us'] / 1e6)
        frames.append((camera, MappingFrame(group['frame_idx'], rgb, depth.astype(float) / 1000.,
                                            intrinsics, pose, boxes, str(path), timestamp_s=stamp)))
    return frames, views, contexts, projections, origins


def compare(predictions, truth, views):
    front = views['CAM_FRONT']
    origin = front['camera_pose'][:2, 3]
    near = lambda obj: np.linalg.norm(np.asarray(obj['center'][:2]) - origin) <= 20.0
    output = {}
    for scope in ('full_distance', 'near20'):
        gt = [obj for obj in truth if scope == 'full_distance' or near(obj)]
        arms = {}
        for arm, objects in predictions.items():
            objects = [obj for obj in objects if any(in_view(obj['center'], view) for view in views.values())
                       and (scope == 'full_distance' or near(obj))]
            metrics = object_frame_metrics(objects, gt)
            matches = {m['truth_index']: (objects[m['prediction_index']]['node_id'], m['distance_m'])
                       for m in metrics['matches']}
            arms[arm] = (objects, metrics, matches)
        subjects = {'all': set(range(len(gt))), 'car': {j for j, obj in enumerate(gt) if obj['category'] == 'car'}}
        for state in ('dynamic', 'static'):
            subjects[state] = {j for j in subjects['car'] if gt[j]['attribute_motion'] == state}
        result = {}
        for name, indices in subjects.items():
            common = indices.intersection(arms['baseline'][2], arms['compensated'][2])
            result[name] = {}
            for arm, (objects, metrics, matches) in arms.items():
                matched = indices.intersection(matches)
                counts = dict(truth=len(indices), matched=len(matched), common=len(common),
                              error_sum_m=sum(matches[j][1] for j in matched),
                              common_error_sum_m=sum(matches[j][1] for j in common))
                if name in ('all', 'car'):
                    counts['predictions'] = len(objects) if name == 'all' else sum(o['category'] == 'car' for o in objects)
                if name == 'all':
                    counts['duplicate_nodes'] = metrics['duplicate_nodes']
                result[name][arm] = dict(counts=counts, pairs=[(matches[j][0], gt[j]['instance_token']) for j in sorted(matched)])
        output[scope] = result
    return output


def run_scene(scene, sensors, models, config, out, deadline, stage):
    name = scene['scene']
    request_path = Path(scene['request'])
    assert sha(request_path) == scene['request_sha256']
    request = next(rows(request_path))
    geometry_path = selected.DATA / 'geometry' / f'{name}.json'
    geometry = read_json(geometry_path)
    hist_dir = selected.RUN / name
    historic_path = runtime.frame_path(hist_dir / 'frames.jsonl.gz')
    historic_receipt = read_json(hist_dir / 'frontend_receipt.json')['detections']
    truth_path = selected.RUN / 'evaluation' / f'{name}.jsonl.gz'
    mappers = {'baseline': FullS2(OmegaConf.create(config), CLASSES)}
    if stage == 'before_tracking':
        mappers['compensated'] = VehicleCenterS2Mapper(OmegaConf.create(config), CLASSES)
    counters = defaultdict(Counter)
    identity = defaultdict(list)
    exact = Counter()
    with TemporaryDirectory(dir=out, prefix=f'{name}_') as folder:
        temp = Path(folder)
        receipts = sensors.materialize(name, temp)
        dump(out / f'{name}_inputs.json', dict(request_sha256=scene['request_sha256'], geometry_sha256=sha(geometry_path),
             evaluation_sha256=sha(truth_path), historical_frames_sha256=sha(historic_path),
             raw_inputs={key: row['sha256'] for key, row in receipts.items()}))
        frontend = gpu_scene(models, request, temp)
        for token, row in frontend['detections'].items():
            exact.update(frontend_views=1, historical_frontend_equal=int(row['prediction_sha256'] == historic_receipt[token]['prediction_sha256']))
        with gzip.open(out / f'{name}_frames.jsonl.gz', 'wt', encoding='utf-8') as stream:
            triplets = zip(request['groups'], rows(truth_path), rows(historic_path), strict=True)
            for group, truth, historic in triplets:
                if monotonic() > deadline or shutil.disk_usage(out).free < 20 * 1024**3:
                    raise RuntimeError('Pilot time or disk budget reached')
                index = group['frame_idx']
                assert group['sample_token'] == truth['sample_token'] == historic['sample_token']
                frames, views, contexts, projections, origins = input_frames(
                    group, request, temp, geometry, frontend['detections'], receipts)
                times = {camera: view['camera_timestamp_s'] for camera, view in views.items()}
                predictions = {}
                corrections = []
                for arm, mapper in mappers.items():
                    mapper.begin_evidence(name, index)
                    mapper._full_context = contexts
                    if arm == 'compensated':
                        mapper.prepare_measurements(views, origins)
                    np.random.seed(17 + index)
                    predictions[arm] = mapper.update_group(deepcopy(frames), times, projections)
                    if arm == 'compensated':
                        corrections = mapper.center_corrections
                if stage == 'after_tracking':
                    predictions['compensated'], offsets = export_corrected_centers(
                        mappers['baseline'], predictions['baseline'], views, origins, frames[0][1].timestamp_s)
                    corrections = [dict(node_id=node_id, offset_xy_m=offset.tolist()) for node_id, offset in offsets.items()]
                    for original, corrected in zip(predictions['baseline'], predictions['compensated'], strict=True):
                        assert {**corrected, 'center': original['center']} == original
                        assert original['center'][2:] == corrected['center'][2:]
                    exact['tracking_metadata_equal_frames'] += 1
                history = historic['methods']['S2_6']['predictions']
                signature = lambda objs: [(p['node_id'], p['category'], p['center']) for p in objs]
                exact.update(frames=1, historical_track_centers_equal=int(signature(history) == signature(predictions['baseline'])),
                             corrected_measurements=len(corrections))
                metrics = compare(predictions, truth['evaluation_only_official'], views)
                for scope, subjects in metrics.items():
                    for subject, arms in subjects.items():
                        for arm, record in arms.items():
                            counters[scope, subject, arm].update(record['counts'])
                            identity[scope, subject, arm].append((index, record['pairs']))
                stream.write(json.dumps(dict(frame=index, token=group['sample_token'], corrections=corrections,
                    predictions={key: signature(value) for key, value in predictions.items()}, metrics=metrics),
                    separators=(',', ':'), allow_nan=False) + '\n')
    assert exact['frames'] == scene['frames']
    metrics = defaultdict(lambda: defaultdict(dict))
    for key, counts in counters.items():
        scope, subject, arm = key
        metrics[scope][subject][arm] = dict(counts, **identity_metrics(identity[key]))
    return dict(scene=name, log=scene['log_token'], receipts=dict(exact), metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--stage', choices=('after_tracking', 'before_tracking'), default='after_tracking')
    args = parser.parse_args()
    if shutil.disk_usage(selected.RUN).free < 20 * 1024**3:
        raise OSError('Less than 20 GiB available')
    start = monotonic()
    _, candidates, plan = selected.scope()
    sensors = selected.SelectedSensors(plan)
    scenes = {}
    for item in candidates:
        if item['role']['access_role'] == 'used_validation' and sensors.ready(item['scene']):
            scenes.setdefault(item['log_token'], item)
        if len(scenes) == SCENE_COUNT:
            break
    config_path = selected.DATA / 'method_manifest.json'
    frozen = read_json(config_path)
    dependencies = [Path(__file__), Path(inspect.getfile(VehicleCenterS2Mapper)), Path(inspect.getfile(FullS2)),
                    Path(node_motion_unified_20261125.__file__), Path(vehicle_center.__file__)]
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    for path in dependencies:
        shutil.copy2(path, snapshot / path.name)
    dump(out / 'protocol.json', dict(selection='first four staged development scenes from distinct logs',
         scenes=list(scenes.values()), seed=17, threshold_m=3., budget_s=SECONDS_BUDGET,
         compensation_stage=args.stage, common_frontend=True, shared_tracking_pass=args.stage == 'after_tracking',
         sources={str(p): sha(p) for p in dependencies}, methods_manifest_sha256=sha(config_path),
         frozen_weights=frozen['weights_sha256'], storage_budget_bytes=512 * 2**20))
    print('Scenes:', [scene['scene'] for scene in scenes.values()], flush=True)
    with runtime.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = runtime.load_models()
        torch.set_num_threads(2)
        results = []
        for scene in scenes.values():
            print('Starting', scene['scene'], flush=True)
            result = run_scene(scene, sensors, models, frozen['configs']['S2'], out, start + SECONDS_BUDGET, args.stage)
            results.append(result)
            dump(out / f"{scene['scene']}_summary.json", result)
            print(result['scene'], result['receipts'], flush=True)
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for result in results:
        for scope, subjects in result['metrics'].items():
            for subject, variants in subjects.items():
                for arm, values in variants.items():
                    totals[scope][subject][arm].update({k: v for k, v in values.items() if isinstance(v, (int, float))})
    dump(out / 'summary.json', dict(compensation_stage=args.stage, scenes=len(results),
                                   frames=sum(r['receipts']['frames'] for r in results),
                                   seconds=monotonic() - start, totals=totals, scene_results=results))


if __name__ == '__main__':
    main()

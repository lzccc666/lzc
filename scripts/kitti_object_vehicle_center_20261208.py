"""Test shared car-center correction on frozen KITTI Object inputs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import pickle
import shutil
import struct
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time
from types import SimpleNamespace
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image

from conceptgraph.completion import kitti_evaluate, kitti_geometry, kitti_transfer
from conceptgraph.completion.kitti_local_all_20261125 import read, rows, sha, write
from conceptgraph.completion.kitti_single8_local import object_bindings
from conceptgraph.completion import kitti_object_vehicle_center as correction
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory, resolve_project_path
from conceptgraph.scenegraph import vehicle_center


DATA = PROJECT_ROOT / 'dataset/processed/kitti_object_all_20261125_v1'
FROZEN = experiment_directory('kitti', 'validation', 'kitti_object_all_20261125_v3')
PILOT = PROJECT_ROOT / 'dataset/processed/preparation_history/kitti_object_uniform64_001'
CACHE = PROJECT_ROOT / 'outputs/project_v2/thesis_completion_v1/mapping_evaluation/kitti_object_cpu_full_001'
LABELS = PROJECT_ROOT / 'dataset/raw/kitti_object_official_labels/data_object_label_2.zip'
ARCHIVES = {
    'rgb': ('data_object_image_2.zip', 12569945557, '"be09c488198aa792a69ccac2c82f7152-1499"'),
    'lidar': ('data_object_velodyne.zip', 28750710812, '"792097aacc2052bb0344ab15617818f0-3428"'),
    'calib': ('data_object_calib.zip', 26854811, '"381220ea3e2ed12165b28daffa183524-4"'),
}
WALL_S = 900
MAX_BYTES = 512 * 2**20
CHECKPOINT_FRAMES = 16
FETCH_WORKERS = 24


def download_member(kind, member, expected):
    name, size, etag = ARCHIVES[kind]
    start = member['header_offset']
    end = min(size - 1, start + 30 + len(member['name']) + 1024 + member['compressed_bytes'] - 1)
    request = Request(f'https://s3.eu-central-1.amazonaws.com/avg-kitti/{name}',
                      headers={'Range': f'bytes={start}-{end}', 'If-Match': etag})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=20) as response:
                assert response.status == 206 and response.headers['ETag'] == etag
                assert response.headers['Content-Range'] == f'bytes {start}-{end}/{size}'
                data = response.read(end - start + 2)
            if len(data) != end - start + 1:
                raise OSError(f'Incomplete remote ZIP range for {member["name"]}')
            break
        except OSError:
            if attempt == 3:
                raise
            sleep(attempt + 1)
    signature, _, flags, compression, *_, name_size, extra_size = struct.unpack_from('<4s5H3I2H', data)
    assert signature == b'PK\x03\x04' and not flags & 1 and compression in (0, 8)
    assert data[30:30 + name_size].decode() == member['name']
    offset = 30 + name_size + extra_size
    payload = data[offset:offset + member['compressed_bytes']]
    raw = zlib.decompress(payload, -15) if compression == 8 else payload
    assert len(raw) == member['uncompressed_bytes'] and zlib.crc32(raw) == member['CRC32']
    assert sha256(raw).hexdigest() == expected
    return raw


def fetch_frame(row, historic):
    return {kind: download_member(kind, member, historic['input_member_sha256'][kind])
            for kind, member in row['members'].items()}


def prefetch(inputs, historical, pool):
    pending = {}
    for index, row in enumerate(inputs):
        for next_index in range(index, min(index + FETCH_WORKERS, len(inputs))):
            if next_index not in pending:
                next_row = inputs[next_index]
                pending[next_index] = pool.submit(fetch_frame, next_row, historical[next_row['frame_id']])
        yield row, pending.pop(index).result()


def load_cached(row, expected):
    index = row['frame_id']
    for path, digest in row['input_sha256'].items():
        assert sha(resolve_project_path(path)) == digest
    path = CACHE / 'frames' / index / 'detections.pkl.gz'
    assert sha(path) == expected['detection_sha256']
    with gzip.open(path, 'rb') as stream:
        detection = pickle.load(stream)
    with np.load(resolve_project_path(row['projected_lidar']), allow_pickle=False) as points:
        projected = {key: points[key] for key in ('depth', 'xyz_camera0')}
    calib = kitti_geometry.calibration(resolve_project_path(row['calib']).read_text())
    return detection, projected, calib


def load_gpu(raw, rgb_file, cfg, models, classes):
    from conceptgraph.scripts.streamlined_detections import detect_rgb_file

    rgb_file.write_bytes(raw['rgb'])
    with Image.open(BytesIO(raw['rgb'])) as image:
        wh = image.size
    points = np.frombuffer(raw['lidar'], dtype='<f4').reshape(-1, 4)
    calib = kitti_geometry.calibration(raw['calib'].decode())
    depth, xyz, _ = kitti_geometry.project_lidar(points, calib, wh)
    detection, _ = detect_rgb_file(cfg, models, rgb_file, classes)
    return detection, {'depth': depth, 'xyz_camera0': xyz}, calib


def match_information(predictions, truth, method):
    gt, localized, pairs, _ = object_bindings(predictions, truth, 'car', method)
    matched = {localized[i]['prediction_index']: gt[j]['label_index'] for i, j in pairs}
    duplicates = {p['prediction_index'] for p in localized if p['prediction_index'] not in matched
                  and any(np.linalg.norm(np.asarray(p['center_camera0']) - obj['center_camera0']) <= 3 for obj in gt)}
    return matched, duplicates


def compare(index, drive, baseline, corrected, truth, shifts):
    results, diagnostics = {}, {}
    for method in kitti_transfer.METHODS:
        result = {}
        for arm, records in (('baseline', baseline), ('compensated', corrected)):
            result[arm] = [kitti_evaluate.evaluate_frame(records, truth, category, method)
                           for category in kitti_evaluate.PRIMARY + ['bicycle']]
        results[method] = result
        a, old_duplicates = match_information(baseline, truth, method)
        b, new_duplicates = match_information(corrected, truth, method)
        before = {(error['prediction_index'], error['label_index']): error['error_m']
                  for error in result['baseline'][0]['conditional_center_errors']}
        after = {(error['prediction_index'], error['label_index']): error['error_m']
                 for error in result['compensated'][0]['conditional_center_errors']}
        assert before.keys() == after.keys()
        differences = [after[key] - before[key] for key in before]
        diagnostics[method] = dict(gained=len(set(b.values()) - set(a.values())),
            lost=len(set(a.values()) - set(b.values())), duplicates_before=len(old_duplicates),
            duplicates_after=len(new_duplicates), pairs=len(before), paired_before_error_sum=sum(before.values()),
            paired_after_error_sum=sum(after.values()), better=sum(x < -1e-8 for x in differences),
            worse=sum(x > 1e-8 for x in differences), corrected=sum(item['method'] == method for item in shifts))
    return dict(frame_id=index, drive=drive, scores=results, diagnostics=diagnostics, shifts=shifts)


def checkpoint(result, start, batch):
    path = result / 'checkpoints' / f'{start:06d}.jsonl.gz'
    temporary = path.with_suffix('.partial')
    with gzip.open(temporary, 'wt', compresslevel=5) as stream:
        for record in batch:
            stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(path)


def checkpoint_records(result):
    count = 0
    for path in sorted((result / 'checkpoints').glob('*.jsonl.gz')):
        if path.name != f'{count:06d}.jsonl.gz':
            raise ValueError(f'Non-contiguous checkpoint: {path}')
        for record in rows(path):
            count += 1
            yield record


def run(args):
    start = monotonic()
    if shutil.disk_usage(PROJECT_ROOT).free < 20 * 2**30:
        raise OSError('Available disk below 20 GiB')
    result = experiment_directory('kitti', 'validation', args.run_id, create=not args.resume)
    run_lock = (result / '.run.lock').open('a+')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (result / 'summary.json').exists():
        raise ValueError(f'Experiment already complete: {result}')
    manifest = read(DATA / 'manifest.json')
    historical_summary = read(FROZEN / 'inference_summary.json')
    historical_path = FROZEN / 'inference_frames.jsonl.gz'
    assert sha(historical_path) == historical_summary['inference_frames_sha256']
    assert sha(DATA / 'method_frames.jsonl') == manifest['input_index_sha256']
    historic_inputs = list(rows(DATA / 'method_frames.jsonl'))
    assert len(historic_inputs) == 7481
    historical = {entry['frame_id']: entry for entry in rows(historical_path)}
    if args.mode == 'cached':
        inputs = read(PILOT / 'agent_manifest.json')['frames']
        expected = {row['frame_id']: row for row in read(CACHE / 'summary.json')['frames']}
        assert len(inputs) == len(expected) == 64
    else:
        indices = np.linspace(0, len(historic_inputs) - 1, args.frames).round().astype(int)
        assert len(set(indices)) == args.frames
        inputs = [historic_inputs[index] for index in indices]
    source_snapshot = result / 'source_snapshot'
    sources = (Path(__file__), Path(correction.__file__), Path(vehicle_center.__file__), Path(kitti_transfer.__file__),
               Path(kitti_geometry.__file__), Path(kitti_evaluate.__file__))
    models_hash = None
    if args.mode == 'gpu':
        models_hash = {}
        for path, digest in manifest['model_sha256'].items():
            local = PROJECT_ROOT / 'checkpoint' / path.split('/checkpoint/', 1)[1]
            assert sha(local) == digest, local
            models_hash[str(local)] = digest
    fields = dict(mode=args.mode, frame_ids=[row['frame_id'] for row in inputs], budget_s=args.wall_s,
        storage_budget_bytes=MAX_BYTES, original_metric='original classes, ignore regions and camera0 XYZ distance <=3m',
        corrected_plane='camera0 XZ from real LiDAR origin; y, labels and 2D detections preserved', seed=17,
        source_hashes={str(p): sha(p) for p in sources}, historic_manifest_sha256=sha(DATA/'manifest.json'),
        historical_predictions_sha256=historical_summary['inference_frames_sha256'], label_archive_sha256=sha(LABELS),
        cached_summary_sha256=sha(CACHE / 'summary.json') if args.mode == 'cached' else None,
        archives={kind: list(spec) for kind, spec in ARCHIVES.items()} if args.mode == 'gpu' else None, model_sha256=models_hash, gt_in_inference=False)
    protocol_path = result / 'protocol.json'
    if args.resume:
        frozen = read(protocol_path)
        if frozen != fields | {'budget_s': frozen['budget_s']}:
            raise ValueError('Configuration or source changed since the first attempt')
    else:
        source_snapshot.mkdir()
        for path in sources:
            shutil.copy2(path, source_snapshot / path.name)
        (result / 'checkpoints').mkdir()
        write(protocol_path, fields)
    completed = [record['frame_id'] for record in checkpoint_records(result)]
    if completed != fields['frame_ids'][:len(completed)]:
        raise ValueError('Checkpoint frames differ from the planned input order')
    offset = len(completed)
    used_bytes = sum(path.stat().st_size for path in (result / 'checkpoints').glob('*.jsonl.gz'))
    print(f'{offset}/{len(inputs)} frames recovered', flush=True)
    with ZipFile(LABELS) as archive, TemporaryDirectory() as temporary, \
            ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        if args.mode == 'gpu':
            import torch
            from conceptgraph.scripts.streamlined_detections import load_detection_models

            cfg = SimpleNamespace(device='cuda:0')
            lease = (PROJECT_ROOT / 'outputs/reports/nuscenes_single8_local_v1/local_cuda.lock').open('a+')
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(1)
            torch.manual_seed(17)
            np.random.seed(17)
            models = load_detection_models(cfg)
            for model in models[:2]:
                model.to('cuda:0')
                model.overrides['device'] = 'cuda:0'
            input_iterator = prefetch(inputs[offset:], historical, pool)
        else:
            lease = None
            input_iterator = ((row, None) for row in inputs[offset:])
        batch = []
        for count, (row, source) in enumerate(input_iterator, offset + 1):
            if monotonic() - start >= args.wall_s or used_bytes >= MAX_BYTES or shutil.disk_usage(result).free < 20 * 2**30:
                raise TimeoutError('KITTI Object reached experiment time or disk budget')
            index = row['frame_id']
            old = historical[index]
            gpu_sec = 0.0
            if source is None:
                detection, projected, calib = load_cached(row, expected[index])
                input_receipt = row['input_sha256'] | {'detection_sha256': expected[index]['detection_sha256']}
            else:
                tick = monotonic()
                np.random.seed(17 + int(index))
                detection, projected, calib = load_gpu(source, Path(temporary) / 'current_rgb.png', cfg, models, manifest['classes'])
                torch.cuda.synchronize()
                gpu_sec = monotonic() - tick
                input_receipt = old['input_member_sha256']
            predictions, compensated, shifts = correction.corrected_observations(detection, projected, calib)
            normalized = [{k: v for k, v in pred.items() if k not in ('packed_mask_sha256', 'mask_shape')}
                          for pred in old['predictions']]
            if source is None:
                observation = resolve_project_path(expected[index]['observation'])
                assert sha(observation) == expected[index]['observation_sha256']
                assert predictions == read(observation)['predictions'], index
            masks = [sha256(np.packbits(mask.astype(bool)).tobytes()).hexdigest() for mask in detection['mask']]
            numeric_equal = predictions == normalized
            mask_equal = masks == [pred['packed_mask_sha256'] for pred in old['predictions']]
            data = archive.read(f'training/label_2/{index}.txt')
            comparison = compare(index, row['drive'], predictions, compensated, kitti_geometry.labels(data.decode()), shifts)
            comparison.update(input_receipt=input_receipt, labels_sha256=sha256(data).hexdigest(),
                              historical_numeric_equal=numeric_equal, historical_mask_equal=mask_equal,
                              projection_and_gpu_s=gpu_sec)
            batch.append(comparison)
            if len(batch) == CHECKPOINT_FRAMES or count == len(inputs):
                checkpoint(result, count - len(batch), batch)
                used_bytes += (result / 'checkpoints' / f'{count - len(batch):06d}.jsonl.gz').stat().st_size
                batch.clear()
                print(f'{count}/{len(inputs)} frames evaluated', flush=True)
        if lease is not None:
            lease.close()
    metrics = defaultdict(list)
    diagnostics = defaultdict(Counter)
    receipts = Counter()
    gpu_sec = 0.0
    started_at = protocol_path.stat().st_mtime
    output = result / 'by_frame.jsonl.gz'
    output_partial = output.with_suffix('.partial')
    with gzip.open(output_partial, 'wt', compresslevel=5) as stream:
        for comparison in checkpoint_records(result):
            receipts.update(frames=1, numeric_equal=int(comparison['historical_numeric_equal']),
                            masks_equal=int(comparison['historical_mask_equal']))
            gpu_sec += comparison['projection_and_gpu_s']
            for method, groups in comparison['scores'].items():
                for arm, scores in groups.items():
                    metrics[method, arm, 'primary'].extend(scores[:3])
                    for score in scores:
                        metrics[method, arm, score['category']].append(score)
                diagnostics[method].update(comparison['diagnostics'][method])
            stream.write(json.dumps(comparison, separators=(',', ':'), allow_nan=False) + '\n')
    assert receipts['frames'] == len(inputs)
    output_partial.replace(output)
    scores = {method: {arm: {scope: kitti_evaluate.aggregate(metrics[method, arm, scope])
               for scope in ('primary', *kitti_evaluate.PRIMARY, 'bicycle')} for arm in ('baseline', 'compensated')}
              for method in kitti_transfer.METHODS}
    summary_partial = result / 'summary.partial'
    write(summary_partial, dict(**receipts, drives=len({row['drive'] for row in inputs}), mode=args.mode,
        wall_s=time() - started_at, projection_and_gpu_s=gpu_sec, scores=scores, diagnostics=diagnostics))
    summary_partial.replace(result / 'summary.json')
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--mode', choices=('cached', 'gpu'), required=True)
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--wall-s', type=int, default=WALL_S)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 2 <= args.frames <= 7481 or args.wall_s <= 0:
        parser.error('--frames must be between 2 and 7481 and --wall-s must be positive')
    run(args)


if __name__ == '__main__':
    main()

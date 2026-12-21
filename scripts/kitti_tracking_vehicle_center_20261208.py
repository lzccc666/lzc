"""Compare the frozen KITTI Tracking mapper with and without output-only correction."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json

from pathlib import Path
import pickle
import shutil
from time import monotonic
from zipfile import ZipFile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from conceptgraph.completion.association import gated_assignment
from conceptgraph.completion.kitti_local_all_20261125 import DATA, RUN_ID, old, read, rows, sha, write
from conceptgraph.completion.kitti_tracking_geometry import calibration
from conceptgraph.completion.temporal_identity_evaluation import identity_counts, prepare_sequence, return_diagnostics
from conceptgraph.project_paths import experiment_directory, resolve_project_path
from conceptgraph.scenegraph import vehicle_center
from conceptgraph.slam.sparse_observations import measured_points
from conceptgraph.slam.streamlined_mapping import MappingFrame, StreamlinedMapper
from scripts.kitti_tracking_restore_depth_20261208 import CALIBRATION, depth_path
from scripts.vehicle_center_selected99_20261208 import evaluate_frame, summarize

METHOD = 'one_to_one_depth_robust_motion'
ARMS = ('baseline', 'compensated')


class TracedMapper(StreamlinedMapper):
    """Inspect original association gates and retain uniquely sourced current detections."""
    def extract_detections(self, frame):
        dense, background = super().extract_detections(frame)
        self.closed_current_indices = {int(det['mask_idx'][-1]) for det in dense}
        return dense, background

    def merge_associated_detections(self, detections, scores):
        legal_scores = scores.detach().cpu().numpy().copy()
        for i, observed in enumerate(detections):
            for j, tracked in enumerate(self.objects):
                same_class = bool(set(observed['class_id']).intersection(tracked['class_id']))
                distance = np.linalg.norm(observed['bbox'].get_center() - tracked['bbox'].get_center())
                if not same_class or distance > self.cfg.max_tracking_distance_m:
                    legal_scores[i, j] = -np.inf
        feasible = np.isfinite(legal_scores)
        matched = gated_assignment(legal_scores)
        self.closed_current_indices = {
            int(det['mask_idx'][-1]) for i, det in enumerate(detections)
            if not feasible[i].any() or (i in matched and feasible[i].sum() == 1 and feasible[:, matched[i]].sum() == 1)
        }
        return super().merge_associated_detections(detections, scores)

    def output_only_offsets(self, predictions, frame, lidar_xy):
        current = {int(d['mask_idx'][-1]): d for d in self.last_observations}
        corrected = []
        offsets = {}
        for prediction in predictions:
            result = prediction
            obj = self.objects[prediction['source_index']]
            if prediction['category'] == 'car' and obj['image_idx'][-1] == frame.frame_idx:
                index = int(obj['mask_idx'][-1])
                observation = current.get(index)
                if observation is not None and index in self.closed_current_indices and observation['class_name'][-1] == 'car':
                    evidence = observation['depth_evidence'][-1]
                    support = evidence['retained_pixels'] / max(evidence['valid_pixels'], 1)
                    if support >= .5:
                        world = measured_points(frame.depth_array, observation['mask'][-1], frame.cam_K, frame.camera_pose)
                        center = np.asarray(prediction['center'])
                        offset = vehicle_center.visible_surface_offset(world[:, :2], center[:2], lidar_xy)
                        if offset is not None:
                            shifted = center.copy()
                            shifted[:2] += offset
                            result = dict(prediction, center=shifted.tolist())
                            offsets[prediction['node_id']] = offset.tolist()
            corrected.append(result)
        return corrected, offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--sequence', help='Optional individual complete sequence window')
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest_path = DATA / 'manifest.json'
    method_path = DATA / 'method_frames.jsonl'
    original = experiment_directory('kitti', 'validation', RUN_ID)
    map_path = original / 'mapping_frames.jsonl.gz'
    eval_path = original / 'evaluation_frames.jsonl.gz'
    manifest = read(manifest_path)
    assert sha(map_path) == read(original/'mapping_summary.json')['mapping_frames_sha256']
    assert sha(eval_path) == read(original/'evaluation_summary_v2.json')['source_evaluation_sha256']
    samples = [row for row in rows(method_path) if args.sequence is None or row['sequence'] == args.sequence]
    missing = [depth_path(row) for row in samples if not depth_path(row).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} frozen depths missing; first {missing[0]}')
    keys = {(row['sequence'], row['original_frame_id']) for row in samples}
    archived = {(row['sequence'], row['original_frame_id']): row for row in rows(map_path)
                if (row['sequence'], row['original_frame_id']) in keys}
    evaluations = {(row['sequence'], row['original_frame_id']): row for row in rows(eval_path)
                   if (row['sequence'], row['original_frame_id']) in keys}
    if args.sequence is None:
        assert len(samples) == manifest['frame_count'] == 1030
        assert len({row['sequence'] for row in samples}) == manifest['sequence_count'] == 11
    assert len(samples) == len(keys) == len(archived) == len(evaluations)
    out = experiment_directory('kitti', 'validation', args.run_id, create=True)
    inputs = (manifest_path, method_path, map_path, eval_path, CALIBRATION)
    sources = (Path(__file__), Path(vehicle_center.__file__))
    snapshot = out/'source_snapshot'
    snapshot.mkdir()
    for source in sources:
        shutil.copyfile(source, snapshot/source.name)
    write(out/'protocol.json', dict(seed=17, stage='after_tracking', frames=len(keys), scope=args.sequence or '1030 recorded windows',
        matching='same category, world XY at 3 m, max cardinality', timestamp='nominal KITTI acquisition interval',
        frontend='existing detections and masks, per-frame checksum', geometry='official Velodyne world XY with calibrated origin',
        reconstruction='byte-exact depth PNG, RGB colors unused for geometric replay; positions, extents and speed checked to 1e-9; use sealed predictions for correction and scoring',
        scene_range='full camera-visible range and <=20 m radial XY from camera', wall_budget_s=600,
        persistent_budget_bytes=64*2**20, input_sha256={str(path): sha(path) for path in inputs},
        source_sha256={str(path): sha(path) for path in sources}))
    with ZipFile(CALIBRATION) as zipfile:
        calibration_data = {seq: zipfile.read(f'training/calib/{seq}.txt') for seq, _ in keys}
    lidar_to_camera = {seq: calibration(text.decode())['camera2_from_velo'] for seq, text in calibration_data.items()}
    fingerprints = {seq: __import__('hashlib').sha256(text).hexdigest() for seq, text in calibration_data.items()}
    started = monotonic()
    sequences = defaultdict(list)
    counters = defaultdict(Counter)
    by_sequence = defaultdict(Counter)
    tally = Counter()
    with gzip.open(out/'by_frame.jsonl.gz', 'wt', encoding='utf-8') as output:
        mapper = None
        last = None
        for i, row in enumerate(samples, 1):
            if monotonic()-started > 600 or shutil.disk_usage(out).free < 20*2**30:
                raise RuntimeError('KITTI replay resource limit')
            key = row['sequence'], row['original_frame_id']
            seq, _ = key
            path = depth_path(row)
            assert sha(path) == row['input_sha256'][row['depth']] and fingerprints[seq] == row['input_sha256'][row['calib']], key
            depth = np.asarray(Image.open(path), dtype=float) / 1000.0
            cache = row['cached_frontend']
            cache_path = resolve_project_path(cache['path'])
            assert sha(cache_path) == cache['sha256'], key
            with gzip.open(cache_path, 'rb') as stream:
                detections = pickle.load(stream)
            if seq != last:
                assert row['frame_idx'] == 0
                mapper = TracedMapper(OmegaConf.create(deepcopy(manifest['configs'][METHOD])), manifest['classes'])
                last = seq
            pose = np.asarray(row['pose'])
            frame = MappingFrame(row['frame_idx'], np.zeros((*depth.shape, 3), dtype=np.uint8), depth,
                                 np.asarray(row['intrinsic']), pose, detections, row['rgb'], timestamp_s=row['nominal_timestamp_s'])
            np.random.seed(17+frame.frame_idx)
            mapper.update(frame)
            raw = old.predict(mapper.objects, manifest['classes'])
            expected = archived[key]['all_predictions'][METHOD]
            assert len(raw) == len(expected), key
            for replayed, historical in zip(raw, expected, strict=True):
                coordinates = ('center', 'extent', 'velocity_mps')
                assert all(np.allclose(replayed[field], historical[field], atol=1e-9, rtol=0)
                           for field in coordinates), key
                assert replayed | {field: historical[field] for field in coordinates} == historical, key
            original_visible = archived[key]['predictions'][METHOD]
            corrected, offsets = mapper.output_only_offsets(expected, frame, (pose@lidar_to_camera[seq])[:2, 3])
            assert all(a | {'center': b['center']} == b for a, b in zip(expected, corrected, strict=True)), key
            tally.update(frames=1, exact_predictions=1, offsets=len(offsets), frames_with_offsets=bool(offsets))
            compensated_visible = old.in_view(corrected, row)
            gt = [dict(t, attribute_motion='unknown') for t in evaluations[key]['official_truth']]
            pair_scopes = {}
            for scope in ('full', 'near20'):
                baseline_scope, compensated_scope, gt_scope = original_visible, compensated_visible, gt
                historical_metric = evaluations[key]['metrics'][METHOD]
                if scope == 'near20':
                    def near(objects):
                        return [obj for obj in objects if np.linalg.norm(np.asarray(obj['center'][:2])-pose[:2, 3]) <= 20.0]
                    baseline_scope, compensated_scope, gt_scope = map(near, (baseline_scope, compensated_scope, gt_scope))
                    historical_metric = old.object_frame_metrics(baseline_scope, gt_scope)
                metrics, duplicate_changes, sequence = evaluate_frame(baseline_scope, compensated_scope, gt_scope,
                    dict(prediction_node_ids=[o['node_id'] for o in baseline_scope], metrics=historical_metric), offsets)
                pair_scopes[scope] = dict(metrics=metrics, duplicate_changes=duplicate_changes)
                for subject in ('all', 'car'):
                    for arm, count in metrics[subject].items():
                        counters[scope, subject, arm].update(count)
                        by_sequence[seq, scope, subject, arm].update(count)
                for variant, record in zip(ARMS, sequence, strict=True):
                    # The generic output-comparison helper uses a fixed stream name.
                    sequences[seq, scope, variant].append(dict(record, frame_idx=frame.frame_idx,
                        camera_timestamp_s=frame.timestamp_s))
            output.write(json.dumps(dict(sequence=seq, original_frame_id=key[1], offsets=offsets, scores=pair_scopes),
                                    separators=(',', ':'))+'\n')
            if i % 100 == 0 or i == len(samples):
                print(f'{i}/{len(samples)} frames scored', flush=True)
    for (seq, scope, arm), sequence in sequences.items():
        prepared = prepare_sequence(sequence, 'S2_6')
        metrics = identity_counts(prepared, 'all_gated')['counts'] | return_diagnostics(prepared)['counts']
        counters[scope, 'all', arm].update(metrics)
        by_sequence[seq, scope, 'all', arm].update(metrics)
    assert tally['frames'] == len(samples)
    write(out/'summary.json', dict(coverage=dict(tally), sequences=len({seq for seq, _ in keys}),
        metrics=summarize(counters), by_sequence=summarize(by_sequence), elapsed_s=monotonic()-started))
    print(out, flush=True)


if __name__ == '__main__':
    main()

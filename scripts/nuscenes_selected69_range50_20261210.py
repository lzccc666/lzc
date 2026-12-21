"""Recount pre-existing Selected99 outputs on an explicit scene subset."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from time import monotonic

import numpy as np

from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.completion.temporal_identity_evaluation import identity_counts, prepare_sequence
from conceptgraph.navigation.task_replay_20261123 import transform
from conceptgraph.project_paths import experiment_directory, resolve_project_path
from conceptgraph.scenegraph.paper_graph_20261123_metrics import scores as paper_relation_scores
from conceptgraph.slam.multiview_20261123_fusion import in_view
from scripts.vehicle_center_selected99_20261208 import (
    DATA,
    METADATA,
    SOURCE,
    dump,
    evaluate_frame,
    read_json,
    rows,
    sha,
    summarize as center_summary,
)

EXCLUDED = {
    f'scene-{number:04}' for number in (
        301, 96, 54, 135, 218, 294, 384, 38, 262, 93, 1077, 43, 351, 553, 158,
        44, 174, 260, 331, 97, 48, 63, 393, 39, 391, 15, 261, 315, 757, 14,
    )
}
ARMS = ('baseline', 'compensated')
OLD_NEAR = SOURCE.parent / 'selected69_regression_20261209_v1'
BASE_METHODS = ['single_frame', 'original_fusion', 'R1', 'S2_1', 'S2_3', 'S2_6']
METHODS = BASE_METHODS + ['S2_6_sharedscan', 'S2_6_current_only']
PAIR_GROUPS = [('front', 'original_fusion', 'R1'), ('union6', 'S2_3', 'S2_6')]
OBJECT_FIELDS = ['predictions', 'truth', 'true_positive', 'unmatched_predictions', 'false_negative', 'duplicate_nodes']
CENTER_SOURCE = SOURCE.parent / 'vehicle_center_selected99_20261208_v1'
SCOPES = {
    'front': ('CAM_FRONT',),
    'front3': ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'),
    'union6': ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'),
}


def ratio(n, d):
    return n / d if d else None


def node_scores(c):
    tp, gt, pred = (c[k] for k in ('true_positive', 'truth', 'predictions'))
    return dict(precision=ratio(tp, pred), recall=ratio(tp, gt), F1=ratio(2 * tp, gt + pred),
                center_error_m=ratio(c['error_sum_m'], tp),
                IDF1=ratio(2 * c['IDTP'], c['GT_observations'] + c['prediction_observations']),
                common_object_center_error_m=ratio(c['common_error_sum_m'], c['common_objects']),
                common_object_temporal_residual_m=ratio(c['common_jitter_sum_m'], c['common_adjacent_pairs']))


def relation_scores(c):
    return dict(paper_relation_scores(c), direction_accuracy_on_corresponding_pairs=ratio(
        c['direction_correct_on_corresponding_pairs'], c['corresponding_endpoint_pairs']))


def secure_frame_data(scene):
    scene_dir = SOURCE / scene
    primary_path = scene_dir / 'frames.jsonl.xz'
    shared_path = scene_dir / 'sharedscan_frames.jsonl.xz'
    if not primary_path.is_file():
        primary_path = primary_path.with_suffix('.gz')
    if not shared_path.is_file():
        shared_path = shared_path.with_suffix('.gz')
    paths = [primary_path, shared_path, SOURCE / 'evaluation' / f'{scene}.jsonl.gz',
             SOURCE / 'sharedscan_evaluation' / f'{scene}.jsonl.gz']
    checks = [read_json(scene_dir / 'complete.json')['frames_sha256'],
              read_json(scene_dir / 'sharedscan_complete.json')['frames_sha256'],
              read_json(SOURCE / 'evaluation' / f'{scene}_complete.json')['evaluation_sha256']]
    hashes = {str(path): sha(path) for path in paths}
    assert list(hashes.values())[:3] == checks
    return paths, hashes


def scoped_predictions(objects, views, cameras, origin=None, radius=20.):
    return [p for p in objects if (origin is None or np.linalg.norm(p['center'][:2] - origin) <= radius)
            and any(in_view(p['center'], views[c]) for c in cameras)]


def score_counts(counts, metrics):
    counts.update({field: metrics[field] for field in OBJECT_FIELDS})
    counts['error_sum_m'] += sum(match['distance_m'] for match in metrics['matches'])
    counts['frames'] += 1


def score_record(frame, method, pred, gt, metrics):
    return dict(frame_idx=frame['frame_idx'], camera_timestamp_s=frame['render_timestamp_s'],
                predictions={method: pred}, evaluation_only_official=gt, metrics={method: metrics})


def update_motion(counts, predictions, truth, metrics, nodes):
    node_by_id = {n['node_id']: n for n in nodes}
    matched_preds = {m['prediction_index'] for m in metrics['matches']}
    by_gt = {m['truth_index']: m['prediction_index'] for m in metrics['matches']}
    known = {'static', 'dynamic'}
    for i, pred in enumerate(predictions):
        state = node_by_id[pred['node_id']]['verified_motion_state']
        counts[f'prediction:{state}'] += 1
        if i not in matched_preds:
            counts[f'unmatched_prediction:{state}'] += 1
    for j, obj in enumerate(truth):
        node = node_by_id[predictions[by_gt[j]]['node_id']] if j in by_gt else None
        counts['matched_GT' if node else 'unmatched_GT'] += 1
        for ref in ('attribute_motion', 'past_displacement_motion'):
            label = obj[ref]
            counts[f'{ref}:GT:{label}'] += 1
            for field in ('estimated_motion_state', 'verified_motion_state'):
                state = node[field] if node else 'missing_node'
                prefix = f'{ref}:{field}'
                counts[f'{prefix}:confusion:{label}->{state}'] += 1
                if label == 'unknown':
                    continue
                counts[f'{prefix}:all_labeled'] += 1
                counts[f'{prefix}:correct'] += state == label
                counts[f'{prefix}:known'] += state in known
                if node:
                    counts[f'{prefix}:matched_labeled'] += 1
                    counts[f'{prefix}:matched_correct'] += state == label
        actual_speed = obj['past_displacement_speed_mps']
        estimated_speed = node.get('motion_speed_xy_mps') if node else None
        if actual_speed is not None and estimated_speed is not None:
            counts['speed_N'] += 1
            counts['speed_absolute_error_sum_mps'] += abs(actual_speed - estimated_speed)


def calculate_near(frame, shared, truth, ego, radius, counts, sequences):
    views = frame['views']
    estimators = frame['methods']
    variants = {m: estimators[m]['predictions'] for m in BASE_METHODS}
    current_ids = {n['node_id'] for n in estimators['S2_6']['nodes'] if n['motion_time']['current_update']}
    variants.update(S2_6_sharedscan=shared['payload']['predictions'],
                    S2_6_current_only=[p for p in variants['S2_6'] if p['node_id'] in current_ids])
    truth_near = [(obj, set(obj['visible_cameras'])) for obj in truth
                  if np.linalg.norm(obj['center'][:2] - ego) <= radius]
    metric_cache = {}
    for method, objects in variants.items():
        visible = [(p, {c for c in views if in_view(p['center'], views[c])})
                   for p in objects if np.linalg.norm(p['center'][:2] - ego) <= radius]
        for scope, cameras in SCOPES.items():
            gt = [obj for obj, seen in truth_near if seen.intersection(cameras)]
            pred = [obj for obj, seen in visible if seen.intersection(cameras)]
            metrics = object_frame_metrics(pred, gt, threshold_m=3.)
            score_counts(counts[method, scope], metrics)
            sequences[method, scope].append(score_record(frame, method, pred, gt, metrics))
            metric_cache[method, scope] = {gt[x['truth_index']]['instance_token']: x['distance_m']
                                           for x in metrics['matches']}
    return current_ids, metric_cache


def update_center(frame, truth, ego, radius, offsets, current_ids, counters, sequences):
    views = frame['views']
    original = frame['methods']['S2_6']['predictions']
    corrected = [{**p, 'center': (np.asarray(p['center'][:2]) + offsets[p['node_id']]).tolist() + p['center'][2:]}
                 if p['node_id'] in offsets else p for p in original]
    for output, (before, after) in [('complete', (original, corrected)),
                                    ('current', ([p for p in original if p['node_id'] in current_ids],
                                                 [p for p in corrected if p['node_id'] in current_ids]))]:
        for range_name, origin in [('full', None), ('ego20', (ego, 20.)), ('ego50', (ego, radius))]:
            scope_name = f'union6_{range_name}'
            gt = [o for o in truth if set(o['visible_cameras']).intersection(views)
                  and (origin is None or np.linalg.norm(o['center'][:2] - origin[0]) <= origin[1])]
            visible = [scoped_predictions(arm, views, views, origin[0] if origin else None, origin[1] if origin else None) for arm in (before, after)]
            base_metric = object_frame_metrics(visible[0], gt, threshold_m=3.)
            receipt = dict(metrics=base_metric, prediction_node_ids=[p['node_id'] for p in visible[0]])
            metrics, _, seq = evaluate_frame(*visible, gt, receipt, offsets)
            for arm, record in zip(ARMS, seq, strict=True):
                sequences[output, scope_name, arm].append(dict(record, frame_idx=frame['frame_idx'], camera_timestamp_s=frame['render_timestamp_s']))
            for group, arms in metrics.items():
                for arm, counts in arms.items():
                    counters[output, scope_name, group, arm].update(counts)


def merge(target, source):
    for key, counts in source.items():
        target[key].update(counts)


def paired_details(pair_records):
    result = []
    for scope, baseline, method in PAIR_GROUPS:
        items = pair_records[scope, baseline, method]
        matrix = np.asarray([(a, b) for _, a, b in items], dtype=float)
        logs = defaultdict(list)
        for log, old, new in items:
            logs[log].append(new - old)
        strata = np.asarray([(sum(logs[log]), len(logs[log])) for log in sorted(logs)])
        rng = np.random.default_rng(17)
        samples = strata[rng.integers(0, len(logs), (10000, len(logs)))].sum(axis=1)
        result.append(dict(scope=scope, baseline=baseline, method=method, count=len(items),
                           baseline_mean_m=float(matrix[:, 0].mean()), method_mean_m=float(matrix[:, 1].mean()),
                           baseline_median_m=float(np.median(matrix[:, 0])), method_median_m=float(np.median(matrix[:, 1])),
                           log_bootstrap_ci95_delta_m=np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist()))
    return result


def node_table(counts):
    return [dict(method=m, scope=s, counts=dict(c), scores=node_scores(c)) for (m, s), c in counts.items()]


def produce_summary_text(report):
    data = ('# nuScenes 结构化子集回归\n\n'
            '从已完成的 99 个场景中过滤用户指定的 30 个高动态或非结构化场景。'
            '保留 69 个场景、2,750 帧、35 条采集日志。复用每场景的原预测和标注，模型及匹配门限保持原样。'
            '此次筛选发生在旧实验完成后，适合描述指定场景类型下的表现。\n\n'
            '## 以自车位姿原点为圆心的 50 m 六相机联合视域\n\n'
            '| 方法 | 预测 | 配对/标注 | 精确率 | 召回率 | F1 | IDF1 | 中心误差（米） |\n'
            '|---|---:|---:|---:|---:|---:|---:|---:|\n')
    for row in report['ego50']:
        if row['scope'] == 'union6':
            c, s = row['counts'], row['scores']
            data += (f"| {row['method']} | {c['predictions']:,} | {c['true_positive']:,}/{c['truth']:,} | "
                     f"{s['precision']:.2%} | {s['recall']:.2%} | {s['F1']:.2%} | {s['IDF1']:.2%} | {s['center_error_m']:.3f} |\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='selected69_range50_20261210_v1')
    args = parser.parse_args()
    start = monotonic()
    assert shutil.disk_usage(SOURCE).free >= 20 * 2**30
    manifest_path = DATA / 'manifest.json'
    manifest = read_json(manifest_path)
    names = {s['scene'] for s in manifest['scenes']}
    assert len(names) == 99 and len(EXCLUDED) == 30 and EXCLUDED <= names
    scenes = [s for s in manifest['scenes'] if s['scene'] not in EXCLUDED]
    expected_frames = sum(s['frames'] for s in scenes)
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    all_calib = METADATA / 'calibrated_sensor.json'
    dump(out / 'protocol.json', dict(excluded_scenes=sorted(EXCLUDED), kept_scenes=[s['scene'] for s in scenes],
         scenes=len(scenes), frames=expected_frames, reason='用户复核后排除动态过多或偏非结构化场景',
         retrospective_regression=True, source_manifest_sha256=sha(manifest_path),
         original_center_frames_sha256=sha(CENTER_SOURCE / 'by_frame.jsonl.gz'),
         calibration_sha256=sha(all_calib), script_sha256=sha(Path(__file__)),
         search_threshold_m=3., ego_distance_m=50., budgets=dict(seconds=300, bytes=32 * 2**20)))
    calibs = {c['token']: np.linalg.inv(transform(c['translation'], c['rotation'])) for c in read_json(all_calib)}
    original_centers = defaultdict(list)
    for r in rows(CENTER_SOURCE / 'by_frame.jsonl.gz'):
        if r['scene'] not in EXCLUDED:
            original_centers[r['scene']].append(r)
    full, near, relations, motion, comp = (defaultdict(Counter) for _ in range(5))
    radius = 50.
    maximum_radius = 0.
    center_sequences = defaultdict(list)
    paired_records = defaultdict(list)
    by_scene = {s['scene']: dict(frames=s['frames'], log=s['log_token']) for s in scenes}
    for data_dir, ref_method in [('evaluation', None), ('sharedscan_evaluation', 'S2_6_sharedscan')]:
        for r in rows(SOURCE / data_dir / 'scene_summary.jsonl.gz'):
            if r['scene'] in EXCLUDED:
                continue
            method = r.get('method', ref_method)
            full[method, r['scope']].update(r['counts'])
            by_scene[r['scene']].setdefault('full', []).append({**r, 'method': method})
    nframes = corrected_count = 0
    for ordinal, entry in enumerate(scenes, 1):
        assert monotonic() - start < 300
        name, log = entry['scene'], entry['log_token']
        request_path = resolve_project_path(entry['request'])
        assert sha(request_path) == entry['request_sha256']
        request, = rows(request_path)
        paths, hashes = secure_frame_data(name)
        scene_full, scene_near, scene_rel, scene_motion, scene_comp = (defaultdict(Counter) for _ in range(5))
        sequences = defaultdict(list)
        for frame, shared, official, reference, group, frozen_center in zip(
            *(rows(path) for path in paths), request['groups'], original_centers[name], strict=True,
        ):
            tokens = [r['sample_token'] for r in (frame, shared, official, reference, group)]
            assert len(set(tokens + [frozen_center['token']])) == 1
            camera = request['sensors'][group['views']['CAM_FRONT']['camera']]
            world_from_camera = np.asarray(frame['views']['CAM_FRONT']['camera_pose'])
            ego = (world_from_camera @ calibs[camera['calibrated_sensor_token']])[:2, 3]
            truth = official['evaluation_only_official']
            current, cache = calculate_near(frame, shared, truth, ego, radius, scene_near, sequences)
            visible_truth = [o for o in truth if any(in_view(o['center'], frame['views'][c]) for c in frame['views'])]
            if visible_truth:
                maximum_radius = max(maximum_radius, max(float(np.linalg.norm(o['center'][:2] - ego)) for o in visible_truth))
            offsets = frozen_center['offsets']
            corrected_count += len(offsets)
            for scope, cams in SCOPES.items():
                gt = [obj for obj in truth if set(obj['visible_cameras']).intersection(cams)]
                pred = [p for p in scoped_predictions(frame['methods']['S2_6']['predictions'], frame['views'], cams)
                        if p['node_id'] in current]
                metric = object_frame_metrics(pred, gt, threshold_m=3.)
                key = ('S2_6_current_only', scope)
                score_counts(scene_full[key], metric)
                sequences['full', scope].append(score_record(frame, key[0], pred, gt, metric))
                for m in BASE_METHODS:
                    row = official['result'][scope][m]
                    for kind, field in [('geometry', 'geometric_relations'), ('production', 'production_relations')]:
                        scene_rel[m, scope, kind].update(row[field])
                    variants = frame['methods'][m]
                    # Retain the exact order used by the sealed evaluator for its matched indices.
                    scoped = scoped_predictions(variants['predictions'], frame['views'], cams)
                    assert [p['node_id'] for p in scoped] == row['prediction_node_ids']
                    update_motion(scene_motion[m, scope], scoped, gt, row['metrics'], variants['nodes'])
                for kind in ('geometry', 'production'):
                    scene_rel['S2_6_sharedscan', scope, kind].update(reference['result'][scope][kind])
            for scope, a, b in PAIR_GROUPS:
                x, y = cache[a, scope], cache[b, scope]
                paired_records[scope, a, b].extend((log, x[t], y[t]) for t in sorted(set(x) & set(y)))
            update_center(frame, truth, ego, radius, offsets, current, scene_comp, center_sequences)
            nframes += 1
        for (key, scope), seq in sequences.items():
            method = 'S2_6_current_only' if key == 'full' else key
            counts = scene_full[method, scope] if key == 'full' else scene_near[method, scope]
            counts.update(identity_counts(prepare_sequence(seq, method), 'all_gated')['counts'])
        for output_name in ('complete', 'current'):
            for range_name in ('union6_full', 'union6_ego20', 'union6_ego50'):
                for arm in ('baseline', 'compensated'):
                    seq = center_sequences.pop((output_name, range_name, arm), [])
                    prepared = prepare_sequence(seq, 'S2_6')
                    scene_comp[output_name, range_name, 'all', arm].update(identity_counts(prepared, 'all_gated')['counts'])
        for target, source in [(full, scene_full), (near, scene_near), (relations, scene_rel),
                               (motion, scene_motion), (comp, scene_comp)]:
            merge(target, source)
        by_scene[name].update(ego50=node_table(scene_near), center=center_summary(scene_comp), source_files=hashes)
        if ordinal % 10 == 0 or ordinal == len(scenes):
            print(f'{ordinal}/{len(scenes)} scenes; {nframes} frames', flush=True)
    assert nframes == expected_frames == 2750
    previous_20 = read_json(OLD_NEAR / 'summary.json')
    summary = dict(scenes=len(scenes), frames=nframes, logs=len({s['log_token'] for s in scenes}),
                   excluded_scenes=sorted(EXCLUDED), kept_scenes=[s['scene'] for s in scenes],
                   corrected_predictions=corrected_count, output_ids_equal_frames=nframes,
                   full=node_table(full), ego20=previous_20['ego20'], ego50=node_table(near),
                   relations=[dict(method=m, scope=s, kind=k, counts=dict(c), scores=relation_scores(c))
                              for (m, s, k), c in relations.items()],
                   motion=[dict(method=m, scope=s, counts=dict(c)) for (m, s), c in motion.items()],
                   paired_ego50=paired_details(paired_records), center=center_summary(comp), max_full_gt_radius_m=maximum_radius,
                   elapsed_s=monotonic() - start)
    # Both methods of counting must give the same original scores for the six-camera scope.
    for range_name in ('ego20', 'ego50', 'full'):
        table = summary[range_name]
        for out_name, method in [('complete', 'S2_6'), ('current', 'S2_6_current_only')]:
            ref = next(r for r in table if r['scope'] == 'union6' and r['method'] == method)['counts']
            new = summary['center'][out_name][f'union6_{range_name}']['all']['baseline']['counts']
            assert (ref['true_positive'], ref['predictions'], ref['truth']) == (new['tp'], new['pred'], new['gt'])
    dump(out / 'by_scene.json', by_scene)
    dump(out / 'summary.json', summary)
    (out / '结果说明.md').write_text(produce_summary_text(summary), encoding='utf-8')
    print(out, flush=True)


if __name__ == '__main__':
    main()

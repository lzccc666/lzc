"""Expand the frozen vehicle-center pilot to previously accessed nuScenes logs."""
import gzip
import hashlib
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from conceptgraph.completion.association import gated_assignment
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory


PILOT = PROJECT_ROOT / 'outputs/reports/vehicle_center_pilot_20261203/replay.py'
RUN_ID = 'vehicle_center_expanded_replay_20261203_v3'
ROLES = {
    'used_validation': 'development',
    'historical_regression': 'historical_regression',
    'previously_used_test_regression': 'used_test_regression',
}
VARIANTS = ('baseline', 'motion_axis', 'view_plane', 'motion_then_plane')


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def eligible_scenes(pilot):
    scenes = read_json(pilot['DATA'] / 'manifest.json')['scenes']
    pilot_names = {row[0] for row in pilot['selection']()}
    for record in sorted(scenes, key=lambda row: row['scene']):
        role = ROLES.get(record['role']['access_role'])
        if role is None:
            continue
        name = record['scene']
        frame = pilot['BASE'] / name / 'frames.jsonl.gz'
        if frame.with_suffix('.xz').is_file():
            frame = frame.with_suffix('.xz')
        paths = dict(frames=frame, request=Path(record['request']),
                     geometry=pilot['DATA'] / 'geometry' / f'{name}.json',
                     evaluation=pilot['BASE'] / 'evaluation' / f'{name}.jsonl.gz',
                     near=pilot['NEAR'] / f'{name}.jsonl.gz')
        if all(path.is_file() for path in paths.values()):
            yield dict(scene=name, role=role, log=record['log_token'], frames=record['frames'],
                       pilot_scene=name in pilot_names, paths=paths)


def array_xy(objects):
    return np.asarray([obj['center'][:2] for obj in objects], dtype=float).reshape(-1, 2)


def car_corrections(frame, origins, pilot):
    bundle = frame['methods']['S2_6']
    raw = {obs['key']: obs for obs in bundle['raw_observations']}
    changes = {key: {} for key in VARIANTS}
    directions = {}
    for node in bundle['nodes']:
        if node['category'] != 'car':
            continue
        evidence = pilot['current_evidence'](node, raw, frame['views'], origins)
        if evidence is None:
            continue
        key = node['node_id']
        directions[key] = evidence[2]
        motion, face = pilot['motion_axis_step'](node, *evidence)
        plane = pilot['view_plane_step'](*evidence)
        if motion is not None:
            changes['motion_axis'][key] = (motion, face)
        if plane is not None:
            changes['view_plane'][key] = (plane, 'untyped')
    changes['motion_then_plane'] = changes['view_plane'] | changes['motion_axis']
    return changes, directions


def match(distances, same_type, threshold):
    return gated_assignment(np.where(same_type & (distances <= threshold), -distances, -np.inf))


def annotation_face(obj, sensor_direction):
    longitudinal = Rotation.from_quat(np.roll(obj['rotation_wxyz'], -1)).apply([1, 0, 0])[:2]
    if abs(sensor_direction @ longitudinal) < abs(sensor_direction @ np.array([-longitudinal[1], longitudinal[0]])):
        return 'side'
    return 'front' if sensor_direction @ longitudinal > 0 else 'rear'


def scope_metrics(frozen, predictions, annotations, changes, directions):
    pred = [predictions[key] for key in frozen['prediction_node_ids']]
    truth = [annotations[key] for key in frozen['GT_instance_tokens']]
    old = array_xy(pred)
    truth_xy = array_xy(truth)
    pred_types = np.asarray([p['category'] for p in pred], dtype=str)
    truth_types = np.asarray([t['category'] for t in truth], dtype=str)
    same_type = np.equal.outer(pred_types, truth_types)
    cars = np.asarray([obj['category'] == 'car' for obj in truth], dtype=bool)
    distances = cdist(old, truth_xy)
    reference = match(distances, same_type, 3.)
    assert reference == {row['prediction_index']: row['truth_index'] for row in frozen['metrics']['matches']}
    baseline_targets = set(reference.values())
    missed_car = [j for j, car in enumerate(cars) if car and j not in baseline_targets]
    uncovered = same_type & (distances > 3.) & (distances <= 4.5)
    scope_rows = {}
    for variant, shifts in changes.items():
        moved = {i: shifts[obj['node_id']] for i, obj in enumerate(pred) if obj['node_id'] in shifts}
        positions = old.copy()
        for i, (delta, _) in moved.items():
            positions[i] += delta
        updated_distance = cdist(positions, truth_xy)
        updated = match(updated_distance, same_type, 3.)
        targets = set(updated.values())
        gained, lost = targets - baseline_targets, baseline_targets - targets
        car_pairs = [(i, j) for i, j in reference.items() if cars[j]]
        changed_car_pairs = [(i, j) for i, j in car_pairs if i in moved]
        d_before = np.array([distances[i, j] for i, j in changed_car_pairs])
        d_after = np.array([updated_distance[i, j] for i, j in changed_car_pairs])
        delta = d_after - d_before
        check_faces = [(moved[i][1], annotation_face(truth[j], directions[pred[i]['node_id']]))
                       for i, j in changed_car_pairs if moved[i][1] != 'untyped']
        matches_1m = match(updated_distance, same_type, 1.)
        scope_rows[variant] = dict(
            gt=len(truth), pred=len(pred), car_gt=int(cars.sum()), tp=len(targets),
            car_tp=sum(bool(cars[j]) for j in targets), gained=len(gained), lost=len(lost),
            reassigned=sum(j in targets and updated.get(i) != j for i, j in reference.items()),
            car_tp_at_1m=sum(bool(cars[j]) for j in matches_1m.values()),
            car_pairs=len(car_pairs), car_err_m=sum(updated_distance[i, j] for i, j in car_pairs),
            modified=len(moved), changed_pairs=len(changed_car_pairs), changed_before_m=float(d_before.sum()),
            changed_after_m=float(d_after.sum()), better=int((delta < -1e-8).sum()), worse=int((delta > 1e-8).sum()),
            changed_ge_025m_worse=int((delta >= .25).sum()),
            changed_over_3m_from_fixed_pair=int((d_after > 3.).sum()),
            face_checks=len(check_faces), face_agreement=sum(a == b for a, b in check_faces),
            missed_car_with_same_type_3_to_45=sum(bool(uncovered[:, j].any()) for j in missed_car),
            missed_car_near_candidate_triggered=sum(any(uncovered[i, j] for i in moved) for j in missed_car),
        )
    return scope_rows


def summary(counters):
    metrics = dict(recall=('tp', 'gt'), precision=('tp', 'pred'), car_recall=('car_tp', 'car_gt'),
                   mean_fixed_car_error_m=('car_err_m', 'car_pairs'),
                   changed_before_mean_m=('changed_before_m', 'changed_pairs'),
                   changed_after_mean_m=('changed_after_m', 'changed_pairs'))
    return {key: dict(row, **{metric: row[numerator] / row[denominator] if row[denominator] else None
                              for metric, (numerator, denominator) in metrics.items()})
            for key, row in counters.items()}


def main():
    pilot = runpy.run_path(str(PILOT))
    scenes = list(eligible_scenes(pilot))
    out = experiment_directory('nuscenes', 'validation', RUN_ID, create=True)
    manifest = dict(pilot_sha256=sha(PILOT), replay_sha256=sha(Path(__file__)), threshold_m=3.,
                    fixed_prediction_membership=True, model_calls=0, training=False,
                    scopes=['near20', 'full_distance'],
                    scene_inputs=[dict(row, paths={k: dict(path=str(p), sha256=sha(p)) for k, p in row['paths'].items()})
                                  for row in scenes])
    (out / 'protocol.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    results = defaultdict(lambda: defaultdict(Counter))
    scene_rows = []
    counts = Counter()
    with gzip.open(out / 'by_frame.jsonl.gz', 'wt') as stream:
        for scene in scenes:
            p = scene['paths']
            origin = pilot['lidar_origins'](p['request'], p['geometry'])
            per_scene = defaultdict(lambda: defaultdict(Counter))
            frame_count = 0
            for frame, official, near in zip(pilot['rows'](p['frames']), pilot['rows'](p['evaluation']),
                                             pilot['rows'](p['near']), strict=True):
                assert frame['sample_token'] == official['sample_token'] == near['sample_token']
                predictions = {obj['node_id']: obj for obj in frame['methods']['S2_6']['predictions']}
                annotations = {obj['instance_token']: obj for obj in official['evaluation_only_official']}
                changes, directions = car_corrections(frame, origin, pilot)
                near_row = near['result']['union6']['S2_6']
                full_row = dict(official['result']['union6']['S2_6'], GT_instance_tokens=list(annotations))
                groups = ('all', scene['role'], 'original_pilot' if scene['pilot_scene'] else 'outside_original_pilot')
                frame_rows = {}
                for scope, frozen in [('near20', near_row), ('full_distance', full_row)]:
                    metrics = scope_metrics(frozen, predictions, annotations, changes, directions)
                    frame_rows[scope] = metrics
                    for name, values in metrics.items():
                        per_scene[scope][name].update(values)
                        for group in groups:
                            results[scope, group][name].update(values)
                stream.write(json.dumps(dict(scene=scene['scene'], frame_idx=frame['frame_idx'], scopes=frame_rows),
                                        separators=(',', ':')) + '\n')
                frame_count += 1
            assert frame_count == scene['frames']
            counts.update(scenes=1, frames=frame_count)
            scene_rows.append(dict(scene=scene['scene'], role=scene['role'], log=scene['log'], frames=frame_count,
                                   groups=groups, scopes={scope: summary(rows) for scope, rows in per_scene.items()}))
    scopes = {scope: {group: summary(rows) for (s, group), rows in results.items() if s == scope}
              for scope in ('near20', 'full_distance')}
    frozen = read_json(PILOT.with_name('summary.json'))
    for variant in VARIANTS:
        old = frozen['results'][variant]
        new = scopes['near20']['original_pilot'][variant]
        assert (old['tp'], old['car_tp'], old['changed'], old['gain'], old['lost']) == (
            new['tp'], new['car_tp'], new['modified'], new['gained'], new['lost'])
    (out / 'summary.json').write_text(json.dumps(dict(counts=counts, scopes=scopes, by_scene=scene_rows),
                                               ensure_ascii=False, indent=2) + '\n')
    print(out)
    print(dict(counts))
    for scope, groups in scopes.items():
        for group, rows in groups.items():
            print(scope, group, [(k, round(v['car_recall'] * 100, 3), v['gained'], v['lost'], v['modified'],
                                  round(v['mean_fixed_car_error_m'], 4), v['better'], v['worse']) for k, v in rows.items()])


if __name__ == '__main__':
    main()

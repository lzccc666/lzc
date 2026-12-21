#!/usr/bin/env python3
"""Reaggregate archived nuScenes development and navigation records by scene."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / 'outputs/project_v2/thesis_completion_v1'
VALIDATION = ROOT / 'outputs/results/nuscenes/validation/iterations'
APPROACH = ROOT / 'outputs/results/nuscenes/test/iterations/navstage2_20261124_v2/evaluation_only'
EXCLUDED = {f'scene-{n:04}' for n in (301, 96, 54, 135, 218, 294, 384, 38, 262, 93,
    1077, 43, 351, 553, 158, 44, 174, 260, 331, 97, 48, 63, 393, 39, 391, 15, 261, 315, 757, 14)}
CHANNELS = ('retrieval', 'confirmation')
ARMS = ('baseline', 'compensated')


def read_json(path):
    return json.loads(path.read_text())


def jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def verify(condition, context):
    if not condition:
        raise ValueError(f'Archived comparison failed: {context}')


def scene_scope(rows):
    scenes = {row['scene'] for row in rows}
    scope = {'scenes': len(scenes), 'scene_ids': sorted(scenes)}
    if all('log_token' in row for row in rows):
        scope['logs'] = len({row['log_token'] for row in rows})
    return scope


def both_scopes(rows, calculate):
    kept = [row for row in rows if row['scene'] not in EXCLUDED]
    return {'all': calculate(rows), 'retained': calculate(kept),
            'excluded_scene_ids': sorted({row['scene'] for row in rows} & EXCLUDED),
            'archived_rows': len(rows), 'retained_rows': len(kept)}


def localization(rows, error_key):
    count_keys = ('true_positive', 'truth', 'predictions', 'duplicate_nodes')
    counts = {key: sum(int(row[key]) for row in rows) for key in count_keys}
    tp, gt, pred = (counts[key] for key in count_keys[:3])
    error_sum = math.fsum(float(row[error_key]) for row in rows)
    return {**counts, 'matched_error_sum_m': error_sum, 'recall': ratio(tp, gt),
            'precision': ratio(tp, pred), 'F1': ratio(2 * tp, gt + pred),
            'center_error_m_mean': ratio(error_sum, tp)}


def development(rows, identity_rows):
    ids = defaultdict(Counter)
    scenes = {row['scene'] for row in rows}
    for row in identity_rows:
        if row['scene'] in scenes:
            ids[row['method'], row['support']].update(row['counts'])
    result = {}
    for method in sorted({row['method'] for row in rows}):
        sample = [row for row in rows if row['method'] == method]
        metric = localization(sample, 'matched_error_sum_m')
        identity = {}
        for support in ('all_gated', 'mutually_unique_gated'):
            counts = ids[method, support]
            tp = counts['IDTP']
            identity[support] = {'counts': dict(counts), 'IDF1': ratio(2 * tp,
                counts['prediction_observations'] + counts['GT_observations']),
                'adjacent_identity_change_rate': ratio(counts['adjacent_identity_changes'],
                                                       counts['adjacent_matched_transitions'])}
        result[method] = {**metric, 'identity': identity}
    groups = Counter({(row['scene'], row['frame_idx']): row['group'] for row in rows}.values())
    return {**scene_scope(rows), 'frames': sum(groups.values()), 'depth_availability': groups,
            'methods': result}


def maintenance(rows):
    result = {}
    for condition in sorted({row['condition'] for row in rows}):
        sample = [row for row in rows if row['condition'] == condition]
        metrics = [row['metrics'] for row in sample]
        metric = localization(metrics, 'weighted_center_error_m')
        switches = sum(row['identity_switches'] for row in metrics)
        transitions = sum(row['adjacent_matched_transitions'] for row in metrics)
        result[condition] = {**metric, 'identity_switches': switches,
                             'adjacent_matched_transitions': transitions,
                             'identity_switch_rate': ratio(switches, transitions)}
    return {**scene_scope(rows), 'frames': sum({row['scene']: row['frames'] for row in rows}.values()),
            'conditions': result}


def navigation_counts(rows):
    counts = dict.fromkeys(('tasks', 'positive', 'negative', 'pending', 'selected', 'rejected',
                             'positive_selected_correct', 'positive_target_in_visible_map',
                             'negative_false_selection', 'pending_selected'), 0)
    for row in rows:
        label = row['label']
        scorable = label['label_status'] == 'scorable'
        positive = scorable and label['positive']
        negative = scorable and not label['positive']
        selected = row['selected_original_index'] is not None
        counts['tasks'] += 1
        counts['selected'] += selected
        counts['rejected'] += not selected
        counts['positive'] += positive
        counts['negative'] += negative
        counts['pending'] += not scorable
        counts['positive_selected_correct'] += positive and bool(row['selected_correct'])
        counts['positive_target_in_visible_map'] += positive and bool(row['target_in_visible_map'])
        counts['negative_false_selection'] += negative and selected
        counts['pending_selected'] += not scorable and selected
    return counts


def navigation(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['protocol'], row['method']].append(row)
        groups['combined', row['method']].append(row)
    methods = defaultdict(dict)
    for (protocol, method), items in sorted(groups.items()):
        methods[protocol][method] = navigation_counts(items)
    return {**scene_scope(rows), 'tasks': len({row['task_id'] for row in rows}), 'protocols': methods}


def selection_comparison(rows):
    counts = {}
    for channel in CHANNELS:
        arms = {arm: [row['channels'][channel][arm] for row in rows] for arm in ARMS}
        counts[channel] = {arm: {key: sum(bool(row[key]) for row in entries)
                                for key in ('correct', 'covered', 'false_selection')}
                           for arm, entries in arms.items()}
        counts[channel]['changed_channel_rows'] = sum(a != b for a, b in zip(*arms.values()))
    return {**scene_scope(rows), 'tasks': len(rows), 'tasks_with_applicable_frame_offset': sum(
        row['has_offset'] for row in rows), 'channels': counts}


def map_ablation(rows):
    conditions = {}
    for method in sorted({row['condition'] for row in rows}):
        evaluations = [row['evaluation'] for row in rows if row['condition'] == method]
        n = len(evaluations)
        routed = sum(bool(x['path_generated']) for x in evaluations)
        lane = sum(x['full_lane_legal'] is True for x in evaluations)
        road = sum(x['full_lane_legal'] is True and x.get('continuous_point_drivable') is True
                   for x in evaluations)
        body = sum(x.get('body_pose_legal') is True for x in evaluations)
        conditions[method] = {'queries': n, 'route_generated': routed, 'route_generated_rate': ratio(routed, n),
                              'full_lane_legal': lane, 'full_lane_legal_among_routes': ratio(lane, routed),
                              'full_road_legal': road, 'static_rectangle_legal': body}
    return {**scene_scope(rows), 'queries': len({(row['scene'], row['frame_idx'], row['query_index']) for row in rows}),
            'unique_geometric_queries': len({(row['scene'], row['frame_idx'], row['target_instance']) for row in rows}),
            'conditions': conditions}


def historical_approach(rows, keys):
    return {**scene_scope(rows), 'tasks': len(rows), 'counts': {key: sum(bool(row[key]) for row in rows) for key in keys},
            'statuses': dict(sorted(Counter(row['status'] for row in rows).items()))}


def approach_comparison(rows):
    result = {}
    for arm in ARMS:
        evidence = [row['arms'][arm] for row in rows]
        result[arm] = {'tasks': len(evidence), 'route': sum(bool(x['predicted_rows']) for x in evidence),
                       **{key: sum(bool(x[key]) for x in evidence) for key in ('correct_target',
                           'body_clear', 'control_valid', 'terminal_2_to_8_m', 'correct_clear_near_route')},
                       'statuses': dict(sorted(Counter(x['status'] for x in evidence).items()))}
    for item in ('selected_node_id', 'status', 'predicted_rows'):
        result[f'{item}_changed'] = sum(row['arms']['baseline'][item] != row['arms']['compensated'][item] for row in rows)
    return {**scene_scope(rows), 'tasks': len(rows), 'arms': result}


def follow(rows):
    keys = ('selected_identity_correct', 'predicted_trajectory_emitted',
            'trajectory_geometry_time_passed', 'joint_success', 'source_has_target')
    feasible = [row for row in rows if row['geometry_time_feasible']]
    return {**scene_scope(rows), 'fixed_candidates': len(rows),
            'certified_geometry_time_denominator': len(feasible),
            'statuses': dict(sorted(Counter(row['method_status'] for row in rows).items())),
            'all_candidates': {key: sum(bool(row[key]) for row in rows) for key in keys},
            'certified_feasible': {key: sum(bool(row[key]) for row in feasible) for key in keys}}


def paired_localization(rows):
    count = len(rows)
    baseline = [float(row['baseline_error_m']) for row in rows]
    revised = [float(row['method_error_m']) for row in rows]
    differences = [float(row['delta_m']) for row in rows]
    return {**scene_scope(rows), 'contributing_logs': len({row['log'] for row in rows}),
            'paired_GT_observations': count, 'baseline_mean_m': math.fsum(baseline) / count,
            'method_mean_m': math.fsum(revised) / count, 'baseline_median_m': median(baseline),
            'method_median_m': median(revised), 'mean_paired_delta_m': math.fsum(differences) / count,
            'median_paired_delta_m': median(differences)}


def relation_scores(counts):
    c = counts
    return {'conditional_precision': ratio(c['TP'], c['resolved_pred']),
            'conditional_recall': ratio(c['TP'], c['conditional_truth']),
            'conditional_F1': ratio(2 * c['TP'], c['resolved_pred'] + c['conditional_truth']),
            'full_precision': ratio(c['TP'], c['all_pred']), 'full_recall': ratio(c['TP'], c['all_truth']),
            'full_F1': ratio(2 * c['TP'], c['all_pred'] + c['all_truth']),
            'endpoint_pair_coverage': ratio(c['conditional_truth'], c['all_truth']),
            'direction_accuracy_on_corresponding_pairs': ratio(c['direction_correct_on_corresponding_pairs'],
                                                                c['corresponding_endpoint_pairs'])}


def relations(rows):
    counts = defaultdict(Counter)
    for row in rows:
        for scope, methods in row['result'].items():
            for method, evidence in methods.items():
                for kind, field in [('geometry', 'geometric_relations'), ('production', 'production_relations')]:
                    counts[method, scope, kind].update(evidence[field])
    return {**scene_scope(rows), 'frames': len(rows), 'conditions': [
            {'method': method, 'scope': scope, 'kind': kind, 'counts': dict(totals),
             'scores': relation_scores(totals)} for (method, scope, kind), totals in sorted(counts.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    statistics = LEGACY / 'statistics'
    mapping = statistics / 'causal_mapping_full_001'
    identity = statistics / 'temporal_identity_full_001'
    maintenance_dir = LEGACY / 'ablations/causal_modules_full_001'
    map_dir = LEGACY / 'ablations/map_constraints_dev_full_001'
    published_nav = read_json(VALIDATION / 'nuscenes_selected99_single8_local_v1/navigation_summary.json')['counts']
    identity_rows = jsonl(identity / 'scene_method_support.jsonl')
    result = {'exclusion_source': 'Exact list of 30 scene IDs supplied by the user for this revision',
              'excluded_scene_ids': sorted(EXCLUDED)}
    result['development_mapping_identity'] = both_scopes(read_csv(mapping/'per_frame_method.csv'),
                                                          lambda rows: development(rows, identity_rows))
    mapping_archive = read_json(mapping/'report.json')
    identity_archive = read_json(identity/'report.json')
    for method, item in result['development_mapping_identity']['all']['methods'].items():
        expected = mapping_archive['methods'][method]['all']
        verify(all(item[key] == expected[key] for key in ('truth', 'true_positive', 'predictions', 'duplicate_nodes')), method)
        verify(math.isclose(item['matched_error_sum_m'], expected['matched_center_error_sum_m'], abs_tol=1e-9), method)
        for support, sub in item['identity'].items():
            verify(sub['counts'] == identity_archive['methods'][method][support]['counts'], (method, support))
    maintenance_rows = []
    for row in jsonl(maintenance_dir/'cases.jsonl'):
        local = LEGACY / row['report_path'].split('thesis_completion_v1/', 1)[1]
        fingerprint = hashlib.sha256(local.read_bytes()).hexdigest()
        verify(fingerprint == row['report_sha256'], local)
        report = read_json(local)
        m = report['metrics']
        m['weighted_center_error_m'] = (m['center_error_m_mean'] or 0) * m['true_positive']
        maintenance_rows.append({**row, 'frames': report['frames'], 'metrics': m})
    result['object_maintenance'] = both_scopes(maintenance_rows, maintenance)
    maintenance_archive = read_json(statistics/'causal_modules_full_001/report.json')['conditions']
    for condition, row in result['object_maintenance']['all']['conditions'].items():
        for metric in ('recall', 'precision', 'center_error_m_mean', 'identity_switch_rate'):
            verify(math.isclose(row[metric], maintenance_archive[condition][metric]['estimate'], abs_tol=1e-9), (condition, metric))
    for channel in CHANNELS:
        files = sorted((VALIDATION / f'nu_task_selected99_20261126_{channel}_local_v1').glob('*/evaluation.jsonl'))
        rows = [record for path in files for record in jsonl(path)]
        verify(len(rows) == len({(r['task_id'], r['method']) for r in rows}), channel)
        result[channel] = both_scopes(rows, navigation)
        for protocol, expected in published_nav[channel]['protocols'].items():
            verify(result[channel]['all']['protocols'][protocol] == expected, (channel, protocol))
    selection_dir = VALIDATION/'vehicle_center_selection_20261208_v1'
    result['center_compensation_selection'] = both_scopes(jsonl(selection_dir/'selection_by_task.jsonl.gz'), selection_comparison)
    for channel in CHANNELS:
        for scope in ('all', 'retained'):
            counts = result[channel][scope]['protocols']['combined']['S2_6']
            comparison = result['center_compensation_selection'][scope]['channels'][channel]['baseline']
            verify(comparison == dict(correct=counts['positive_selected_correct'], covered=counts['positive_target_in_visible_map'],
                                      false_selection=counts['negative_false_selection']), (channel, scope, 'compensation'))
    result['map_ablation'] = both_scopes(jsonl(map_dir/'cases.jsonl'), map_ablation)
    map_archive = read_json(statistics/'map_constraints_dev_full_001/report.json')['conditions']
    for condition, item in result['map_ablation']['all']['conditions'].items():
        for metric, archived in [('route_generated', 'route_generated'), ('full_lane_legal', 'full_lane_legal_all_queries'),
                                 ('full_road_legal', 'full_road_legal_all_queries'), ('static_rectangle_legal', 'static_rectangle_legal_among_routes')]:
            verify(item[metric] == map_archive[condition][archived]['count'], (condition, metric))
    archive = read_json(APPROACH/'summary.json')
    result['historical_approach'] = both_scopes(jsonl(APPROACH/'queries.jsonl'), lambda rows: historical_approach(rows, archive['counts']))
    verify(result['historical_approach']['all']['counts'] == archive['counts'], 'historical approach')
    planning_dir = VALIDATION/'vehicle_center_planning_20261208_v1'
    result['center_compensation_approach'] = both_scopes(jsonl(planning_dir/'planning_by_task.jsonl.gz'), approach_comparison)
    planning_archive = read_json(planning_dir/'summary.json')['metrics']
    for arm in ARMS:
        calculated = result['center_compensation_approach']['all']['arms'][arm]
        verify(all(calculated[key] == planning_archive[arm][key] for key in planning_archive[arm]
                   if key != 'candidate_target_covered'), (arm, 'approach'))
    follow_input = ROOT/'dataset/processed/follow_rule_20261124_v3/method_inputs.jsonl'
    task_scene = {x['task_id']:x['scene'] for x in jsonl(follow_input)}
    follow_dirs = {'historical': VALIDATION/'follow_rule_20261124_v3', **{
        name: VALIDATION/'vehicle_center_follow_20261208_v1'/name for name in ARMS}}
    result['follow'] = {}
    for name, directory in follow_dirs.items():
        records = [dict(r, scene=task_scene[r['task_id']]) for r in jsonl(directory/'evaluation.jsonl')]
        result['follow'][name] = both_scopes(records, follow)
        summary = read_json(directory/'summary.json')
        computed = result['follow'][name]['all']
        verify(summary['all_candidate_statuses'] == computed['statuses'], name)
        verify(summary['certified_geometry_time_denominator'] == computed['certified_geometry_time_denominator'], name)
        verify(summary['trajectories_emitted'] == computed['certified_feasible']['predicted_trajectory_emitted'], name)
    paired_dir = ROOT/'outputs/reports/thesis_v7_metrics_20261127'
    result['paired_near20_localization'] = {}
    for archive in read_json(paired_dir/'paired_localization.json')['results']:
        key = f"{archive['baseline']}_vs_{archive['method']}_{archive['scope']}"
        summary = both_scopes(read_csv(paired_dir/f'paired_localization_{key}.csv'), paired_localization)
        for metric in ('paired_GT_observations', 'baseline_mean_m', 'method_mean_m', 'mean_paired_delta_m'):
            verify(math.isclose(summary['all'][metric], archive[metric], abs_tol=1e-9), (key, metric))
        result['paired_near20_localization'][key] = summary
    relation_dir = VALIDATION/'nuscenes_selected99_single8_local_v1/evaluation'
    result['selected99_relations'] = both_scopes([r for p in sorted(relation_dir.glob('scene-*.jsonl.gz'))
                                                  for r in jsonl(p)], relations)
    expected = sorted(read_json(relation_dir/'summary.json')['relations'], key=lambda r: (r['method'], r['scope'], r['kind']))
    for row, archive in zip(result['selected99_relations']['all']['conditions'], expected, strict=True):
        verify(row['counts'] == archive['counts'], (row['method'], row['scope'], row['kind']))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

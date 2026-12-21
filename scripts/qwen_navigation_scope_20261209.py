"""Reaggregate frozen Qwen and navigation outputs after removing road scenes."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil

from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory
from conceptgraph.vlm.qnext_20261124 import summarize

QWEN = PROJECT_ROOT / 'outputs/results/qwen/validation/iterations'
NUSCENES = PROJECT_ROOT / 'outputs/results/nuscenes'
DATA = PROJECT_ROOT / 'dataset/qwen'
STRUCT = PROJECT_ROOT / 'outputs/project_v2/thesis_completion_v1/semantic_dataset/structured_supervision_002'


def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def store(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def index(rows_, key):
    indexed = {row[key]: row for row in rows_}
    assert len(indexed) == len(rows_)
    return indexed


def removed_scenes(rows_, excluded, key):
    return dict(sorted(Counter(row[key] for row in rows_ if row[key] in excluded).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--excluded', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    excluded = set(args.excluded.read_text().split())
    assert len(excluded) == 30
    if shutil.disk_usage(PROJECT_ROOT).free < 20 * 2**30:
        raise OSError('Available disk below 20 GiB')
    out = experiment_directory('qwen', 'validation', args.run_id, create=True)
    shutil.copy2(__file__, out / 'source_snapshot.py')
    inputs = {}
    decisions = []

    def load(path):
        inputs[str(path.relative_to(PROJECT_ROOT))] = sha256(path.read_bytes()).hexdigest()
        return rows(path)

    def record(cohort, source_rows, policy):
        for row in source_rows:
            sample_id = row.get('sample_id', row.get('task_id', row.get('query_id')))
            scene = row.get('scene_id', row.get('scene'))
            decisions.append(dict(cohort=cohort, sample_id=sample_id, scene=scene,
                                  removed=bool(scene in excluded and policy(row))))

    structured = load(STRUCT / 'validation.jsonl')
    by_id = index(structured, 'sample_id')
    assert Counter(row['task'] for row in structured) == dict(candidate_rerank=180, object_attributes=243, query_parse=180)
    record('three_task_603', structured, lambda row: row['task'] == 'object_attributes')
    score_path = QWEN / 'paper_qwen_20261123_existing_outputs_v1/paper_qwen_20261123_request_scores.csv'
    inputs[str(score_path.relative_to(PROJECT_ROOT))] = sha256(score_path.read_bytes()).hexdigest()
    with score_path.open(encoding='utf-8-sig', newline='') as stream:
        score_rows = [row for row in csv.DictReader(stream) if row['cohort'] == 'three_task_historical']
    three = defaultdict(lambda: defaultdict(Counter))
    for row in score_rows:
        source = by_id[row['sample_id']]
        assert row['task'] == source['task'] and row['log_token'] == source['log_token']
        counter = three[row['model']][row['task']]
        removed = source['task'] == 'object_attributes' and source['scene_id'] in excluded
        counter.update(original=1, original_correct=row['model_correct'] == 'True',
                       kept=not removed, kept_correct=not removed and row['model_correct'] == 'True',
                       kept_format_valid=not removed and row['schema_valid'] == 'True')
    assert len(three) == 5 and all(sum(x['original'] for x in tasks.values()) == 603 for tasks in three.values())
    three_report = dict(variants=three, original_requests=len(structured), retained_requests=500,
        actual_crop_scenes_removed=removed_scenes([r for r in structured if r['task'] == 'object_attributes'], excluded, 'scene_id'),
        constructed_parse_nominal_scene_labels=removed_scenes([r for r in structured if r['task'] == 'query_parse'], excluded, 'scene_id'),
        image_classification_by_category={name: dict(Counter(r['response']['object_tag'] for r in structured
            if r['task'] == 'object_attributes' and (r['scene_id'] not in excluded or name == 'original'))) for name in ('original', 'retained')})

    real = load(DATA / 'qnext_20261124_v1/validation_full.jsonl')
    language = load(DATA / 'qnext_20261124_v1/language_seen_regression.jsonl')
    old_dev = load(DATA / 'real_graph_v003/development_holdout.jsonl')
    old_validation = load(DATA / 'real_graph_v003/validation.jsonl')
    assert index(real, 'sample_id').keys() == index(old_validation, 'sample_id').keys()
    assert index(real, 'sample_id').keys().isdisjoint(index(language, 'sample_id'))
    record('real_graph_171', real, lambda _: True)
    record('language_16', language, lambda _: False)
    record('development_holdout_108', old_dev, lambda _: True)
    original_requests = index(real + language, 'sample_id')
    accepted = {sample_id for sample_id, row in original_requests.items() if row.get('scene_id') not in excluded}
    rank_models = {}
    for variant in ('base', 'old_adapter', 'new_adapter', 'input_only_rule_v2'):
        path = QWEN / 'qnext_20261124_comparison_v1' / variant / 'raw_records.jsonl'
        rank_models[variant] = load(path)
    choice = load(QWEN / 'qwen_candidate_choice_20261208_v1/predictions.jsonl')
    for variant in sorted({row['variant'] for row in choice}):
        rank_models[variant] = [row for row in choice if row['variant'] == variant]
    for order in (1, 2, 3):
        root = QWEN / f'qwen_intent_graph_20261208_v{order}'
        for variant in ('qwen_intent_graph', 'qwen_intent_without_explicit_gate'):
            path = root / f'{variant}_predictions.jsonl'
            if path.exists():
                rank_models[f'{variant}_v{order}'] = load(path)
    real_metrics = {}
    ranking_ids = index(real, 'sample_id').keys()
    for variant, scores in rank_models.items():
        score_ids = index(scores, 'sample_id').keys()
        assert score_ids == ranking_ids or score_ids == original_requests.keys()
        real_metrics[variant] = dict(original=summarize(scores),
            retained=summarize([row for row in scores if row['sample_id'] in accepted]))
    coverage_rows = load(QWEN / 'qwen_candidate_coverage_audit_20261208_v1/by_request.jsonl')
    assert index(coverage_rows, 'sample_id').keys() == ranking_ids
    coverage = {}
    for scope, scope_ids in (('original', ranking_ids), ('retained', accepted)):
        retained = [row for row in coverage_rows if row['sample_id'] in scope_ids]
        scope_summary = {variant: Counter() for variant in ('top8', 'top16', 'full')}
        for row in retained:
            source = original_requests[row['sample_id']]
            is_fault = bool(source['controlled_fault'])
            positive = bool(source['official_positive'] and not is_fault)
            for variant, result in row['outputs'].items():
                scope_summary[variant].update(requests=1, positive=positive, covered=positive and result['covered'],
                    correct=result['correct'], no_target_false=not positive and not is_fault and result['selected'] is not None,
                    fault_selected=is_fault and result['selected'] is not None)
        coverage[scope] = dict(variants=scope_summary,
            diagnosis=Counter(row['miss_diagnosis'] for row in retained if row['miss_diagnosis']))
    real_report = dict(removed_scenes=removed_scenes(real, excluded, 'scene_id'), variants=real_metrics,
        coverage=coverage, dev_holdout=dict(requests=len(old_dev), removed=removed_scenes(old_dev, excluded, 'scene_id')))

    # Old checkpoints are fixed, so record their training provenance independently from re-evaluation.
    training = {}
    for name, path in {'three_task_training': STRUCT / 'train.jsonl',
            'qnext_training': DATA / 'qnext_20261124_v1/train.jsonl',
            'qnext_checkpoint_validation': DATA / 'qnext_20261124_v1/checkpoint_validation.jsonl',
            'historical_real_graph_training': DATA / 'real_graph_v003/train.jsonl'}.items():
        task_rows = load(path)
        training[name] = {task: dict(total=len(subset), removed_scenes=removed_scenes(subset, excluded, 'scene_id'))
            for task in sorted({row['task'] for row in task_rows})
            if (subset := [row for row in task_rows if row['task'] == task])}

    historical_path = NUSCENES / 'test/evaluation/query_metrics.jsonl.gz'
    retrieval = load(historical_path)
    unique_retrieval = {row['query_id']: row for row in retrieval}
    assert len(unique_retrieval) == 878
    record('historical_retrieval_878', list(unique_retrieval.values()), lambda _: True)
    old_retrieval = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in retrieval:
        for scope in ('original', 'retained') if row['scene'] not in excluded else ('original',):
            total = old_retrieval[row['cohort']][scope][row['method']]
            total.update(requests=1, positive=row['positive'], negative=not row['positive'],
                positive_correct=row['positive'] and row['correct'], negative_wrong=row['no_match_false_selection'],
                correct=row['correct'], candidate_covered=row['candidate_target_coverage'])

    legacy = load(NUSCENES / 'test/iterations/navstage2_20261124_v2/evaluation_only/queries.jsonl')
    planning = load(NUSCENES / 'validation/iterations/vehicle_center_planning_20261208_v1/planning_by_task.jsonl.gz')
    assert {(row['task_id'], row['scene']) for row in legacy} == {(row['task_id'], row['scene']) for row in planning}
    record('approach_81_historical', legacy, lambda _: True)
    record('approach_81_compensation', planning, lambda _: True)
    plan_report = {}
    for scope, skip in (('original', set()), ('retained', excluded)):
        legacy_scope = [row for row in legacy if row['scene'] not in skip]
        plan_scope = [row for row in planning if row['scene'] not in skip]
        legacy_keys = ['candidate_target_covered', 'selected_correct', 'predicted_route', 'official_body_safe',
            'control_valid', 'directed_route_valid', 'broad_terminal_geometry', 'reference_region_membership',
            'frozen_region_contract_success', 'broad_semantic_geometry_success']
        arm_keys = ['correct_target', 'body_clear', 'control_valid', 'terminal_2_to_8_m', 'correct_clear_near_route']
        by_arm = {}
        for arm in ('baseline', 'compensated'):
            subset = [row['arms'][arm] for row in plan_scope]
            by_arm[arm] = dict(route=sum(bool(row['predicted_rows']) for row in subset),
                statuses=Counter(row['status'] for row in subset), **{key: sum(bool(row[key]) for row in subset) for key in arm_keys})
        plan_report[scope] = dict(tasks=len(legacy_scope), scenes=len({r['scene'] for r in legacy_scope}),
            legacy={key: sum(bool(row[key]) for row in legacy_scope) for key in legacy_keys}, comparison=by_arm)
    plan_report['removed_scenes'] = removed_scenes(legacy, excluded, 'scene')

    follow = load(PROJECT_ROOT / 'dataset/processed/follow_rule_20261124_v3/method_inputs.jsonl')
    record('follow_12', follow, lambda _: True)
    assert not removed_scenes(follow, excluded, 'scene')
    follow_root = NUSCENES / 'validation/iterations/vehicle_center_follow_20261208_v1'
    follow_report = dict(tasks=len(follow), scenes=sorted({row['scene'] for row in follow}), results={})
    for arm in ('baseline', 'compensated'):
        evaluated = load(follow_root / arm / 'evaluation.jsonl')
        assert index(evaluated, 'task_id').keys() == index(follow, 'task_id').keys()
        follow_report['results'][arm] = {key: sum(bool(row[key]) for row in evaluated) for key in (
            'selected_identity_correct', 'predicted_trajectory_emitted', 'geometry_time_feasible',
            'trajectory_geometry_time_passed', 'joint_success', 'source_has_target')}
        follow_report['results'][arm]['status'] = Counter(row['method_status'] for row in evaluated)

    store(out / 'summary.json', dict(three_task=three_report, real_graph=real_report, training_provenance=training,
        historical_retrieval=old_retrieval, approach=plan_report, follow=follow_report))
    store(out / 'protocol.json', dict(excluded=sorted(excluded), original_models_fixed=True, model_calls=0,
        training=False, operation='filter frozen per-request evaluation by real nuScenes input scene; keep synthetic text and symbolic banks',
        inputs=inputs, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    with (out / 'sample_scope.jsonl').open('w') as stream:
        for row in decisions:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(out)


if __name__ == '__main__':
    main()

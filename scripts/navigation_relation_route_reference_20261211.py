"""Certify which tagged directional tasks have a feasible route using official geometry."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import shutil
from time import monotonic
from unittest.mock import patch

from shapely.geometry import shape

from conceptgraph.completion.reference_regions import RegionPolicy, load_reference_prior, make_context, object_polygon
from conceptgraph.project_paths import experiment_directory
from scripts.navigation_relation_route_ablation_20261211 import evaluate, planner
from scripts.navigation_relation_route_batch_20261211 import (
    ARMS, MAP_DIR, PADDINGS, annotations, cohort_tasks, run_selected,
)
from scripts.vehicle_center_navigation_20261208 import PLANNER, TASKS, VALIDATION, dump, jsonl, read_json, sha
from scripts.vehicle_center_selected99_20261208 import METADATA

REFERENCE_PADDING = PADDINGS['strict']


def candidate_inputs(source, boxes):
    # Objects use exact oriented official footprints in the GT-only reference.
    # Center and valid size are likewise official. Prediction arms are separate.
    objects = [dict(node_id=b['instance_token'], center=b['translation'], extent=b['size'],
                    category='official', annotation_token=b['token']) for b in boxes]
    indices = {o['node_id']: i for i, o in enumerate(objects)}
    assert len(indices) == len(objects)
    polygons = {b['instance_token']: object_polygon(b) for b in boxes}
    rear = source['rear_axle_pose']
    task = dict(scene=source['scene'], issue_frame_idx=source['frame_idx'], map_location=source['map_location'],
                sample_token=source['sample_token'], rear_axle_reference_world_pose=rear,
                rear_axle_yaw_rad=math.atan2(rear[1][0], rear[0][0]), initial_speed_mps=0., initial_steering_rad=0.,
                prediction_frame=dict(frame_idx=source['frame_idx'], camera_pose=source['camera_pose'], objects=objects))
    return task, indices, polygons


def filter_reachable(queries, labels, provenance, official, out, vehicle):
    priors = {}
    maps = {}
    frames = {}
    certificates = {}
    reachable = {}
    failures = Counter()
    for idx, query in enumerate(queries):
        tid, key = query['task_id'], (query['scene'], query['sample_token'])
        source = provenance[key]
        loc = source['map_location']
        if loc not in maps:
            maps[loc] = planner.MethodMap(loc)
            priors[loc] = load_reference_prior(loc)
            assert maps[loc].sha256 == priors[loc]['sha256']
        if key not in frames:
            task, indices, polygons = candidate_inputs(source, official[key[1]])
            _, road, lanes, obstacles = make_context(priors[loc], source, official[key[1]], RegionPolicy())
            frames[key] = task, indices, polygons, (road, lanes, polygons, obstacles)
        task, indices, polygons, context = frames[key]
        accepted = sorted(labels[tid]['acceptable_instances'])
        assert accepted and set(accepted).issubset(polygons)
        approaches = []
        # Each eligible official identity is tried independently at the original
        # start, with the exact same scene obstacles. No candidate is a predictor output.
        for identity in accepted:
            ref_key = key, identity
            if ref_key not in certificates:
                reference_task = dict(task, task_id=tid, instruction=query['query_text'])
                with patch.object(planner, 'prediction_polygon', side_effect=lambda o: polygons[o['node_id']]):
                    result = run_selected(reference_task, maps[loc], indices[identity], REFERENCE_PADDING)
                audit = evaluate(result, reference_task, {identity}, {identity: identity}, context, vehicle)
                certificates[ref_key] = audit
            result = certificates[ref_key]
            approaches.append(dict(instance_token=identity, status=result['status'],
                passed=result['correct_clear_near_route'], route_generated=result['route_generated'],
                body_clear=result['body_clear'], control_valid=result['control_valid'],
                terminal_2_to_8_m=result['terminal_2_to_8_m'], path_length_m=result.get('path_length_m'),
                planning_failures=sorted({a['failure'] or 'POST_PLANNING_VALIDATION' for a in result['planning_attempts']})))
        accepted_reachable = [r['instance_token'] for r in approaches if r['passed']]
        reachable[tid] = dict(task_id=tid, scene=key[0], sample_token=key[1], frame_idx=source['frame_idx'],
                              query=query['query_text'], accepted_instances=accepted,
                              reachable_instances=accepted_reachable, certified_reachable=bool(accepted_reachable),
                              reference_attempts=approaches)
        if (idx+1)%25 == 0 or idx+1 == len(queries):
            print(f"Reference {idx+1}/{len(queries)}, certified {sum(r['certified_reachable'] for r in reachable.values())}",
                  flush=True)
    with gzip.open(out / 'oracle_reference_by_target.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for ((scene, sample), target), evidence in certificates.items():
            record = dict(scene=scene, sample_token=sample, instance_token=target, **{
                k:v for k,v in evidence.items() if k not in {'task_id','scene'}})
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    for r in reachable.values():
        if r['certified_reachable']:
            continue
        detail = set()
        for attempt in r['reference_attempts']:
            if attempt['route_generated']:
                detail.update(k for k in ('body_clear','control_valid','terminal_2_to_8_m') if not attempt[k])
            else:
                detail.update(attempt['planning_failures'] or [attempt['status']])
        failures[' + '.join(sorted(detail))] += 1
    dump(out / 'reference_by_query.json', list(reachable.values()))
    cohort = [r for r in reachable.values() if r['certified_reachable']]
    dump(out / 'certified_reachable_tasks_frozen.json', cohort)
    dump(out / 'reference_summary.json', dict(total_queries=len(queries), certified_queries=len(cohort),
         certified_scene_count=len({r['scene'] for r in cohort}), distinct_target_attempts=len(certificates),
         no_certificate_reasons=failures, cohort_sha256=sha(out / 'certified_reachable_tasks_frozen.json')))
    return cohort


def recompute(case_file, cohort, out):
    selected = {c['task_id']: c for c in cohort}
    metric = defaultdict(Counter)
    paired = defaultdict(Counter)
    same_case = set()
    short = []
    with gzip.open(case_file, 'rt', encoding='utf-8') as stream:
        for record in map(json.loads, stream):
            tid = record['task_id']
            if tid not in selected:
                continue
            reference = selected[tid]
            assert record['label_group'] == 'positive' and record['scene'] == reference['scene']
            assert record['accepted_instances'] == reference['accepted_instances']
            same_case.add(tid)
            out_case = dict(task_id=tid, scene=reference['scene'], frame_idx=reference['frame_idx'],
                            query=reference['query'], reference_reachable_targets=reference['reachable_instances'], arms={})
            for p in PADDINGS:
                out_case['arms'][p] = {}
                for a in ARMS:
                    evidence = record['arms'][p][a]
                    counts = metric[p,a]
                    counts.update(tasks=1, selected=int(evidence['retrieval_source_node'] is not None),
                        selected_correct=int(evidence['retrieval_correct']), routes_generated=int(evidence['route_generated']),
                        correct_target_routes_generated=int(evidence['route_generated'] and evidence['retrieval_correct']),
                        body_clear=int(evidence['body_clear']), control_valid=int(evidence['control_valid']),
                        terminal_near=int(evidence['terminal_2_to_8_m']), routes_correct=int(evidence['correct_clear_near_route']),
                        matched_reference_reachable_target=int(evidence['retrieval_identity'] in reference['reachable_instances']),
                        passed_to_planner=int(bool(evidence['semantic_candidates'])),
                        issued_wrong_target_route=int(evidence['route_generated'] and not evidence['retrieval_correct']))
                    if evidence['retrieval_correct'] and not evidence['correct_clear_near_route']:
                        if evidence['route_generated']:
                            reason = '+'.join(k for k in ('body_clear','control_valid','terminal_2_to_8_m') if not evidence[k])
                        else:
                            reasons = {a['failure'] or 'POST_PLANNING_VALIDATION' for a in evidence['planning_attempts']}
                            reason = '+'.join(sorted(reasons)) or evidence['status']
                        counts[f'correct_target_failure/{reason}'] += 1
                    out_case['arms'][p][a] = {k:evidence.get(k) for k in (
                        'status', 'retrieval_source_node', 'retrieval_identity', 'retrieval_correct',
                        'route_generated', 'correct_clear_near_route', 'path_length_m')}
                a,b = [out_case['arms'][p][a]['correct_clear_near_route'] for a in ARMS]
                paired[p].update(both=int(a and b), only_with_edges=int(a and not b),
                                 only_without_edges=int(b and not a), neither=int(not a and not b))
            short.append(out_case)
    assert same_case == set(selected)
    dump(out / 'reachable_case_results.json', short)
    with (out / 'reachable_case_results.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['task_id','scene','frame_idx','query','strict_with','strict_without','relaxed_with','relaxed_without'])
        for r in short:
            writer.writerow([r[k] for k in ('task_id','scene','frame_idx','query')] + [
                int(r['arms'][p][a]['correct_clear_near_route']) for p in PADDINGS for a in ARMS])
    return dict(metrics={p:{a:metric[p,a] for a in ARMS} for p in PADDINGS}, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='navigation_relation_route_gt_reachable_20261211_v1')
    args = parser.parse_args()
    start = monotonic()
    batch = VALIDATION / 'navigation_relation_route_batch_20261211_v1'
    batch_cases = batch / 'by_task.jsonl.gz'
    poses_path = batch / 'pose_and_frame_provenance.json'
    labels_path = TASKS / 'evaluation_only/task_labels.jsonl'
    frozen_scenes = VALIDATION / 'selected69_range50_20261210_v1/protocol.json'
    vehicle_manifest = PLANNER / 'manifest.json'
    labels = {r['task_id']:r for r in jsonl(labels_path)}
    queries = [q for q in cohort_tasks(set(read_json(frozen_scenes)['kept_scenes']), labels) if q['label_group'] == 'positive']
    assert len(queries) == 215
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    (out/'source_snapshot').mkdir()
    script = Path(__file__)
    sources = [script, Path(planner.__file__), script.with_name('navigation_relation_route_batch_20261211.py'),
               script.with_name('navigation_relation_route_ablation_20261211.py')]
    for s in sources:
        shutil.copy2(s, out / 'source_snapshot' / s.name)
    source_files = [poses_path, labels_path, frozen_scenes, vehicle_manifest, TASKS/'method_tasks.jsonl',
                    METADATA/'sample_annotation.json', *sorted(MAP_DIR.glob('*.json'))]
    dump(out / 'reference_protocol.json', dict(
        task_ids=[q['task_id'] for q in queries], selection='all scorable positive directional tasks; no prediction outcomes used',
        reference='any officially acceptable target has a witnessed valid timed approach from the original rear axle',
        planner_policy=planner.POLICY, clearance_padding_m=REFERENCE_PADDING, vehicle=read_json(vehicle_manifest)['vehicle'],
        obstacles='all official sample boxes exact oriented projected footprint; same map and original rear axle at rest',
        audit='independent road, lane and collision checks, independent control integration, all 21 terminal poses 2–8m from same official target',
        inference_input_distinction='GT only in reference witness; reuse sealed prediction arms unchanged only after freezing cohort',
        expectation='failure to obtain a witness is unconfirmed reachability rather than a declaration of impossibility',
        maximum_expected_artifact_bytes=100_000_000, expected_budget_s=1200,
        source_sha256={str(p):sha(p) for p in sources}, independent_input_sha256={str(p):sha(p) for p in source_files}))
    poses = {(p['scene'], p['sample_token']):p for p in read_json(poses_path)}
    official = annotations({q['sample_token'] for q in queries})
    cohort = filter_reachable(queries, labels, poses, official, out, read_json(vehicle_manifest)['vehicle'])
    summary = read_json(out/'reference_summary.json')
    summary.update(recompute(batch_cases, cohort, out), original_batch_cases_sha256=sha(batch_cases),
                   seconds=monotonic()-start)
    dump(out/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

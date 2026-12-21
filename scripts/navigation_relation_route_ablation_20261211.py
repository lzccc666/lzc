"""Replay fixed approach commands with and without single8 direction filtering."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
from time import monotonic
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from conceptgraph.completion.navigation_diagnostics import to_nodes
from conceptgraph.completion.reference_reachability_audit import audit_body_rows, audit_control_rows
from conceptgraph.navigation import navstage2_20261124 as planner, single8_task_20261125 as single8
from conceptgraph.navigation.semantic import parse_navigation_query, rank_candidate_targets
from conceptgraph.nuscenes.benchmark_ground_truth import associate_nodes
from conceptgraph.project_paths import experiment_directory, resolve_project_path
from scripts.vehicle_center_navigation_20261208 import (
    NAVBENCH, OFFSETS, PLANNER, VALIDATION, dump, jsonl, load_frames, prepare_planning_tasks,
    read_json, sha,
)

ARMS = ('with_edges', 'without_edges')
EVIDENCE_POLICY = dict(enabled=True, minimum_observations=3, minimum_lidar_pixels=5,
                       minimum_depth_support_fraction=.4)


def candidates(task, payload):
    frame = task['prediction_frame']
    objects = frame['objects']
    pose = np.asarray(frame['camera_pose'])
    parsed = parse_navigation_query(task['instruction'], 8.)
    direction = single8.parse_query(task['instruction'])
    assert direction['supported'] and direction['relation'] in single8.INCLUDES
    assert parsed.requires_static == direction['requires_static'] and parsed.relation is not None
    without_direction = replace(parsed, relation=None)
    without_direction.vehicle_heading_xy = pose[:2, 2]
    ranked = rank_candidate_targets(
        without_direction,
        to_nodes(objects), [], pose[:2, 3], .55, .3, .25, evidence_policy=EVIDENCE_POLICY,
    )
    ids = {str(i): node_id for i, node_id in payload['relation_node_registry'].items()}
    edges = [dict(e, source=ids[str(e['source'])], target=ids[str(e['target'])]) for e in payload['edges']]
    anchors = [o['node_id'] for o in objects if o['category'] in direction['anchor_categories']]
    witnesses = {}
    for candidate in ranked:
        target = objects[candidate.node_id]['node_id']
        evidence = []
        for anchor in anchors:
            matched, edge = single8.pair_matches(edges, target, anchor, direction['relation'])
            if matched:
                evidence.append(edge)
        if evidence:
            witnesses[target] = evidence
    return dict(with_edges=[c for c in ranked if objects[c.node_id]['node_id'] in witnesses],
                without_edges=ranked), witnesses, anchors, len(edges), direction['relation']


def evaluate(result, task, accepted, identities, context, vehicle):
    identity = identities.get(result['selected_node_id'])
    states = result['predicted_rows']
    body_clear = control_valid = terminal_near = False
    if states:
        road, lanes, footprints, obstacles = context
        body_clear = not audit_body_rows(states, vehicle, road, lanes, obstacles)
        control_valid = not audit_control_rows(states, vehicle, np.asarray(task['rear_axle_reference_world_pose']))
        hold = states[-21:]
        points = [Point(row['state']['x'], row['state']['y']) for row in hold]
        terminal_near = len(hold) == 21 and any(
            all(2.0 <= footprints[k].distance(p) <= 8.0 for p in points)
            for k in accepted.intersection(footprints)
        )
    correct = identity in accepted
    first = next(iter(result['semantic_candidates']), {})
    return dict(
        assigned_identity=identity, correct_target=correct, top_ranked_correct=identities.get(first.get('node_id')) in accepted,
        route_generated=bool(states), body_clear=body_clear, control_valid=control_valid, terminal_2_to_8_m=terminal_near,
        correct_clear_near_route=bool(correct and body_clear and control_valid and terminal_near),
        accepted_target_in_ranked_candidates=any(identities.get(c['node_id']) in accepted for c in result['semantic_candidates']),
        **result,
    )


def replay(prepared_tasks, frames_by_sample, out, audit_inputs, vehicle):
    maps = {}
    totals = {arm: Counter() for arm in ARMS}
    pairs = Counter()
    with gzip.open(out / 'by_task.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for index, task in enumerate(prepared_tasks):
            tid, scene, loc = task['task_id'], task['scene'], task['map_location']
            if loc not in maps:
                maps[loc] = planner.MethodMap(loc)
            payload = frames_by_sample[scene, task['sample_token']]['methods']['S2_6']
            variants, witnesses, anchors, edge_count, relation = candidates(task, payload)
            # Plan one frozen ranked list per arm. Share a plan only when the two
            # lists are exactly identical, to avoid machine-time differences.
            results = {}
            if variants[ARMS[0]] == variants[ARMS[1]]:
                with patch.object(planner, 'semantic_candidates', return_value=variants[ARMS[0]]):
                    shared_result = planner.run_task(task, maps[loc])
                results = dict.fromkeys(ARMS, shared_result)
            else:
                for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
                    with patch.object(planner, 'semantic_candidates', return_value=variants[arm]):
                        results[arm] = planner.run_task(task, maps[loc])
            accepted, identities, context = audit_inputs(task, maps[loc], any(r['predicted_rows'] for r in results.values()))
            evidence = {arm: evaluate(result, task, accepted, identities, context, vehicle)
                        for arm, result in results.items()}
            for arm, arm_result in evidence.items():
                totals[arm].update(tasks=1, candidates=int(bool(variants[arm])), candidate_count=len(variants[arm]),
                                   **{k: int(arm_result[k]) for k in
                                      ('top_ranked_correct', 'accepted_target_in_ranked_candidates', 'correct_target', 'route_generated',
                                       'body_clear', 'control_valid', 'terminal_2_to_8_m', 'correct_clear_near_route')})
            a, b = (evidence[name] for name in ARMS)
            pairs.update(candidate_list_changed=int(variants['with_edges'] != variants['without_edges']),
                         selected_node_changed=int(a['selected_node_id'] != b['selected_node_id']),
                         route_changed=int(a['predicted_rows'] != b['predicted_rows']),
                         with_edges_only_joint=int(a['correct_clear_near_route'] and not b['correct_clear_near_route']),
                         without_edges_only_joint=int(b['correct_clear_near_route'] and not a['correct_clear_near_route']))
            record = dict(task_id=tid, scene=scene, frame_idx=task['issue_frame_idx'], sample_token=task['sample_token'],
                          instruction=task['instruction'], relation=relation, stored_edge_count=edge_count,
                          front_object_count=len(task['prediction_frame']['objects']), anchors=anchors, pair_witnesses=witnesses,
                          accepted_instances=sorted(accepted), arms=evidence)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            print(tid, record['front_object_count'], [len(variants[x]) for x in ARMS],
                  [evidence[x]['status'] for x in ARMS], flush=True)
    return totals, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='navigation_relation_route_ablation_20261211_v1')
    args = parser.parse_args()

    begun = monotonic()
    cohort_path = VALIDATION / 'selected69_range50_20261210_v1/protocol.json'
    offset_protocol_path = OFFSETS / 'protocol.json'
    method_path = PLANNER / 'method_inputs.jsonl'
    manifest_path = PLANNER / 'manifest.json'
    labels_path = NAVBENCH / 'evaluation_only/conditional_reference_labels.jsonl'
    certs_path = NAVBENCH / 'evaluation_only/certificates.jsonl'
    cohort = set(read_json(cohort_path)['kept_scenes'])
    inputs = {r['scene']: r for r in read_json(offset_protocol_path)['scene_inputs']}
    manifest = read_json(manifest_path)
    truth_inputs = {resolve_project_path(p): h for p, h in manifest['evaluation_only_sha256'].items()}
    assert all(sha(path) == expected for path, expected in truth_inputs.items())
    official_path = next(p for p in truth_inputs if p.name == 'evaluation_only_frames.jsonl')
    retained = [t for t in jsonl(method_path) if t['scene'] in cohort]
    tasks = [t for t in retained if single8.parse_query(t['instruction'])['relation'] in single8.INCLUDES]
    assert len(retained) == 67 and len(tasks) == 10
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    sources = [Path(__file__).resolve(), Path(planner.__file__), Path(single8.__file__),
               Path(__file__).with_name('vehicle_center_navigation_20261208.py').resolve()]
    for source in sources:
        shutil.copy2(source, snapshot / source.name)
    labels = {r['task_id']: r for r in jsonl(labels_path)}
    certs = {r['certificate_id']: r for r in jsonl(certs_path)}
    official = {(r['scene'], r['frame_idx']): r['objects'] for r in jsonl(official_path)}
    scenes = sorted({t['scene'] for t in tasks})
    dump(out / 'protocol.json', dict(
        task_ids=[t['task_id'] for t in tasks], frozen_approach_queries=len(retained), directional_queries=len(tasks),
        arms=dict(with_edges='S2_6 stored 12 m single8 edges with a visible anchor of the requested category',
                  without_edges='skip only directional requirement, no geometric direction fallback'),
        inputs=dict(front_visible_nodes='unchanged original approach input', pose='original known rear axle pose, zero speed and steer',
                    selection='original approach parser/category/static/depth/range/rank, recomputed once with relation=None then filter by edges',
                    planner_policy=planner.POLICY, seed=planner.POLICY['seed'], successful_path='correct target, body and controls pass, terminal hold 2-8m from accepted target'),
        plan_time_budget_s=180, maximum_expected_artifact_bytes=5_000_000,
        input_sha256={str(p): sha(p) for p in [cohort_path, offset_protocol_path, method_path, manifest_path, labels_path, certs_path, *truth_inputs]},
        source_sha256={str(p): sha(p) for p in sources}, scenes={s:inputs[s]['paths']['frames'] for s in scenes}))
    frames = list(load_frames(tasks, inputs))
    frames_by_sample = {(f['scene'], f['sample_token']): f for f in frames}
    contexts = {}

    def audit_inputs(task, common_map, needs_context):
        tid, scene = task['task_id'], task['scene']
        label = labels[tid]
        accepted = set(label['source_query']['accepted_instance_tokens'])
        mapping = associate_nodes(task['prediction_frame']['objects'], official[scene, task['issue_frame_idx']],
                                  maximum_distance_m=3.0, ambiguity_margin_m=.5)['matches']
        identities = {m['node_id']: m['instance_token'] for m in mapping}
        context = None
        if needs_context:
            artifact = certs[label['certificate_ids'][0]]['artifacts']['static_context']
            path = resolve_project_path(artifact['path'])
            if path not in contexts:
                if 'sha256' in artifact:
                    assert sha(path) == artifact['sha256']
                src = read_json(path)
                footprints = {o['instance_token']: shape(o['polygon_geojson']) for o in src['objects']}
                contexts[path] = (shape(src['drivable_geojson']), shape(src['lane_union_geojson']), footprints,
                                  unary_union(list(footprints.values())))
            context = contexts[path]
        return accepted, identities, context

    totals, pairs = replay(prepare_planning_tasks(tasks, frames), frames_by_sample, out, audit_inputs, manifest['vehicle'])
    summary = dict(tasks=len(tasks), scenes=scenes, all_retained_approach_tasks=len(retained), arms=totals,
                   paired=pairs, seconds=monotonic() - begun)
    dump(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

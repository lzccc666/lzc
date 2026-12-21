"""Replay original S2_6 retrieval into the same approach planner for both relation arms."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
import shutil
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from shapely.geometry import shape

from conceptgraph.completion import nu_task_replay_20261125 as retrieval
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.completion.reference_regions import RegionPolicy, load_reference_prior, make_context
from conceptgraph.navigation import reference_guided_vehicle as guided, vehicle_geometry
from conceptgraph.project_paths import experiment_directory
from conceptgraph.scenegraph import relation_single8_20261125 as relation_edges
from scripts.navigation_relation_route_ablation_20261211 import evaluate, planner, single8
from scripts.navigation_relation_route_retrieval_pilot_20261211 import annotations, build_provenance
from scripts.vehicle_center_navigation_20261208 import OFFSETS, PLANNER, TASKS, VALIDATION, dump, jsonl, load_frames, read_json, sha
from scripts.vehicle_center_selected99_20261208 import DATA, METADATA

ARMS = ('with_edges', 'without_edges')
PADDINGS = dict(strict=.05, relaxed=0.)
HISTORICAL = VALIDATION / 'nu_task_selected99_20261126_retrieval_local_v1'
MAP_DIR = DATA.parents[1] / 'nuscenes_map_expansion/expansion'


def cohort_tasks(cohort, labels):
    def group(label):
        return ('positive' if label['positive'] else 'negative') if label['label_status'] == 'scorable' else 'pending'

    tasks = sorted((dict(t, label_group=group(labels[t['task_id']]))
                    for t in jsonl(TASKS / 'method_tasks.jsonl') if t['scene'] in cohort
                    and single8.parse_query(t['query_text'])['relation'] in single8.INCLUDES),
                    key=lambda t: (t['label_group'] != 'positive', t['scene'], t['original_frame_idx'], t['task_id']))
    assert Counter(t['label_group'] for t in tasks) == dict(positive=215, negative=477, pending=20)
    assert len({t['task_id'] for t in tasks}) == len(tasks)
    return tasks


def select_pair(task, frame):
    front = frame['views']['CAM_FRONT']
    pose = np.asarray(front['camera_pose'])
    payload = frame['methods']['S2_6']
    predictions = payload['predictions']
    scope = retrieval.POLICY['scopes'][task['protocol']]
    records = [r for r in payload['nodes'] if any(retrieval.visible(r['center_world_m'], frame['views'][c]) for c in scope)]
    text = task['instruction']
    args = (task['protocol'], text, records, predictions, pose, frame['frame_idx'], frame['render_timestamp_s'])
    baseline = single8.select(*args)
    query = single8.parse_query(text)
    assert query['supported'] and query['relation'] in single8.INCLUDES
    # The ordinary selector still owns categories, ranking and every other
    # condition. Skip the direction plus its dependent anchor requirement.
    removed = dict(query, relation=None)
    with patch.object(single8, 'parse_query', return_value=removed), patch.object(
        relation_edges, 'build_edges_from_centers', return_value=[]
    ):
        disabled = single8.select(*args)
    return dict(with_edges=baseline, without_edges=disabled), records, predictions, scope


def geometry_available(obj):
    return (obj.get('extent') is not None and len(obj['extent']) == 3
            and np.isfinite(obj['center']).all()
            and np.isfinite(obj['extent']).all() and np.all(np.asarray(obj['extent']) > 0))


def planning_input(task, records, predictions, selections):
    visible = []
    index = {}
    for record in records:
        original = record['original_index']
        obj = predictions[original]
        assert record['node_id'] == obj['node_id']
        if not geometry_available(obj):
            continue
        index[original] = len(visible)
        visible.append(obj)
    selected = {arm: sel['selected_original_index'] for arm, sel in selections.items()}
    return (dict(task, prediction_frame=dict(task['prediction_frame'], objects=visible, edges=[])),
            {arm: index.get(i) for arm, i in selected.items()}, len(records) - len(visible))


def run_selected(task, common_map, chosen_index, padding):
    # Only the retrieved first target enters the unchanged approach planner.
    # Full joint route ranking cannot swap that target for a nearer other object.
    selection = [SimpleNamespace(node_id=chosen_index, score=1.)]
    with ExitStack() as stack:
        stack.enter_context(patch.object(planner, 'semantic_candidates', return_value=selection))
        if padding != PADDINGS['strict']:
            original_footprint = vehicle_geometry.footprint_polygon
            original_sweep = vehicle_geometry.swept_body_polygon

            def footprint(state, spec, padding_m):
                return original_footprint(state, spec, padding)

            def sweep(before, after, spec, padding_m):
                return original_sweep(before, after, spec, padding)

            stack.enter_context(patch.object(planner, 'footprint_polygon', side_effect=footprint))
            stack.enter_context(patch.object(guided, 'footprint_polygon', side_effect=footprint))
            stack.enter_context(patch.object(guided, 'swept_body_polygon', side_effect=sweep))
        result = planner.run_task(task, common_map)
    assert not result['predicted_rows'] or result['selected_prediction_index'] == chosen_index
    return result


def unavailable(task, reason):
    return dict(task_id=task['task_id'], scene=task['scene'], frame_idx=task['issue_frame_idx'],
                status=reason, selected_node_id=None, selected_prediction_index=None, selected=None,
                semantic_candidates=[], planning_attempts=[], predicted_rows=[])


def counters():
    return dict(tasks=0, selected=0, selected_correct=0, selected_false_on_negative=0,
                selected_without_geometry=0, passed_to_planner=0, routes_generated=0,
                body_clear=0, control_valid=0, terminal_near=0, routes_wrong_target=0,
                routes_correct=0, routes_on_negative=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='navigation_relation_route_batch_20261211_v1')
    parser.add_argument('--cohort', choices=('all', 'smoke'), default='all')
    args = parser.parse_args()
    start = monotonic()
    cohort_path = VALIDATION / 'selected69_range50_20261210_v1/protocol.json'
    selected_protocol = OFFSETS / 'protocol.json'
    scene_manifest = DATA / 'manifest.json'
    vehicle_manifest = PLANNER / 'manifest.json'
    truth_path = TASKS / 'evaluation_only/frame_truth.jsonl'
    label_path = TASKS / 'evaluation_only/task_labels.jsonl'
    labels = {r['task_id']: r for r in jsonl(label_path)}
    tasks = cohort_tasks(set(read_json(cohort_path)['kept_scenes']), labels)
    if args.cohort == 'smoke':
        tasks = [t for t in tasks if t['label_group'] == 'positive' and t['scene'] in {'scene-0012', 'scene-0013', 'scene-0016'}]
        assert len(tasks) == 26
    scenes = sorted({t['scene'] for t in tasks})
    inputs = {r['scene']: r for r in read_json(selected_protocol)['scene_inputs']}
    requests = {}
    for scene in read_json(scene_manifest)['scenes']:
        if scene['scene'] in scenes:
            path = Path(scene['request'])
            assert sha(path) == scene['request_sha256']
            requests[scene['scene']] = path
    assert shutil.disk_usage(DATA).free >= 20 * 1024**3
    out = experiment_directory('nuscenes', 'validation', args.run_id, create=True)
    (out / 'source_snapshot').mkdir()
    sources = [Path(__file__), Path(planner.__file__), Path(guided.__file__), Path(single8.__file__),
               Path(relation_edges.__file__), Path(__file__).with_name('navigation_relation_route_retrieval_pilot_20261211.py'),
               Path(__file__).with_name('navigation_relation_route_ablation_20261211.py')]
    for p in sources:
        shutil.copy2(p, out / 'source_snapshot' / p.name)
    historic_paths = [HISTORICAL / s / name for s in scenes for name in ('evaluation.jsonl', 'method_predictions.jsonl')]
    input_paths = [cohort_path, selected_protocol, scene_manifest, vehicle_manifest, truth_path, label_path,
                   TASKS / 'method_tasks.jsonl', *requests.values(), *historic_paths, *sorted(MAP_DIR.glob('*.json')),
                   *[METADATA / n for n in ('ego_pose.json', 'calibrated_sensor.json', 'sample_annotation.json', 'log.json')]]
    dump(out / 'protocol.json', dict(
        cohort=args.cohort, task_ids=[t['task_id'] for t in tasks], label_counts=Counter(t['label_group'] for t in tasks),
        relation={'with_edges': 'unmodified S2_6 legacy/front or unified/front3 retrieval and its 12 m eight-direction reference',
                  'without_edges': 'same selector with directional filtering and dependent reference requirement disabled, no directional inference'},
        primary='all 215 scorable positive queries, including no selection and no geometry/route in denominator',
        supplemental='477 scorable negative queries and 20 unresolved queries separately',
        planning='first selected prediction only, all scope-visible valid measured obstacles as previous planner requires',
        clearance_padding_m=PADDINGS, planner_policy=planner.POLICY,
        audit='frozen retrieval identity + independent physical full-body sweep across same-sample official boxes, road and lanes; controls; 21 terminal poses at 2–8 m',
        target_motion='same original retrieval semantics (no confirmation gate); report estimate without injecting a planner requirement or truth',
        planned_budget_s=2400, artifact_budget_bytes=300_000_000,
        frame_inputs={s:inputs[s]['paths']['frames'] for s in scenes},
        input_sha256={str(p): sha(p) for p in input_paths}, source_sha256={str(p): sha(p) for p in sources}))
    print('Frozen', len(tasks), 'tasks in', len(scenes), 'scenes', flush=True)
    frames = list(load_frames(tasks, inputs))
    by_frame = {(f['scene'], f['sample_token']): f for f in frames}
    prepared, provenance, pose_error = build_provenance(tasks, by_frame, requests)
    truth = {(r['protocol'], r['scene'], r['original_frame_idx']): r['objects'] for r in jsonl(truth_path)}
    official = annotations({t['sample_token'] for t in tasks})
    dump(out / 'pose_and_frame_provenance.json', list(provenance.values()))
    metadata = {r['task_id']: r for r in tasks}
    histories = {}
    for scene in scenes:
        for filename, key in [('method_predictions.jsonl','infer'), ('evaluation.jsonl','eval')]:
            histories.update({(row['task_id'], key): row for row in jsonl(HISTORICAL / scene / filename)
                              if row['method'] == 'S2_6' and row['task_id'] in metadata})
    priors = {loc: load_reference_prior(loc) for loc in sorted({p['map_location'] for p in provenance.values()})}
    contexts, map_cache, matching, all_outcomes = {}, {}, {}, {}
    contexts_index = []
    context_dir = out / 'evaluation_only'
    context_dir.mkdir()
    vehicle = read_json(vehicle_manifest)['vehicle']
    totals = defaultdict(counters)
    failures = defaultdict(Counter)
    paired = defaultdict(Counter)
    shortlist = []
    path_rows = []
    with gzip.open(out / 'by_task.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for i, task in enumerate(prepared):
            tid, scene, sample, loc = (task[k] for k in ('task_id', 'scene', 'sample_token', 'map_location'))
            meta = metadata[tid]
            original = all_outcomes.get(tid)
            assert original is None
            label, group = labels[tid], meta['label_group']
            accepted = set(label['acceptable_instances'])
            selected, records, predictions, scope = select_pair(dict(task, protocol=meta['protocol']), by_frame[scene,sample])
            assert selected['with_edges'] == histories[tid,'infer']['inference'], tid
            key = meta['protocol'], scene, task['issue_frame_idx']
            if key not in matching:
                objects = truth[key]
                matches = object_frame_metrics([dict(category=r['category'], center=r['center_world_m']) for r in records],
                                               objects, threshold_m=3.)['matches']
                matching[key] = {records[m['prediction_index']]['original_index']: objects[m['truth_index']]['instance_token']
                                 for m in matches}
            identities = {predictions[k]['node_id']: v for k,v in matching[key].items()}
            assert accepted.issubset({o['instance_token'] for o in official[sample]}), tid
            selected_indices = {a: selected[a]['selected_original_index'] for a in ARMS}
            identities_selected = {a: matching[key].get(selected_indices[a]) for a in ARMS}
            assert identities_selected['with_edges'] == histories[tid,'eval']['selected_identity'], tid
            assert (identities_selected['with_edges'] in accepted if group == 'positive' else None) == histories[tid,'eval']['selected_correct']
            arms = {}
            planning_task, plan_indices, ignored = planning_input(task, records, predictions, selected)
            planned = {}
            for pad, clearance in PADDINGS.items():
                arms[pad] = {}
                order = ARMS if i % 2 == 0 else ARMS[::-1]
                for arm in order:
                    s = selected_indices[arm]
                    idx = plan_indices[arm]
                    if s is None:
                        result = unavailable(task, 'RETRIEVAL_' + selected[arm]['status'])
                    elif idx is None:
                        result = unavailable(task, 'SELECTED_PREDICTED_TARGET_HAS_NO_VALID_EXTENT')
                    else:
                        if loc not in map_cache:
                            map_cache[loc] = planner.MethodMap(loc)
                            assert map_cache[loc].sha256 == priors[loc]['sha256']
                        # Reuse exactly the same invocation for repeated queries
                        # selecting the same node in the same frame and scope.
                        plan_key = meta['protocol'], scene, sample, idx, pad
                        if plan_key not in planned:
                            planned[plan_key] = run_selected(planning_task, map_cache[loc], idx, clearance)
                        result = dict(planned[plan_key], task_id=tid)
                    states = result['predicted_rows']
                    if states and sample not in contexts:
                        c, road, lanes, obstacles = make_context(priors[loc], provenance[scene,sample],
                                                                 official[sample], RegionPolicy())
                        footprints = {o['instance_token']: shape(o['polygon_geojson']) for o in c['objects']}
                        contexts[sample] = road, lanes, footprints, obstacles
                        path = context_dir / f"{scene}_{task['issue_frame_idx']:04d}.json"
                        dump(path, c)
                        contexts_index.append(dict(scene=scene, sample=sample, path=str(path), sha256=sha(path)))
                    evidence = evaluate(result, task, accepted, identities, contexts.get(sample), vehicle)
                    evidence['retrieval_identity'] = identities_selected[arm]
                    evidence['retrieval_correct'] = identities_selected[arm] in accepted if group == 'positive' else None
                    evidence['retrieval_source_node'] = predictions[s]['node_id'] if s is not None else None
                    evidence['retrieval_estimated_motion'] = selected[arm]['selected_motion_evidence']['estimated'] if s is not None else None
                    evidence['retrieval_latest_observation_frame'] = predictions[s].get('last_seen_frame') if s is not None else None
                    arms[pad][arm] = evidence
                    counts = totals[group,pad,arm]
                    increments = dict(tasks=1, selected=s is not None, selected_correct=bool(evidence['retrieval_correct']),
                        selected_false_on_negative=group=='negative' and s is not None, selected_without_geometry=s is not None and idx is None,
                        passed_to_planner=idx is not None, routes_generated=bool(states), body_clear=evidence['body_clear'],
                        control_valid=evidence['control_valid'], terminal_near=evidence['terminal_2_to_8_m'],
                        routes_wrong_target=group=='positive' and bool(states) and not evidence['correct_target'],
                        routes_correct=evidence['correct_clear_near_route'], routes_on_negative=group=='negative' and bool(states))
                    for what, n in increments.items():
                        counts[what] += int(n)
                    if group == 'positive' and evidence['retrieval_correct']:
                        if not states:
                            why = result['status']
                            if result['planning_attempts']:
                                why += '/' + '+'.join(sorted({a['failure'] or 'POST_PLANNING_VALIDATION' for a in result['planning_attempts']}))
                        elif not evidence['correct_clear_near_route']:
                            why = '+'.join(k for k in ('body_clear','control_valid','terminal_2_to_8_m') if not evidence[k])
                        else:
                            why = 'JOINT_SUCCESS'
                        failures[pad,arm][why] += 1
                a, b = (arms[pad][arm] for arm in ARMS)
                a, b = a['correct_clear_near_route'], b['correct_clear_near_route']
                paired[group,pad]['both_correct'] += int(a and b)
                paired[group,pad]['only_with_edges_correct'] += int(a and not b)
                paired[group,pad]['only_without_edges_correct'] += int(b and not a)
                paired[group,pad]['neither_correct'] += int(not a and not b)
            record = dict(task_id=tid, scene=scene, sample_token=sample, frame_idx=task['issue_frame_idx'],
                          label_group=group, query=task['instruction'], protocol=meta['protocol'], scope=scope,
                          scope_objects=len(records), obstacles_without_geometry=ignored,
                          accepted_instances=sorted(accepted), retrieval=selected, arms=arms)
            if group == 'positive' and any(r['correct_clear_near_route'] for by_arm in arms.values() for r in by_arm.values()):
                outcome = {pad: {arm: dict(node_id=e['retrieval_source_node'], identity=e['retrieval_identity'],
                    target_correct=e['retrieval_correct'], route_generated=e['route_generated'],
                    route_correct=e['correct_clear_near_route'], path_length_m=e.get('path_length_m'))
                    for arm,e in by_arm.items()} for pad,by_arm in arms.items()}
                shortlist.append({k:record[k] for k in ('task_id','scene','sample_token','frame_idx','query','protocol')} | {'outcome':outcome})
                path_rows.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            all_outcomes[tid] = True
            if (i+1)%25==0 or i+1==len(tasks):
                n_positive = sum(t['label_group']=='positive' for t in tasks[:i+1])
                print(f"{i+1}/{len(tasks)} completed (positive {n_positive}); successful positive cases={len(shortlist)}", flush=True)
    dump(out / 'evaluation_context_index.json', contexts_index)
    with gzip.open(out / 'successful_routes.jsonl.gz','wt',encoding='utf-8') as stream:
        for row in path_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    dump(out / 'successful_cases.json', shortlist)
    with (out / 'successful_cases.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task_id','scene','frame_idx','query','strict_with','strict_without','relaxed_with','relaxed_without'])
        for row in shortlist:
            writer.writerow([row[k] for k in ('task_id','scene','frame_idx','query')] + [
                int(row['outcome'][pad][arm]['route_correct']) for pad in PADDINGS for arm in ARMS])
    summary = dict(tasks=len(tasks), scenes=scenes, baseline_retrieval_verified=len(all_outcomes),
        metrics={g:{p:{a:totals[g,p,a] for a in ARMS} for p in PADDINGS} for g in sorted({t['label_group'] for t in tasks})},
        paired={g:{p:paired[g,p] for p in PADDINGS} for g in sorted({t['label_group'] for t in tasks})},
        positive_correct_retrieval_outcomes={p:{a:failures[p,a] for a in ARMS} for p in PADDINGS},
        successful_cases=len(shortlist), pose_transform_max_error=pose_error,
        samples=len(provenance), independent_audit_contexts=len(contexts), seconds=monotonic()-start)
    dump(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

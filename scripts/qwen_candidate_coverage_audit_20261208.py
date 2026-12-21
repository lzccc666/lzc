"""Trace frozen Qwen validation misses to the source graph and candidate limit."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import monotonic

import numpy as np

from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory, resolve_project_path
from conceptgraph.vlm import qnext_20261124 as qnext
from conceptgraph.vlm.qnext_20261124_input_rule import rank_payload

SOURCE_GRAPH = 'one_to_one_depth_robust_motion'
BASELINE = dict(top8=8, top16=16, full=None)
RELATIONS = {'左侧': ('left_of', 1, 1), '右侧': ('right_of', 1, -1),
             '前方': ('in_front_of', 0, 1), '后方': ('behind', 0, -1)}


def frame_paths(tasks):
    frozen = json.loads((PROJECT_ROOT/'dataset/qwen/real_graph_v003/manifest.json').read_text())
    scenes = {row['scene_id'] for row in tasks}
    paths = {path.parent.name: (path, digest) for raw, digest in frozen['sources_sha256'].items()
             if (path := resolve_project_path(raw)).name == 'frames.jsonl' and path.parent.name in scenes}
    assert set(paths) == scenes
    return paths


def load_frames(tasks, paths):
    needed = {(row['scene_id'], row['frame_idx']) for row in tasks}
    frames = {}
    for scene, (path, expected) in paths.items():
        assert qnext.sha(path) == expected, scene
        for row in qnext.rows(path):
            key = scene, row['frame_idx']
            if key in needed:
                assert key not in frames
                frames[key] = row
    assert set(frames) == needed
    return frames


def original_observations(frame):
    """Reproduce the v003 prompt node schema and deterministic frame-local IDs."""
    pose = np.asarray(frame['camera_pose'])
    origin = pose[:2, 3]
    forward = pose[:2, 2]
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0]])
    objects = frame['predictions'][SOURCE_GRAPH]
    seed_text = f"real_graph003/{frame['scene']}/{frame['frame_idx']}"
    rng = np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:12], 16))
    def distance(obj):
        return float(np.linalg.norm(np.asarray(obj['center'][:2])-origin))
    order = sorted(range(len(objects)), key=lambda index: (distance(objects[index]), str(objects[index]['node_id'])))
    ids = rng.choice(np.arange(100, 999), len(order), replace=False)
    index_by_id, nodes = {}, []
    for index, node_id in zip(order, map(int, ids), strict=True):
        obj = objects[index]
        e = (obj.get('depth_evidence') or [{}])[-1]
        vec = np.asarray(obj['center'][:2]) - origin
        version = frame['frame_idx']+1
        nodes.append(dict(node_id=node_id, category=obj['category'], distance_m=round(distance(obj), 3),
            center_xy=[round(float(vec@forward), 3), round(float(vec@left), 3)], motion_state=obj['motion_state'],
            version=version, now_s=frame['camera_timestamp_s'],
            last_seen_s=obj['timestamp_s'] if obj['timestamp_s'] is not None else -1,
            evidence=dict(source=e.get('source', 'unknown'), version=version, observations=obj['num_detections'],
                          lidar_pixels=int(e.get('retained_pixels', 0)), support_fraction=float(e.get('support_fraction', 0)),
                          conflict=not bool(e.get('sufficient_support', False)))))
        index_by_id[node_id] = index
    return [nodes[i] for i in rng.permutation(len(nodes))], index_by_id


def model_payload(query, nodes, limit):
    requested = {cat for cat, word in qnext.WORDS.items() if word in query}
    ordered = sorted(nodes, key=lambda n: (n['category'] not in requested, n['distance_m'], n['node_id']))
    kept = {n['node_id'] for n in ordered[:limit]}
    values = [n for n in nodes if n['node_id'] in kept]
    edges = []
    direction = re.search(r'为参照，选择其(左侧|右侧|前方|后方)', query)
    if direction:
        relation, axis, sign = RELATIONS[direction[1]]
        for node in values:
            for anchor in values:
                dx = np.asarray(node['center_xy'])-anchor['center_xy']
                if node['node_id'] != anchor['node_id'] and dx[axis]*sign > 1 and np.linalg.norm(dx) <= 12:
                    edges.append(dict(source=node['node_id'], target=anchor['node_id'], relation=relation))
    return dict(query_text=query, candidate_nodes=values, relation_metadata=edges)


def bindings(frame, method):
    truth = frame['evaluation_only_official']
    return {match['prediction_index']: truth[match['truth_index']]['instance_token']
            for match in frame['metrics'][method]['matches']}


def miss_diagnosis(frame, accepted, candidates, full_ids):
    if full_ids:
        return 'top8_filtered'
    truth = [row for row in frame['evaluation_only_official'] if row['instance_token'] in accepted]
    assert set(row['instance_token'] for row in truth) == accepted
    near = min((float(np.linalg.norm(np.asarray(obj['center'][:2])-gt['center'][:2]))
                for obj in candidates for gt in truth if obj['category'] == gt['category']), default=None)
    if near is None:
        return 'no_same_category_in_graph'
    return 'same_category_outside_3m' if near > 3 else 'inside_3m_without_assigned_instance'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    qnext.disk_guard()
    source = qnext.DATA/'validation_full.jsonl'
    assert qnext.sha(source) == json.loads((qnext.DATA/'manifest.json').read_text())['files_sha256'][source.name]
    tasks = qnext.rows(source)
    assert len(tasks) == 171
    paths = frame_paths(tasks)
    out = experiment_directory('qwen', 'validation', args.run_id, create=True)
    shutil.copyfile(__file__, out/'source_snapshot.py')
    qnext.dump(out/'protocol.json', dict(input_sha256={str(source): qnext.sha(source),
        **{str(p): h for p, h in paths.values()}}, source_sha256=qnext.sha(__file__), buckets=BASELINE,
        rule_source='input-only frozen v2', label_source='frozen 171-row validation and original frame one-to-one binding',
        fault_inputs='unchanged in every arm', wall_s=600, output_budget_bytes=32*2**20, gpu_calls=0))
    start = monotonic()
    frames = load_frames(tasks, paths)
    all_observations = {key: original_observations(frame) for key, frame in frames.items()}
    previous_records = {r['sample_id']: r for r in qnext.rows(qnext.EVAL/'input_only_rule_v2/raw_records.jsonl')
                        if r['task'] == 'candidate_rerank'}
    totals, diagnoses, by_kind = defaultdict(Counter), Counter(), defaultdict(Counter)
    trace = []
    for row in tasks:
        key = row['scene_id'], row['frame_idx']
        frame, (nodes, index_by_id) = frames[key], all_observations[key]
        frozen_payload = qnext.payload(row)
        variants = {arm: model_payload(row['query_text'], nodes, limit) for arm, limit in BASELINE.items()}
        if row['controlled_fault']:
            variants = {arm: frozen_payload for arm in BASELINE}
        assert variants['top8'] == frozen_payload, row['sample_id']
        predicted = frame['predictions'][SOURCE_GRAPH]
        node_ids = {str(node_id): predicted[index]['node_id'] for node_id, index in index_by_id.items()}
        assert node_ids == row['predicted_identity_binding'], row['sample_id']
        original = bindings(frame, SOURCE_GRAPH)
        labels = {str(node_id): original[index] for node_id, index in index_by_id.items() if index in original}
        assert labels == row['official_match_binding_evaluation_only']
        accepted = set(row['official_acceptable_instances'])
        full_ids = {int(node_id) for node_id, gt in labels.items() if gt in accepted}
        ordinary = row['official_positive'] and not row['controlled_fault']
        missed = ordinary and not row['candidate_target_coverage']
        diagnosis = miss_diagnosis(frame, accepted, predicted, full_ids) if missed else None
        single_covered = bool(accepted.intersection(bindings(frame, 'single_frame').values())) if missed else None
        if missed:
            diagnoses[diagnosis] += 1
            by_kind[row['query_kind']][diagnosis] += 1
            if single_covered:
                diagnoses[f'{diagnosis}_covered_in_single_frame'] += 1
        result = {}
        for arm, payload in variants.items():
            answer = json.loads(rank_payload(payload))
            selected = answer['selected_node_id']
            if arm == 'top8':
                assert answer == previous_records[row['sample_id']]['normalized_output'], row['sample_id']
            covered = bool(full_ids.intersection(n['node_id'] for n in payload['candidate_nodes']))
            if ordinary and arm == 'top8':
                assert covered == row['candidate_target_coverage']
            correct = bool(ordinary and selected in full_ids)
            result[arm] = dict(candidate_count=len(payload['candidate_nodes']), covered=covered, selected=selected, correct=correct)
            totals[arm].update(requests=1, ordinary_positive=int(ordinary), covered=int(ordinary and covered), correct=int(correct),
                ordinary_missing_selected=int(ordinary and not covered and selected is not None),
                no_target_false=int(not row['official_positive'] and not row['controlled_fault'] and selected is not None),
                fault_selected=int(bool(row['controlled_fault']) and selected is not None))
        trace.append(dict(sample_id=row['sample_id'], query_kind=row['query_kind'], miss_diagnosis=diagnosis,
            target_covered_single_frame=single_covered, source_graph_node_count=len(nodes), outputs=result))
    assert totals['top8']['ordinary_positive'] == 95 and totals['top8']['covered'] == 36
    assert sum(1 for r in trace if r['miss_diagnosis']) == 59
    qnext.jsonl(out/'by_request.jsonl', trace)
    qnext.dump(out/'summary.json', dict(scored=len(trace), frames=len(frames), logs=len({r['log_token'] for r in tasks}),
        diagnosis=diagnoses, by_kind=by_kind, variants=totals, elapsed_s=monotonic()-start))
    print(out)


if __name__ == '__main__':
    main()

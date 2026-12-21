"""Add fixed eight-direction relations to the closed KITTI node evaluations."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np

from conceptgraph.completion import kitti_evaluate as original_object
from conceptgraph.completion.kitti_geometry import assignment, box_overlap, labels
from conceptgraph.completion.kitti_transfer import METHODS as OBJECT_METHODS
from conceptgraph.completion.nuscenes_full_20261125 import dump, now, rows, sha
from conceptgraph.completion.nuscenes_full_20261125_single8_evaluate import edge_counts, scores
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory
from conceptgraph.scenegraph.relation_single8_20261125 import build_edges_from_centers

TRACKING = experiment_directory("kitti", "validation", "kitti_local_all_20261125_tracking_v1")
OBJECT = experiment_directory("kitti", "validation", "kitti_object_all_20261125_v3")
OUTPUT_ID = "kitti_single8_local_regression_v1"
MAX_SECONDS = 15 * 60
MAX_BYTES = 128 * 2**20


def fact_set(nodes, heading):
    return {(str(edge["source"]), edge["relation"], str(edge["target"]))
            for edge in build_edges_from_centers(nodes, heading)}


def camera_xy(center):
    x, _, z = center
    return z, -x


def graph_tracking(frame):
    heading = frame["camera_forward_world_xy"]
    return {
        method: sorted(fact_set(
            [dict(id=prediction["node_id"], center=prediction["center"]) for prediction in predictions],
            heading,
        ))
        for method, predictions in frame["predictions"].items()
    }


def graph_object(frame):
    result = {}
    for method in OBJECT_METHODS:
        nodes = [
            dict(id=row["prediction_index"], center=camera_xy(row["methods"][method]["center_camera0"]))
            for row in frame["predictions"]
            if row["category"] in original_object.PRIMARY + ["bicycle"] and
            row["methods"][method]["center_camera0"] is not None
        ]
        result[method] = sorted(fact_set(nodes, (1, 0)))
    return result


def object_bindings(frame_predictions, truth, category, method):
    eligible = []
    ignored = []
    for row in truth:
        label = original_object.CATEGORIES.get(row["category"])
        if label == category and 1 < row["center_camera0"][2] < 65:
            eligible.append(dict(row, evaluation_category=category))
        elif (row["category"] == "DontCare" or label == category or
              (category == "car" and row["category"] == "Van") or
              (category == "pedestrian" and row["category"] == "Person_sitting")):
            ignored.append(row)
    predictions = [dict(row, evaluation_category=category) for row in frame_predictions
                   if row["category"] == category]
    matched_2d = {i for i, _ in assignment(predictions, eligible)}
    valid = []
    for i, row in enumerate(predictions):
        if (i not in matched_2d and any(box_overlap(row["bbox"], obj["bbox"], ioa=True) >= .5 for obj in ignored)
                and not any(box_overlap(row["bbox"], obj["bbox"]) >= .5 for obj in eligible)):
            continue
        valid.append(row)
    localized = [row | row["methods"][method] for row in valid
                 if row["methods"][method]["center_camera0"] is not None]
    pairs = assignment(localized, eligible, metric="distance", gate=3)
    return eligible, localized, pairs, len(valid)


def guard(start, run):
    if time.monotonic() - start >= MAX_SECONDS:
        raise TimeoutError("KITTI single8 CPU wall budget reached")
    if shutil.disk_usage(run).free < 20 * 2**30:
        raise OSError("Disk headroom fell below 20 GiB")
    if sum(path.stat().st_size for path in run.glob("*.gz")) > MAX_BYTES:
        raise OSError("KITTI single8 output exceeded 128 MiB")


def write_row(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def overlay(predictions, path, key, graph, required, start):
    count = 0
    with gzip.open(path, "xt", compresslevel=5) as out:
        for frame in rows(predictions):
            if count % 100 == 0:
                guard(start, path.parent)
            write_row(out, dict(key=key(frame), edges=graph(frame)))
            count += 1
    if count != required:
        raise ValueError(f"Frozen overlay denominator changed: {count}/{required}")


def key_tracking(frame):
    return [frame["sequence"], frame["original_frame_id"]]


def score_tracking(predictions, graph, run, start):
    totals = defaultdict(Counter)
    by_sequence = defaultdict(Counter)
    count = 0
    source_eval = TRACKING / "evaluation_frames.jsonl.gz"
    with gzip.open(run / "tracking_relation_scores.jsonl.gz", "xt", compresslevel=5) as out:
        for mapped, item, evaluation in zip_longest(rows(predictions), rows(graph), rows(source_eval)):
            if item["key"] != key_tracking(mapped) or item["key"] != key_tracking(evaluation):
                raise ValueError("Tracking frame binding differs")
            truth = evaluation["official_truth"]
            true_edges = fact_set([dict(id=t["instance_token"], center=t["center"]) for t in truth],
                                  mapped["camera_forward_world_xy"])
            methods = {}
            for method, predicted in mapped["predictions"].items():
                matches = evaluation["metrics"][method]["matches"]
                mapping = {predicted[x["prediction_index"]]["node_id"]: truth[x["truth_index"]]["instance_token"]
                           for x in matches}
                c = edge_counts(map(tuple, item["edges"][method]), true_edges, mapping)
                totals[method].update(c)
                by_sequence[mapped["sequence"], method].update(c)
                methods[method] = dict(c, node_GT=len(truth), node_matches=len(mapping))
            write_row(out, dict(key=item["key"], methods=methods))
            count += 1
            if count % 100 == 0:
                guard(start, run)
    return dict(frames=count, methods={m: dict(counts=c, rates=scores(c)) for m, c in totals.items()},
                by_sequence=[dict(sequence=s, method=m, counts=c) for (s, m), c in by_sequence.items()])


def score_object(predictions, graph, archive_path, run, start):
    totals = defaultdict(Counter)
    accepted_nodes = defaultdict(Counter)
    count = 0
    source_eval = OBJECT / "evaluation_frames.jsonl.gz"
    with zipfile.ZipFile(archive_path) as archive, \
            gzip.open(run / "object_relation_scores.jsonl.gz", "xt", compresslevel=5) as out:
        for mapped, item, evaluation in zip_longest(rows(predictions), rows(graph), rows(source_eval)):
            frame_id = item["key"]
            if frame_id != mapped["frame_id"] or frame_id != evaluation["frame_id"]:
                raise ValueError("Object frame binding differs")
            raw = archive.read(f"training/label_2/{frame_id}.txt")
            if hashlib.sha256(raw).hexdigest() != evaluation["label_member_sha256"]:
                raise ValueError(f"Official label bytes changed: {frame_id}")
            truth = labels(raw.decode())
            frozen = {(row["category"], row["method"]): row for row in evaluation["metrics"]}
            methods = {}
            for method in OBJECT_METHODS:
                scopes = {}
                for scope, categories in (("primary", original_object.PRIMARY), ("bicycle_proxy", ["bicycle"])):
                    objects = []
                    mapping = {}
                    eligible_predictions = set()
                    for category in categories:
                        gt, localized, pairs, retained = object_bindings(mapped["predictions"], truth, category, method)
                        old = frozen[category, method]
                        if (len(gt), len(localized), len(pairs), retained) != (
                            old["truth"], old["localized_predictions"], old["matches_3d"], old["predictions"]
                        ):
                            raise ValueError(f"Original XYZ match counts differ: {frame_id}/{category}/{method}")
                        objects.extend(dict(id=row["label_index"], center=camera_xy(row["center_camera0"])) for row in gt)
                        eligible_predictions.update(str(row["prediction_index"]) for row in localized)
                        mapping.update({str(localized[i]["prediction_index"]): str(gt[j]["label_index"]) for i, j in pairs})
                    seen = (tuple(edge) for edge in item["edges"][method]
                            if edge[0] in eligible_predictions and edge[2] in eligible_predictions)
                    c = edge_counts(seen, fact_set(objects, (1, 0)), mapping)
                    totals[method, scope].update(c)
                    accepted_nodes[method, scope].update(node_GT=len(objects), node_matches=len(mapping))
                    scopes[scope] = dict(c, node_GT=len(objects), node_matches=len(mapping))
                methods[method] = scopes
            write_row(out, dict(key=frame_id, methods=methods))
            count += 1
            if count % 100 == 0:
                guard(start, run)
    return dict(frames=count, methods=[dict(method=m, scope=s, counts=c, rates=scores(c),
                                            frozen_node_denominator=accepted_nodes[m, s])
                                        for (m, s), c in totals.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-labels", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    run = experiment_directory("kitti", "validation", OUTPUT_ID, create=True)
    tracking_pred = TRACKING / "mapping_frames.jsonl.gz"
    object_pred = OBJECT / "inference_frames.jsonl.gz"
    tracking_graph = run / "tracking_graph.jsonl.gz"
    object_graph = run / "object_graph.jsonl.gz"
    inputs = (tracking_pred, object_pred, TRACKING / "evaluation_frames.jsonl.gz",
              OBJECT / "evaluation_frames.jsonl.gz", args.object_labels)
    fingerprints = {str(path): sha(path) for path in inputs}
    dump(run / "protocol.json", dict(
        frozen_utc=now(), source_sha256=sha(__file__), input_sha256=fingerprints,
        tracking_frames=1030, object_frames=7481, min_free_bytes=20*2**30,
        wall_s=MAX_SECONDS, output_bytes=MAX_BYTES, seed=17, no_parameter_search=True,
        tracking_heading="official camera2 optical axis in initial IMU world XY",
        object_heading="camera0 ground-plane coordinates (z, -x), forward=(1,0)",
        original_node_assignment_unchanged=True, GT_in_method=False, new_GPU_calls=0,
        object_scope="single-frame localization, primary three classes and a separate bicycle proxy",
    ))
    overlay(tracking_pred, tracking_graph, key_tracking, graph_tracking, 1030, start)
    overlay(object_pred, object_graph, lambda frame: frame["frame_id"], graph_object, 7481, start)
    tracking = score_tracking(tracking_pred, tracking_graph, run, start)
    object_scores = score_object(object_pred, object_graph, args.object_labels, run, start)
    if (tracking["frames"], object_scores["frames"]) != (1030, 7481):
        raise ValueError("KITTI complete scope failed")
    if any(sha(path) != digest for path, digest in fingerprints.items()):
        raise ValueError("Frozen KITTI evidence changed during replay")
    guard(start, run)
    dump(run / "summary.json", dict(complete=True, tracking=tracking, object=object_scores,
                                  elapsed_s=time.monotonic()-start, new_GPU_calls=0))
    print(f"KITTI single8 complete: 1030 Tracking frames and 7481 Object frames", flush=True)

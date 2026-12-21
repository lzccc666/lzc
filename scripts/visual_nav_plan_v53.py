"""Use reviewed categories and explicit visual modifiers inside the original planner."""

import gzip
import json
import sys
import time
from conceptgraph.navigation.task_motion import target_motion
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from conceptgraph.completion import selection_ablation as links
from conceptgraph.completion.evidence import target_evidence_decision
from conceptgraph.completion.reference_reachability_audit import (
    audit_body_rows,
    audit_control_rows,
)
from conceptgraph.navigation import navstage2_20261124 as approach
from conceptgraph.navigation.types import ParsedNavigationQuery
from conceptgraph.navigation.visual_review import (
    CATS,
    B,
    D,
    M,
    N,
    Q,
    S,
    apply_review,
    attribute_reasons,
    lines,
    read,
    run,
    save,
    write,
)
from conceptgraph.nuscenes.benchmark_ground_truth import associate_nodes
from conceptgraph.project_paths import resolve_project_path
from scripts import vehicle_center_navigation_20261208 as vc


def decode(a, instruction):
    target = a["目标"].removeprefix("静止")
    rel = {
        "无": None,
        "左侧": "left_of",
        "右侧": "right_of",
        "前方": "in_front_of",
        "后方": "behind",
    }[a["方位"]]
    return ParsedNavigationQuery(
        raw_text=instruction,
        target_text=target,
        anchor_text=a["参照"] if rel else None,
        relation=rel,
        target_categories=[CATS[target]],
        query_mode="class",
        requires_static=target_motion(instruction) == "static",
        min_target_distance_m=0.0 if rel else 6.0,
    )


def run_planner(task, mp, query, extra, arm, locked=None):
    convert = links.to_nodes

    def add_attributes(objects):
        nodes = convert(objects)
        for i, n in nodes.items():
            n.metadata["attributes"] = dict(
                colors=[objects[i]["visual_color"]], body_type=objects[i]["visual_body"]
            )
        return nodes

    if extra and arm == 2:
        query.target_colors = [extra["color"]] if extra["color"] else []
        query.anchor_colors = [extra["anchor_color"]] if extra["anchor_color"] else []
    orig = links.select

    def select(*args, **kw):
        ranked = orig(*args, **kw)
        if extra:
            objs = task["prediction_frame"]["objects"]
            ranked = [
                r
                for r in ranked
                if attribute_reasons(objs[r.node_id], extra, arm) == "eligible"
            ]
            ranked = [r for r in ranked if objs[r.node_id]["node_id"] == locked]
        return ranked

    with patch.object(links, "parse_navigation_query", lambda *_: query), patch.object(
        links, "to_nodes", add_attributes
    ), patch.object(approach, "semantic_candidates", select):
        r = approach.run_task(task, mp)
    objs = task["prediction_frame"]["objects"]
    nodes = add_attributes(objs)
    ids = [x["node_id"] for x in r["semantic_candidates"]]
    r["visual_trace"] = []
    for i, o in enumerate(objs):
        yes, reason = target_evidence_decision(
            nodes[i],
            dict(
                enabled=True,
                minimum_observations=3,
                minimum_lidar_pixels=5,
                minimum_depth_support_fraction=0.4,
            ),
        )
        if yes:
            reason = "eligible" if o["node_id"] in ids else "class_distance_or_relation"
            if extra and o["node_id"] != locked:
                reason = "not_selected_target"
            if extra and attribute_reasons(o, extra, arm) != "eligible":
                reason = attribute_reasons(o, extra, arm)
        r["visual_trace"].append(
            dict(
                id=o["node_id"],
                category=o["category"],
                color=o["visual_color"],
                evidence=o["evidence"],
                reason=reason,
            )
        )
    return r


@lru_cache(3)
def context(path):
    c = read(path)
    polys = {o["instance_token"]: shape(o["polygon_geojson"]) for o in c["objects"]}
    return (
        shape(c["drivable_geojson"]),
        shape(c["lane_union_geojson"]),
        polys,
        unary_union(list(polys.values())),
    )


def main():
    manifest = read(vc.PLANNER / "manifest.json")
    label_file = vc.NAVBENCH / "evaluation_only/conditional_reference_labels.jsonl"
    cert_file = vc.NAVBENCH / "evaluation_only/certificates.jsonl"
    eval_file = next(
        resolve_project_path(p)
        for p in manifest["evaluation_only_sha256"]
        if p.endswith("evaluation_only_frames.jsonl")
    )
    labels = {r["task_id"]: r for r in lines(label_file)}
    certs = {r["certificate_id"]: r for r in lines(cert_file)}
    official = {(r["scene"], r["frame_idx"]): r["objects"] for r in lines(eval_file)}
    replay = N / (S + sys.argv[2])
    updates = read(replay / "updates.json")
    extra = {
        (r["frame"], r["arm"]): r
        for r in lines(replay / "extra.jsonl.gz")
        if r["parsed"]["action"] == "停车" and r["id"] < 28
    }
    variants = {
        (r["id"], r["arm"]): r
        for r in lines(replay / "extra.jsonl.gz")
        if r["id"] in (31, 32)
    }
    files = [
        Path(links.to_nodes.__code__.co_filename),
        Path(links.rank_candidate_targets.__code__.co_filename),
        D / "answers.json",
        replay / "updates.json",
        replay / "extra.jsonl.gz",
        vc.PLANNER / "method_inputs.jsonl",
        label_file,
        cert_file,
        eval_file,
        N / B / "approach.jsonl.gz",
        Q / "thesis_route_intents_20261215_v1/replay.json",
        Path(approach.__file__),
        Path(links.__file__),
    ]
    out = run(sys.argv[1], files, arms=["original", "review", "attributes"])
    answers = read(D / "answers.json")
    original = {r["task_id"]: r for r in lines(N / B / "approach.jsonl.gz")}
    items = read(Q / "thesis_route_intents_20261215_v1/replay.json")["items"]
    maps = {}
    summary = defaultdict(Counter)
    done = set()

    @lru_cache(2)
    def frames(scene):
        return {r["frame_idx"]: r for r in lines(M / scene / "frames.jsonl.xz")}

    with gzip.open(out / "routes.jsonl.gz", "wt") as stream:
        for t in lines(vc.PLANNER / "method_inputs.jsonl"):
            k = t["task_id"]
            if k not in original:
                continue
            scene = t["scene"]
            i = t["issue_frame_idx"]
            fid = f"{scene}:{i}"
            fr = frames(scene)[i]
            loc = t["map_location"]
            if loc not in maps:
                maps[loc] = approach.MethodMap(loc)
            assert t["instruction"] == items[k]["text"]
            tasks = [None]
            if (fid, 2) in extra and fid not in done:
                tasks.append(extra[fid, 2])
                done.add(fid)
            if len(tasks) > 1:
                tasks.extend(
                    x
                    for (_, arm), x in variants.items()
                    if arm == 2 and x["frame"] == fid
                )
            for new in tasks:
                for arm in range(3):
                    payload = apply_review(fr["methods"]["S2_6"], updates[fid], arm)
                    for obj, node in zip(
                        payload["predictions"], payload["nodes"], strict=True
                    ):
                        obj["motion_state"] = node["verified_motion_state"]
                    task = next(
                        vc.prepare_planning_tasks(
                            [t], [dict(fr, methods={"S2_6": payload})]
                        )
                    )
                    q = decode(json.loads(items[k]["response"]), t["instruction"])
                    parsed = None
                    if new:
                        sample = (
                            variants[new["id"], arm]
                            if new["id"] >= 28
                            else extra[fid, arm]
                        )
                        parsed = sample["parsed"]
                        task["instruction"] = sample["text"]
                        q = ParsedNavigationQuery(
                            raw_text=sample["text"],
                            target_text="小汽车",
                            anchor_text=None,
                            relation=None,
                            target_categories=[parsed["target"]],
                            query_mode="class",
                            requires_static=parsed["static"],
                            min_target_distance_m=6.0,
                        )
                    locked = None
                    if new:
                        selected = sample["selected"]
                        locked = selected
                    start = time.perf_counter()
                    r = run_planner(task, maps[loc], q, parsed, arm, locked)
                    r["selection_and_plan_s"] = time.perf_counter() - start
                    r["requires_static"] = q.requires_static
                    r["graph_motion"] = {
                        n["node_id"]: n["verified_motion_state"]
                        for n in payload["nodes"]
                    }
                    if q.requires_static and r["selected_node_id"]:
                        assert r["graph_motion"][r["selected_node_id"]] == "static"
                    states = r["predicted_rows"]
                    label = labels[k]
                    if new:
                        r.update(query_target=selected, locked_target=locked)
                        assert (
                            not r["selected_node_id"] or r["selected_node_id"] == locked
                        )
                        if not locked:
                            r["status"] = "NO_QUERY_TARGET"
                    accepted = set(label["source_query"]["accepted_instance_tokens"])
                    matches = associate_nodes(
                        task["prediction_frame"]["objects"],
                        official[scene, i],
                        maximum_distance_m=3.0,
                        ambiguity_margin_m=0.5,
                    )["matches"]
                    ids = {m["node_id"]: m["instance_token"] for m in matches}
                    identity = ids.get(r["selected_node_id"])
                    correct = identity in accepted
                    body = control = near = False
                    candidates = [x["node_id"] for x in r["semantic_candidates"]]
                    if new and new["id"] < 28:
                        # Check the independent colour referent is the original route's certified object.
                        expected = answers[new["id"]]["expected"]
                        assert ids[expected] in accepted
                        accepted = {ids[expected]}
                        correct = r["selected_node_id"] == expected
                    if new and new["id"] == 32:
                        correct = False
                    if states:
                        road, lanes, foot, obs = context(
                            resolve_project_path(
                                certs[label["certificate_ids"][0]]["artifacts"][
                                    "static_context"
                                ]["path"]
                            )
                        )
                        body = not audit_body_rows(
                            states, manifest["vehicle"], road, lanes, obs
                        )
                        control = not audit_control_rows(
                            states,
                            manifest["vehicle"],
                            np.array(t["rear_axle_reference_world_pose"]),
                        )
                        near = any(
                            all(
                                2
                                <= foot[x].distance(
                                    Point(u["state"]["x"], u["state"]["y"])
                                )
                                <= 8
                                for u in states[-21:]
                            )
                            for x in accepted.intersection(foot)
                        )
                    r.update(
                        frame=fid,
                        arm=arm,
                        extra_id=new["id"] if new else None,
                        text=task["instruction"],
                        correct_target=correct,
                        terminal_2_to_8_m=near,
                        control_valid=control,
                        body_clear=body,
                        correct_clear_near_route=bool(
                            correct and body and control and near
                        ),
                        assigned_identity=identity,
                        first_candidate=candidates[0] if candidates else None,
                        first_correct=bool(
                            candidates and ids.get(candidates[0]) in accepted
                        ),
                        covered=any(ids.get(z) in accepted for z in candidates),
                        model_intent=parsed or json.loads(items[k]["response"]),
                        qwen_used=True,
                    )
                    if not new:
                        r["same_route_as_v52"] = states == original[k]["predicted_rows"]
                    write(stream, r)
                    summary[
                        (("variant" if new["id"] >= 28 else "extra") if new else "plan")
                        + str(arm)
                    ].update(
                        dict(
                            n=1,
                            **{
                                x: int(bool(r[x]))
                                for x in [
                                    "covered",
                                    "first_correct",
                                    "predicted_rows",
                                    "correct_target",
                                    "body_clear",
                                    "control_valid",
                                    "terminal_2_to_8_m",
                                    "correct_clear_near_route",
                                ]
                            },
                        )
                    )
    print(summary)
    assert len(done) == 3 and summary["plan0"]["n"] == 67
    save(out / "summary.json", summary)


if __name__ == "__main__":
    from collections import defaultdict

    main()

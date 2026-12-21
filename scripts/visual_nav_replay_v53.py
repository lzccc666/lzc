"""Paired retrieval of the 1944 original tasks and the blind attribute requests."""

import gzip
import json
import sys
import time
from pathlib import Path
from conceptgraph.navigation.task_motion import target_motion
from collections import defaultdict

import numpy as np

from conceptgraph.completion import nu_task_replay_20261125 as rp
from conceptgraph.completion.quality import object_frame_metrics
from conceptgraph.navigation import single8_task_20261125 as rule
from conceptgraph.navigation.visual_review import (
    CATS,
    B,
    D,
    M,
    N,
    Q,
    S,
    T,
    apply_review,
    assemble,
    extra_select,
    lines,
    parse_extra,
    read,
    run,
    save,
    write,
)


def main():
    language = Q / "thesis_intent_20261215_v5/replay.json"
    extra = N / (S + "language1") / "outputs.jsonl"
    variants = N / (S + sys.argv[2]) / "outputs.jsonl"
    out = run(
        sys.argv[1],
        [
            language,
            variants,
            Q / B / "results.jsonl",
            Path(rule.__file__),
            *[M / sc / "frames.jsonl.xz" for sc in read(D / "logs.json")],
            extra,
            D / "bindings.json",
            D / "policy.json",
            D / "sources.json",
            D / "catalog.json",
            D / "answers.json",
            T / "method_tasks.jsonl",
            T / "evaluation_only/task_labels.jsonl",
            T / "evaluation_only/frame_truth.jsonl",
            *[N / (S + n) / "outputs.jsonl" for n in ("class1", "color2", "body2")],
        ],
        arms=["original", "review", "attributes"],
    )
    updates = assemble()
    save(out / "updates.json", updates)
    requests = read(language)["items"]
    tasks = defaultdict(list)
    other = defaultdict(list)
    for t in lines(T / "method_tasks.jsonl"):
        if t["task_id"] in requests:
            tasks[t["scene"], t["sample_token"]].append(t)
    for q in [*lines(extra), *lines(variants)]:
        other[q["frame"]].append(q)
    baseline = {v["task"]: v for v in lines(Q / B / "results.jsonl")}
    labels = {v["task_id"]: v for v in lines(T / "evaluation_only/task_labels.jsonl")}
    truth = {
        (v["protocol"], v["scene"], v["original_frame_idx"]): v["objects"]
        for v in lines(T / "evaluation_only/frame_truth.jsonl")
    }

    def parse(k):
        v = json.loads(requests[k]["response"])
        r = {
            "无": None,
            "左侧": "left",
            "右侧": "right",
            "前方": "front",
            "后方": "back",
        }[v["方位"]]
        a = v["参照"]
        return dict(
            supported=(r is None) == (a == "无"),
            target_categories=[CATS[v["目标"]]],
            anchor_categories=[] if a == "无" else [CATS[a]],
            relation=r,
            requires_static=v["动作"] == "接近静止目标",
            near_m=6.0,
            reason="incomplete_reference",
        )

    results = []
    extras = []
    for scene in read(D / "logs.json"):
        for f in lines(M / scene / "frames.jsonl.xz"):
            index = f["frame_idx"]
            fid = f"{scene}:{index}"
            batch = tasks[scene, f["sample_token"]]
            if not (batch or other[fid]):
                continue
            pose = np.array(f["views"]["CAM_FRONT"]["camera_pose"])
            for arm in range(3):
                p = apply_review(f["methods"]["S2_6"], updates[fid], arm)
                for t in batch:
                    k = t["task_id"]
                    l = labels[k]
                    proto = t["protocol"]
                    q = parse(k)
                    q["motion"] = target_motion(t["query_text"])
                    q["requires_static"] = q["motion"] == "static"
                    rec = [
                        n
                        for n in p["nodes"]
                        if any(
                            rp.visible(n["center_world_m"], f["views"][cam])
                            for cam in rp.POLICY["scopes"][proto]
                        )
                    ]
                    objs = truth[proto, scene, t["original_frame_idx"]]
                    matches = object_frame_metrics(
                        [
                            dict(category=n["category"], center=n["center_world_m"])
                            for n in rec
                        ],
                        objs,
                        threshold_m=3.0,
                    )["matches"]
                    ids = {
                        rec[m["prediction_index"]]["node_id"]: objs[m["truth_index"]][
                            "instance_token"
                        ]
                        for m in matches
                    }
                    accepted = l.get("acceptable_instances", [])
                    row = dict(
                        task=k,
                        frame=fid,
                        arm=arm,
                        text=t["query_text"],
                        parsed=q,
                        label=baseline[k]["label"],
                    )
                    start = time.perf_counter()
                    b = rule.select(
                        proto,
                        t["query_text"],
                        rec,
                        p["predictions"],
                        pose,
                        index,
                        f["render_timestamp_s"],
                        parsed=q,
                    )
                    dt = time.perf_counter() - start
                    choice = b["selected_source_node_id"]
                    candidate = [p["nodes"][j]["node_id"] for j in b["candidate_ids"]]
                    row.update(
                        selected=choice,
                        candidates=candidate,
                        seconds=dt,
                        status=b["status"],
                        correct=bool(choice and ids.get(choice) in accepted),
                        covered=any(ids.get(i) in accepted for i in candidate),
                        references=b["reference_original_indices"],
                        scores=b.get("candidate_scores", []),
                        trace=[
                            (
                                n["node_id"],
                                n["category"],
                                n["verified_motion_state"],
                                n["evidence"],
                            )
                            for n in rec
                        ],
                    )
                    results.append(row)
                for x in other[fid]:
                    a = parse_extra(x["text"], json.loads(x["output"]))
                    nodes = [
                        n
                        for n in p["nodes"]
                        if rp.visible(n["center_world_m"], f["views"]["CAM_FRONT"])
                    ]
                    start = time.perf_counter()
                    selected = extra_select(nodes, a, arm, pose)
                    extras.append(
                        dict(
                            **x,
                            arm=arm,
                            parsed=a,
                            selection_s=time.perf_counter() - start,
                            **selected,
                        )
                    )
    assert len(results) == 5832 and len(extras) == 3 * (
        len(list(lines(extra))) + len(list(lines(variants)))
    )
    for name, data in [("queries", results), ("extra", extras)]:
        with gzip.open(out / (name + ".jsonl.gz"), "wt") as file:
            for r in data:
                write(file, r)
    for arm in range(3):
        rows = [r for r in results if r["arm"] == arm]
        print(
            arm,
            {
                lab: (
                    len(group := [r for r in rows if r["label"] == lab]),
                    sum(r["covered"] for r in group),
                    sum(r["correct"] for r in group),
                    sum(bool(r["selected"]) for r in group),
                )
                for lab in {r["label"] for r in rows}
            },
        )
    print(out)


if __name__ == "__main__":
    main()

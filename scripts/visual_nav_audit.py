"""Post-inference scoring. No label, geometry match or reference object enters image selection."""

import csv
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from conceptgraph.completion.inspection import box_iou, projected_box
from conceptgraph.navigation.visual_review import (
    SUFFIX,
    D,
    F,
    M,
    N,
    Q,
    S,
    lines,
    load_reviews,
    read,
    run,
    save,
)


def measures(rows):
    n = len(rows)
    a = sum(v["before"] == v["truth"] for v in rows)
    b = sum(v["after"] == v["truth"] for v in rows)
    return dict(
        n=n,
        before=a,
        after=b,
        fixed=sum(v["before"] != v["truth"] == v["after"] for v in rows),
        spoiled=sum(v["before"] == v["truth"] != v["after"] for v in rows),
    )


def csvfile(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def identity(nodes, truth):
    if not nodes or not truth:
        return {}
    dist = cdist([a["center_world_m"][:2] for a in nodes], [b["center"][:2] for b in truth])
    idx, jdx = linear_sum_assignment(np.where(dist <= 3, dist, 1e6))
    return {
        nodes[i]["node_id"]: truth[j]
        for i, j in zip(idx, jdx)
        if dist[i, j] <= 3
        and sum(dist[i] <= dist[i, j] + 0.5) == 1
        and sum(dist[:, j] <= dist[i, j] + 0.5) == 1
    }


def main():
    replay = N / (S + "replay3")
    plan = N / (S + "plan4")
    out = run(
        sys.argv[1],
        [
            D / "answers.json",
            D / "colors.json",
            D / "policy.json",
            D / "requests.json",
            replay / "queries.jsonl.gz",
            replay / "updates.json",
            plan / "routes.jsonl.gz",
            *[M / "evaluation" / (s + ".jsonl.gz") for s in read(D / "logs.json")],
        ],
    )
    logs = read(D / "logs.json")
    development = set(read(D / "policy.json")["development_logs"])

    def split(s):
        return "development" if logs[s][:6] in development else "heldout_log"

    updates = read(replay / "updates.json")
    bindings = read(D / "bindings.json")
    catalog = read(D / "catalog.json")
    reviewed = load_reviews()
    grouped = defaultdict(list)
    for o in read(D / "requests.json"):
        grouped[o["scene"], o["frame"], o["camera"]].append(o)
    crops = []
    mapped = []
    missing = []
    verified = {}
    for s, log in logs.items():
        for f, ev in zip(
            lines(M / s / "frames.jsonl.xz"), lines(M / "evaluation" / (s + ".jsonl.gz")), strict=True
        ):
            i = f["frame_idx"]
            k = f"{s}:{i}"
            assert f["sample_token"] == ev["sample_token"]
            truth = ev["evaluation_only_official"]
            for cam, v in f["views"].items():
                if not grouped[s, i, cam]:
                    continue
                targets = [
                    (projected_box(t, np.array(v["camera_pose"]), np.array(v["intrinsic"])), t)
                    for t in truth
                    if cam in t["visible_cameras"]
                ]
                for o in grouped[s, i, cam]:
                    ranks = sorted(
                        ((box_iou(o["box"], b), t) for b, t in targets if b is not None),
                        key=lambda pair: -pair[0],
                    )
                    if (
                        not ranks
                        or ranks[0][0] < 0.5
                        or (len(ranks) > 1 and ranks[0][0] - ranks[1][0] < 0.2)
                    ):
                        missing.append(dict(key=o["key"], reason="projection_weak_or_ambiguous"))
                        continue
                    val, t = ranks[0]
                    crops.append(
                        dict(
                            scene=s,
                            log=log,
                            split=split(s),
                            key=o["key"],
                            before=o["label"],
                            after=reviewed[o["key"]]["suggestion"],
                            truth=t["category"],
                            instance=t["instance_token"],
                            iou=val,
                        )
                    )
            if k not in updates:
                continue
            nodes = [n for n in f["methods"]["S2_6"]["nodes"] if n["node_id"] in bindings[k]]
            labels = identity(nodes, truth)
            for node in nodes:
                j = node["node_id"]
                b = bindings[k][j]
                a = updates[k].get(j)
                gt = labels.get(j)
                if not gt:
                    continue
                verified[k, j] = gt["instance_token"]
                mapped.append(
                    dict(
                        scene=s,
                        log=log,
                        split=split(s),
                        frame=k,
                        node=j,
                        multi=len(b["history"]) >= 2,
                        reviewed=bool(a),
                        before=node["category"],
                        after=a["adopted"] if a else node["category"],
                        truth=gt["category"],
                        instance=gt["instance_token"],
                        evidence=b["evidence"],
                    )
                )
    assert len(crops) + len(missing) == 941
    csvfile(out / "crops.csv", crops)
    csvfile(out / "unmatched.csv", missing)
    csvfile(out / "nodes.csv", mapped)
    info = {}
    voted = [v for v in mapped if v["multi"]]
    for label, sample in [
        ("crops", crops),
        ("nodes", mapped),
        ("multi", voted),
        ("reviewed_multi", [v for v in voted if v["reviewed"]]),
    ]:
        info[label] = {
            sp: measures([v for v in sample if sp == "all" or v["split"] == sp])
            for sp in ["all", "development", "heldout_log"]
        }
    info["per_scene"] = {
        s: {
            "log": l,
            "crops": measures([v for v in crops if v["scene"] == s]),
            "multi": measures([v for v in voted if v["scene"] == s]),
        }
        for s, l in logs.items()
    }
    info["per_log"] = {l: measures([v for v in voted if v["log"] == l]) for l in set(logs.values())}
    original = read(Q / ("visual_table_20261220_v1" + SUFFIX) / "summary.json")["three_task"]["variants"]
    info["table58"] = {k: v["object_attributes"]["kept_correct"] for k, v in original.items()}
    labels = {
        v["sample_id"]: v["response"]["object_tag"]
        for v in lines(F / "semantic_dataset/structured_supervision_002/validation.jsonl")
        if v["task"] == "object_attributes"
    }
    old = {
        v["sample_id"]: v["envelope"]["normalized_output"]["object_tag"]
        for v in lines(
            F
            / "main_experiments/fair_three_task_full_validation_001/new_adapter_seed43/raw_records.jsonl"
        )
        if v["task"] == "object_attributes"
    }
    table = []
    for a, b, c in zip(
        read(N / (S + "single1") / "requests.json"),
        lines(N / (S + "single1") / "outputs.jsonl"),
        lines(N / (S + "baseline1") / "outputs.jsonl"),
        strict=True,
    ):
        k = a["key"]
        assert k == b["key"] == c["key"]
        table.append(
            dict(
                key=k,
                before=a["label"],
                truth=labels[k],
                historical=old[k],
                after=json.loads(b["output"])["object_tag"],
                batch=json.loads(c["output"])["object_tag"],
                path=a["path"],
            )
        )
    csvfile(out / "baseline140.csv", table)
    info["local140"] = measures(table)
    cases = []
    qs = list(lines(replay / "queries.jsonl.gz"))
    extra = list(lines(replay / "extra.jsonl.gz"))
    for block, rows, answer in [("original", qs, None), ("extra", extra, read(D / "answers.json"))]:
        for chan in (["retrieval", "confirmation"] if block == "original" else ["attribute"]):
            baselines = {v.get("task", v.get("id")): v for v in rows if not v["arm"]}
            for v in rows:
                task = v.get("task", v.get("id"))
                b = baselines[task]
                fid = v["frame"]
                scene = fid.split(":")[0]
                if answer:
                    ref = answer[task]
                    label = (
                        "pending"
                        if ref["kind"] == "unclear"
                        else "positive" if ref["expected"] else "negative"
                    )
                    current = v["selected"]
                    first = b["selected"]
                    ok = label == "positive" and current == ref["expected"]
                    was = label == "positive" and first == ref["expected"]
                    covered = label == "positive" and ref["expected"] in v["candidates"]
                else:
                    label = v["label"]
                    current = v[chan]["selected"]
                    first = b[chan]["selected"]
                    ok = v[chan]["correct"]
                    was = b[chan]["correct"]
                    covered = v[chan]["covered"]
                cases.append(
                    dict(
                        task=task,
                        frame=fid,
                        log=logs[scene],
                        split=split(scene),
                        arm=v["arm"],
                        channel=chan,
                        text=v["text"],
                        label=label,
                        kind=ref["kind"] if answer else "historical",
                        initial=first,
                        selected=current,
                        changed=current != first,
                        covered=covered,
                        was_correct=was,
                        correct=ok,
                        expected=ref["expected"] if answer else "",
                        evidence=bindings[fid][current]["evidence"] if current else "",
                    )
                )
    csvfile(out / "decisions.csv", cases)

    def score(vs):
        return dict(
            n=len(vs),
            positive=sum(x["label"] == "positive" for x in vs),
            covered=sum(x["covered"] for x in vs),
            correct=sum(x["correct"] for x in vs),
            negative=sum(x["label"] == "negative" for x in vs),
            false=sum(x["label"] == "negative" and bool(x["selected"]) for x in vs),
            pending=sum(x["label"] == "pending" for x in vs),
            pending_selected=sum(x["label"] == "pending" and bool(x["selected"]) for x in vs),
            changed=sum(x["changed"] for x in vs),
            fixed=sum(x["correct"] and not x["was_correct"] for x in vs),
            fixed_same=sum(x["correct"] and not x["was_correct"] and not x["changed"] for x in vs),
            lost=sum(x["was_correct"] and not x["correct"] for x in vs),
        )

    info["scores"] = {
        k: {
            sp: [
                score(
                    [
                        v
                        for v in cases
                        if v["arm"] == a and v["channel"] == k and (sp == "all" or v["split"] == sp)
                    ]
                )
                for a in range(3)
            ]
            for sp in ["all", "development", "heldout_log"]
        }
        for k in ["attribute", "retrieval", "confirmation"]
    }
    colors = {}
    for x in read(D / "colors.json"):
        k = x["key"]
        y = updates[x["frame"]][x["id"]]
        z = dict(
            **x,
            seen=y["usable_color"],
            body=y["usable_body"],
            path=catalog[k]["path"],
            roi=catalog[k]["roi"],
            human_label="",
        )
        if k in colors:
            assert colors[k]["label"] == x["label"]
        colors[k] = z
    csvfile(out / "review_colors.csv", list(colors.values()))
    info["color"] = {}
    for sp in ["all", "development", "heldout_log"]:
        xs = [x for x in colors.values() if sp == "all" or x["split"] == sp]
        ys = [x for x in xs if x["label"] != "?"]
        info["color"][sp] = dict(
            n=len(xs),
            clear=len(ys),
            known=sum(x["seen"] != "unknown" for x in ys),
            correct=sum(x["seen"] == x["label"] for x in ys),
            unclear_answer=sum(x["seen"] != "unknown" for x in xs if x["label"] == "?"),
        )
    info["plan"] = read(plan / "summary.json")
    info["cache"] = dict(
        visible=sum(len(y) for y in bindings.values()),
        available=sum(len(y) for y in updates.values()),
        unique=len(reviewed),
        hits=sum(x["hit"] for y in bindings.values() for x in y.values()),
    )
    save(out / "summary.json", info)
    for k in ["multi", "crops", "color", "cache"]:
        print(k, info[k])
    for k in info["scores"]:
        print(k, info["scores"][k]["all"])


if __name__ == "__main__":
    main()

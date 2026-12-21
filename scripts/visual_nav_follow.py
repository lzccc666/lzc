"""Replay an actual moving leader without changing lane, motion or odometry inputs."""

import copy
import fcntl
import json
import sys
from collections import Counter
from pathlib import Path

from conceptgraph.completion.nu_task_replay_20261125 import visible
from conceptgraph.navigation.visual_review import (
    A,
    B,
    D,
    M,
    N,
    P,
    R,
    crop,
    decision,
    lines,
    observation_catalog,
    parse_extra,
    read,
    run,
    save,
    sha,
    visual_result,
)
from scripts import run_follow_graph_20261211 as follow
from scripts.visual_nav_infer import APPEARANCE, Vision, classify
from scripts.visual_nav_language import MODEL, AutoTokenizer, generate, prompt


def main():
    scene = "scene-0193"
    index = 4
    original = read(N / B / "4.6.json")
    taskfile = P / "dataset/processed/follow_qwen3_full_kinematic_20261211_v2/eligible_method_tasks.jsonl"
    t = next(v for v in lines(taskfile) if v["task_id"] == original["task_id"])
    task = next(follow.method_inputs([t]))
    members = read(M / scene / "source_members.json")["members"]
    out = run(
        sys.argv[1],
        [
            M / scene / "frames.jsonl.xz",
            M / scene / "source_members.json",
            taskfile,
            A / "adapter_model.safetensors",
            D / "policy.json",
        ],
        prompt=prompt,
        appearance=APPEARANCE,
    )
    cat = {}
    obs = []
    bindings = {}
    for f in lines(M / scene / "frames.jsonl.xz"):
        if f["frame_idx"] > index:
            break
        for o in observation_catalog(f, members):
            cat[o["key"]] = o
        if f["frame_idx"] != index:
            continue
        for node in f["methods"]["S2_6"]["nodes"]:
            if not visible(node["center_world_m"], f["views"]["CAM_FRONT"]):
                continue
            keys = node["measurement"]["observation_keys"]
            candidates = [
                cat[k]
                for k in keys
                if cat[k]["time"] <= t["issue_time_s"]
                and cat[k]["short"] >= 28
                and cat[k]["area"] >= 1800
            ]
            if not candidates:
                continue
            o = max(candidates, key=lambda r: r["area"] * (0.5 + r["confidence"]))
            assert sha(Path(o["path"])) == o["sha256"]
            obs.append(o)
            bindings[node["node_id"]] = dict(
                original=node["category"],
                votes=dict(Counter(cat[k]["label"] for k in keys)),
                evidence=o["key"],
                uid=node["measurement"]["state_uid"],
            )
    save(out / "evidence.json", obs)
    save(out / "bindings.json", bindings)
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        vision = Vision()
        pics = [crop(o) for o in obs]
        tags = vision.infer(pics, [classify(o) for o in obs])
        colors = vision.infer(pics, [APPEARANCE] * len(obs), True)
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
        texts = ["跟着本车道前面那辆黑车。", "跟着本车道前面那辆红车。"]
        with vision.model.disable_adapter():
            answers = [generate(vision.model, tok, [prompt + x + " → "])[0] for x in texts]
    updates = {
        key: decision(bindings[key], o, visual_result(tag, col))
        for key, o, tag, col in zip(bindings, obs, tags, colors, strict=True)
    }
    save(out / "reviews.json", dict(raw=tags, colors=colors, updates=updates))
    results = []
    for text, raw in zip(texts, answers):
        parsed = parse_extra(text, json.loads(raw))
        lang = dict(
            status="parsed",
            intent=dict(
                action="follow_vehicle" if parsed["action"] == "跟车" else "unsupported",
                target_category="vehicle",
                lane_relation="same_lane" if "本车道" in text else None,
                direction="ahead",
                rank=None,
            ),
        )
        for arm in range(3):
            t1 = copy.deepcopy(task)
            t1["instruction"] = text
            obj = t1["prediction_history"][-1]["objects"]
            trace = []
            kept = []
            for item in obj:
                r = updates.get(item["node_id"])
                c = r["usable_color"] if r else "unknown"
                if r and arm:
                    item["category"] = r["adopted"]
                allow = arm != 2 or c == parsed["color"]
                if allow:
                    kept.append(item)
                trace.append(dict(id=item["node_id"], color=c, passed_color=allow))
            t1["prediction_history"][-1]["objects"] = kept
            r = follow.kinematic.finalize(follow.current.infer(t1, lang))
            results.append(dict(text=text, response=raw, arm=arm, trace=trace, result=r))
            print(text, arm, r["status"], r["selected_node_id"], r.get("estimated_target_speed_mps"))
    save(out / "follow.json", results)


if __name__ == "__main__":
    main()

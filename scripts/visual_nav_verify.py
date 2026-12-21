"""Check published joins, verify files and recompute timing and tables without a GPU."""

import csv
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from conceptgraph.navigation.visual_review import (
    A,
    B,
    D,
    N,
    P,
    Q,
    R,
    S,
    assemble,
    color,
    lines,
    read,
    save,
)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def table(name, rows):
    with (R / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
        csv.writer(fp).writerows(rows)


def main():
    rep = N / (S + "replay3")
    plan = N / (S + "plan4")
    audit = N / (S + "audit3")
    result = read(audit / "summary.json")
    checks = {}
    assert read(Q / B / "summary.json") == read(Q / "thesis_graph_replay_20261215_v1/summary.json")
    assert all(read(N / B / "summary.json")["matched_original_trajectories"].values())
    hashes = {}
    for stage in [
        "single1",
        "baseline1",
        "class1",
        "color2",
        "body2",
        "language1",
        "control1",
        "replay3",
        "plan4",
        "follow1",
        "runtime1",
        "async2",
        "audit3",
    ]:
        for name, h in read(N / (S + stage) / "protocol.json")["inputs"].items():
            if name not in hashes:
                hashes[name] = digest(Path(name))
            assert hashes[name] == h, name
    for name, h in read(D / "sources.json").items():
        assert digest(Path(name)) == h
    for x in (
        read(D / "requests.json")
        + read(N / (S + "single1") / "requests.json")
        + read(N / (S + "follow1") / "evidence.json")
    ):
        name = x["path"]
        if name not in hashes:
            hashes[name] = digest(Path(name))
        assert hashes[name] == x["sha256"]
    checks["verified_files"] = len(hashes)
    cat = read(D / "catalog.json")
    updates = read(rep / "updates.json")
    bindings = read(D / "bindings.json")
    assert updates == assemble()
    for fid, entries in updates.items():
        for node, x in entries.items():
            o = cat[x["evidence"]]
            scene, f = fid.split(":")
            b = bindings[fid][node]
            assert o["scene"] == scene and o["frame"] <= int(f) and x["evidence"] in b["history"]
    checks["causal_bindings"] = sum(map(len, updates.values()))
    rows = list(lines(rep / "queries.jsonl.gz"))
    extras = list(lines(rep / "extra.jsonl.gz"))
    routes = list(lines(plan / "routes.jsonl.gz"))
    for group, field, n in [(rows, "task", 1944), (extras, "id", 28), (routes, "task_id", 70)]:
        sets = [{(r[field], r["text"], r["frame"]) for r in group if r["arm"] == i} for i in range(3)]
        assert len(group) == n * 3 and len(sets[0]) == n and sets[0] == sets[1] == sets[2]
    for k in ["retrieval", "confirmation"]:
        assert result["scores"][k]["all"][1] == result["scores"][k]["all"][2]
    for r in routes:
        if r["extra_id"] is not None:
            x = next(x for x in extras if x["arm"] == r["arm"] and x["id"] == r["extra_id"])
            assert x["selected"] == r["query_target"]
            if r["predicted_rows"]:
                assert r["selected_node_id"] == x["selected"]
        for node in r["visual_trace"]:
            v = updates[r["frame"]].get(node["id"])
            if v and r["arm"]:
                assert v["adopted"] == node["category"]
            if v and r["arm"] == 2:
                assert v["usable_color"] == node["color"]
    checks["tasks"] = [len(rows), len(extras), len(routes)]
    control = read(N / (S + "control1") / "control.json")
    checks["pixel_test"] = {
        k: [json.loads(z["answer"])["object_tag"] if k == "class" else color(z["answer"]) for z in a]
        for k, a in control.items()
    }
    for a, b, c in checks["pixel_test"].values():
        assert a == c and a != b
    async_dir = N / (S + "async2")
    online = [v for v in lines(async_dir / "frames.jsonl") if v["aug"]]
    logs = [read(p) for p in sorted(async_dir.glob("scene-*.json"))]
    checks["async"] = dict(
        used=sum(len(x["updates"]) for x in online),
        requests=sum(x["probe"]["observation_count"] for x in online),
        calls=sum(len(log["calls"]) for log in logs),
        hits=sum(log["hits"] for log in logs),
        deferred=sum(log["deferred"] for log in logs),
    )
    assert all(y["returned"] <= x["deadline"] for x in online for y in x["updates"].values())
    assert sum(checks["async"][k] for k in ("hits", "calls", "deferred")) == checks["async"]["requests"]
    fixes = list(csv.DictReader((audit / "baseline140.csv").open(encoding="utf-8-sig")))
    checks["batch_differences"] = [r["key"] for r in fixes if r["batch"] != r["after"]]
    checks["archive_differences"] = [r["key"] for r in fixes if r["historical"] != r["after"]]
    tm = [["阶段", "次数", "平均耗时/ms", "P95/ms"]]
    for k in ["runtime1", "async2"]:
        d = read(N / (S + k) / "summary.json")
        for label, z in [("原始建图", d["False"]["total"]), ("更新可用", d["True"]["total"])] + (
            [("类别", d["single"]), ("含可用属性", d["with_attributes"])] if k == "runtime1" else []
        ):
            tm.append([k + " " + label, z["n"], z["mean_ms"], z["p95_ms"]])

    def latency(title, times):
        ms = np.array(times) * 1000
        tm.append([title, len(ms), ms.mean(), np.percentile(ms, 95)])

    latency("新增指令解析", [x["seconds"] for x in lines(N / (S + "language1") / "outputs.jsonl")])
    for arm in range(3):
        for mode in ["retrieval", "confirmation"]:
            latency(mode + str(arm), [r[mode]["seconds"] for r in rows if r["arm"] == arm])
        latency("外观指令选点" + str(arm), [r["selection_s"] for r in extras if r["arm"] == arm])
    table("耗时", tm)
    tab = [
        [
            "任务",
            "范围",
            "方法",
            "总数",
            "有目标",
            "正确目标入选",
            "选对",
            "无目标",
            "无目标误选",
            "待确认",
            "待确认时返回",
            "选择变化",
            "纠对",
            "改错",
        ]
    ]
    for k, t in [("retrieval", "检索"), ("confirmation", "静止确认"), ("attribute", "外观指令")]:
        for sp, vs in result["scores"][k].items():
            for j, v in enumerate(vs):
                tab.append(
                    [
                        t,
                        sp,
                        ["多帧类别", "类别复核", "类别复核与外观筛选"][j],
                        *[
                            v[c]
                            for c in "n positive covered correct negative false pending pending_selected changed fixed lost".split()
                        ],
                    ]
                )
    table("三组对照", tab)
    table(
        "逐任务规划",
        [
            [
                "任务",
                "新增指令编号",
                "组别",
                "指令",
                "首选",
                "选中",
                "状态",
                "目标正确",
                "状态点数",
                "车身通过",
                "控制通过",
                "末段距离通过",
                "联合通过",
            ]
        ]
        + [
            [
                v["task_id"],
                v["extra_id"],
                v["arm"],
                v["text"],
                v["first_candidate"],
                v["selected_node_id"],
                v["status"],
                v["correct_target"],
                len(v["predicted_rows"]),
                v["body_clear"],
                v["control_valid"],
                v["terminal_2_to_8_m"],
                v["correct_clear_near_route"],
            ]
            for v in routes
        ],
    )
    raw = read(Q / "thesis_intent_20261215_v5/protocol.json")
    w = P / "checkpoint"
    checkpoints = [
        w / "yolov8l-world.pt",
        w / "mobile_sam.pt",
        next(
            w.glob(
                "hf_models/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b849*/open_clip_model.safetensors"
            )
        ),
        A / "adapter_model.safetensors",
        *sorted((w / "Qwen2-VL-2B-Instruct").glob("*.safetensors")),
    ]
    manifest = {str(p): digest(p) for p in checkpoints}
    checks["model_matches_archive"] = {
        p.name: manifest[str(p)] == raw["model_files"][p.name] for p in checkpoints[-2:]
    }
    save(
        R / "运行环境.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            versions={
                k: version(k)
                for k in [
                    "torch",
                    "transformers",
                    "peft",
                    "numpy",
                    "scipy",
                    "pillow",
                    "matplotlib",
                    "shapely",
                ]
            },
            checkpoints=manifest,
            protocol_files=hashes,
        ),
    )
    save(R / "核验.json", checks)
    print(checks)


if __name__ == "__main__":
    main()

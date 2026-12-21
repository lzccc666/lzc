"""Join each task to the exact image, per-node reasoning, and any planner states."""

import argparse

from conceptgraph.navigation.visual_review import (
    D,
    M,
    N,
    R,
    S,
    crop,
    image_path,
    lines,
    read,
    save,
)


def trace(key):
    rep = N / (S + "replay3")
    route = key.startswith("reference:")
    extra = key.isdigit()
    qs = (
        [
            x
            for x in lines(rep / ("extra.jsonl.gz" if extra else "queries.jsonl.gz"))
            if str(x.get("id", x.get("task"))) == key
        ]
        if not route
        else []
    )
    plans = [
        x
        for x in lines(N / (S + "plan4") / "routes.jsonl.gz")
        if str(x["extra_id"] if x["extra_id"] is not None else x["task_id"]) == key
    ]
    if not (qs or plans):
        raise ValueError("请输入属性任务编号 0 至 27 或完整的原任务编号")
    row = (qs or plans)[0]
    fid = row["frame"]
    scene, f = fid.split(":")
    frame = next(x for x in lines(M / scene / "frames.jsonl.xz") if x["frame_idx"] == int(f))
    members = read(M / scene / "source_members.json")["members"]
    src = {cam: str(image_path(members[x["camera_token"]])) for cam, x in frame["views"].items()}
    catalog = read(D / "catalog.json")
    bindings = read(D / "bindings.json")[fid]
    updates = read(rep / "updates.json")[fid]
    graph = {}
    raw = {
        name: {v["key"]: v["output"] for v in lines(N / (S + name) / "outputs.jsonl")}
        for name in ["class1", "color2", "body2"]
    }
    for n in frame["methods"]["S2_6"]["nodes"]:
        j = n["node_id"]
        if j not in bindings:
            continue
        b = bindings[j]
        ev = b["evidence"]
        graph[j] = dict(
            binding=b,
            observation=catalog.get(ev),
            history=[catalog[k] for k in b["history"]],
            review=updates.get(j),
            raw={name: v.get(ev) for name, v in raw.items()},
            geometry={
                k: v
                for k, v in n.items()
                if k
                in (
                    "center_world_m",
                    "original_index",
                    "velocity_mps",
                    "verified_motion_state",
                    "legacy_motion_state",
                    "measurement",
                )
            },
        )
    return dict(
        task=key,
        frame=fid,
        text=row["text"],
        source_images=src,
        decision_time=frame["render_timestamp_s"],
        graph=graph,
        queries=qs,
        plans=plans,
        arms=["多帧类别", "类别复核", "类别复核与外观筛选"],
        trace_columns=["节点", "类别", "普通检索", "静止确认", "观测键"] if not extra else None,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    args = p.parse_args()
    summary = trace(args.task)
    out = R / "追溯" / args.task.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "trace.json", summary)
    for node, x in summary["graph"].items():
        if x["observation"]:
            crop(x["observation"]).save(out / (node + ".png"))
    for x in summary["queries"]:
        print(x["arm"], x["text"], x["selected"] if "selected" in x else x["retrieval"]["selected"])
    for v in summary["plans"]:
        print(v["arm"], v["selected_node_id"], v["status"], len(v["predicted_rows"]))
    print(out)


if __name__ == "__main__":
    main()

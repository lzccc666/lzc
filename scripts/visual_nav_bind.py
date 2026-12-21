"""Construct a causal, label-free review schedule for all original decision frames."""

from collections import Counter, defaultdict
from pathlib import Path

from conceptgraph.completion.nu_task_replay_20261125 import POLICY, visible
from conceptgraph.navigation.visual_review import (
    B,
    D,
    M,
    N,
    Q,
    T,
    lines,
    observation_catalog,
    read,
    save,
    sha,
)


def prepare():
    tasks = defaultdict(set)
    valid = read(Q / "thesis_intent_20261215_v5/replay.json")["items"]
    for t in lines(T / "method_tasks.jsonl"):
        if t["task_id"] in valid:
            tasks[t["scene"], t["original_frame_idx"]].update(POLICY["scopes"][t["protocol"]])
    for t in lines(N / B / "approach.jsonl.gz"):
        tasks[t["scene"], t["frame_idx"]].add("CAM_FRONT")
    scenes = sorted(set(k[0] for k in tasks))
    assert len(scenes) == 33
    catalog = {}
    requests = {}
    bindings = {}
    checks = set()
    logs = {}
    sources = {}
    candidate_frames = []
    for scene in scenes:
        members = read(M / scene / "source_members.json")["members"]
        last = {}
        for file in ["frames.jsonl.xz", "source_members.json"]:
            sources[str(M / scene / file)] = sha(M / scene / file)
        for f in lines(M / scene / "frames.jsonl.xz"):
            idx = f["frame_idx"]
            logs[scene] = f["log"]
            for obs in observation_catalog(f, members):
                catalog[obs["key"]] = obs
            cams = tasks.get((scene, idx))
            if not cams:
                continue
            group = {}
            bindings[f"{scene}:{idx}"] = group
            for n in f["methods"]["S2_6"]["nodes"]:
                if not any(visible(n["center_world_m"], f["views"][cam]) for cam in cams):
                    continue
                ident = (n["node_id"], n["measurement"]["state_uid"])
                hist = [catalog[k] for k in n["measurement"]["observation_keys"]]
                assert all(o["time"] <= f["render_timestamp_s"] + 1e-6 for o in hist)
                usable = [o for o in hist if o["short"] >= 28 and o["area"] >= 1800]
                best = max(usable, key=lambda o: o["area"] * (0.5 + o["confidence"]), default=None)
                key = None
                hit = False
                if best:
                    prev = last.get(ident)
                    if (
                        prev
                        and prev["key"] in [o["key"] for o in usable]
                        and best["area"] < 2 * prev["area"]
                        and best["label"] == prev["label"]
                    ):
                        best = prev
                        hit = True
                    last[ident] = best
                    key = best["key"]
                    requests[key] = best
                    if best["path"] not in checks:
                        assert sha(Path(best["path"])) == best["sha256"]
                        checks.add(best["path"])
                group[n["node_id"]] = dict(
                    uid=ident[1],
                    original=n["category"],
                    evidence=key,
                    hit=hit,
                    history=[o["key"] for o in hist],
                    votes=dict(Counter(o["label"] for o in hist)),
                )
            candidates = [
                e["evidence"]
                for e in group.values()
                if e["original"] == "car"
                and e["evidence"]
                and requests[e["evidence"]]["camera"] == "CAM_FRONT"
                and requests[e["evidence"]]["short"] >= 52
            ]
            if len(candidates) >= 2:
                candidate_frames.append([scene, idx, candidates])
        print(scene, len(requests), flush=True)
    save(D / "requests.json", list(requests.values()))
    save(D / "bindings.json", bindings)
    save(D / "catalog.json", catalog)
    save(D / "frames.json", candidate_frames)
    save(D / "sources.json", sources)
    save(D / "logs.json", logs)
    print(len(requests), len(bindings), len(catalog), len(candidate_frames), len(checks))


if __name__ == "__main__":
    prepare()

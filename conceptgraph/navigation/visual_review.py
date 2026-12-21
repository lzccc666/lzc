"""Track-bound visual evidence for the six-camera navigation replay."""

import gzip
import hashlib
import json
import lzma
import os
import shutil
from pathlib import Path

from PIL import Image
from conceptgraph.navigation.task_motion import target_motion

from conceptgraph.project_paths import PROJECT_ROOT as P
from conceptgraph.project_paths import experiment_directory

N = P / "outputs/results/nuscenes/validation/iterations"
Q = P / "outputs/results/qwen/validation/iterations"
M = N / "nuscenes_selected99_single8_local_v1"
T = P / "dataset/processed/nu_task_single8_20261125_v1"
SUFFIX = os.environ.get("VN_SUFFIX", "")
if SUFFIX and not SUFFIX.replace("_", "").isalnum():
    raise ValueError("VN_SUFFIX")
D = P / "dataset/processed" / ("visual_navigation_20261220" + SUFFIX)
R = P / "outputs/reports" / ("visual_navigation_20261220" + SUFFIX)
F = P / "outputs/project_v2/thesis_completion_v1"
A = F / "training/three_task_v2_formal_seed43_001/checkpoints/step_0240"
B = "visual_baseline_20261220_v1" + SUFFIX
S = "visual_review_20261220_" + SUFFIX
CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle", "pedestrian"]


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")


def lines(p):
    op = {".gz": gzip.open, ".xz": lzma.open}.get(p.suffix, open)
    with op(p, "rt") as fp:
        yield from map(json.loads, fp)


def write(fp, v):
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")), file=fp)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(label, files=(), **config):
    assert shutil.disk_usage(P).free > 20 * 2**30
    out = experiment_directory("nuscenes", "validation", S + label, create=True)
    snap = out / "source_snapshot"
    snap.mkdir()
    for path in [Path(__file__), Path(__file__).with_name("task_motion.py"), *sorted((P / "scripts").glob("visual_nav_*.py"))]:
        shutil.copy2(path, snap / path.name)
    save(out / "protocol.json", dict(seed=17, inputs={str(p): sha(p) for p in files}, **config))
    return out


def image_path(member):
    return (
        P
        / "dataset/raw/nuscenes_selected99_single8_local_v1"
        / ("archive%02d" % member["archive"])
        / member["filename"]
    )


def crop(o):
    with Image.open(o["path"]) as im:
        return im.convert("RGB").crop(o["roi"])


def observation_catalog(f, members):
    cams = {x["camera"]: x for x in f["frontends"]}
    for o in f["methods"]["S2_6"]["raw_observations"]:
        cam, t, _ = o["source_key"]
        img = cams[cam]
        i = o["original_detection_index"]
        v = f["views"][cam]
        member = members[img["camera_token"]]
        assert abs(v["camera_timestamp_s"] - t) < 1e-6 and t <= f["render_timestamp_s"] + 1e-6
        assert v["rgb_sha256"] == member["sha256"] == img["rgb_sha256"]
        assert CLASSES[img["class_id"][i]] == o["category"]
        b = img["boxes"][i]
        w, h = b[2] - b[0], b[3] - b[1]
        roi = [
            max(0, int(b[0]) - 20),
            max(0, int(b[1]) - 20),
            min(v["width"], int(b[2]) + 20),
            min(v["height"], int(b[3]) + 20),
        ]
        yield dict(
            key=o["key"],
            scene=f["scene"],
            frame=f["frame_idx"],
            camera=cam,
            time=t,
            token=img["camera_token"],
            path=str(image_path(member)),
            sha256=member["sha256"],
            det=i,
            box=b,
            roi=roi,
            area=w * h,
            short=min(w, h),
            confidence=img["confidence"][i],
            label=o["category"],
        )


def color(value):
    c = value.lower().strip(" .\n")
    return (
        "gray"
        if c == "silver"
        else c if c in "black white gray blue green yellow orange brown red".split() else "unknown"
    )


def visual_result(raw, paint="unknown", body="unknown"):
    try:
        tag = json.loads(raw)["object_tag"]
    except (KeyError, TypeError, ValueError):
        tag = "unknown"
    return dict(
        suggestion=tag,
        color=color(paint),
        body=(
            body.lower().strip()
            if body.lower().strip() in "sedan suv van hatchback pickup truck bus".split()
            else "unknown"
        ),
    )


def decision(binding, obs, result, prior=None):
    orig = binding["original"]
    tag = result["suggestion"]
    risk = obs["confidence"] < 0.80 or len(binding["votes"]) > 1
    comparable = any(
        {orig, tag} <= family for family in ({"car", "truck", "bus"}, {"motorcycle", "bicycle"})
    )
    reason = (
        "agree"
        if tag == orig
        else (
            "reject_family"
            if not comparable
            else "too_small" if obs["short"] < 40 else "trust_vote" if not risk else "correct"
        )
    )
    col = result["color"] if obs["short"] >= 48 else "unknown"
    if prior and prior["evidence"] != obs["key"]:
        if prior["suggestion"] != tag and prior["suggestion"] != "unknown":
            reason = "conflict"
        if prior["color"] not in (col, "unknown"):
            col = "unknown"
    return dict(
        **result,
        adopted=tag if reason == "correct" else orig,
        reason=reason,
        usable_color=col,
        usable_body=result["body"] if obs["short"] >= 48 else "unknown",
        evidence=obs["key"]
    )


class EvidenceStore:
    def __init__(self):
        self.entries = {}

    def commit(self, identity, binding, obs, result, returned, deadline):
        if (
            returned > deadline
            or identity[0] != obs["scene"]
            or identity[2] != binding["uid"]
            or obs["key"] != binding["evidence"]
            or obs["key"] not in binding["history"]
        ):
            return None
        old = self.entries.get(identity)
        if old and old["time"] > obs["time"]:
            return None
        if (
            old
            and old["evidence"] == obs["key"]
            and old["original"] == binding["original"]
            and old["votes"] == binding["votes"]
        ):
            return old
        d = decision(binding, obs, result, old if old and old["evidence"] in binding["history"] else None)
        if old and old["evidence"] == obs["key"] and old["reason"] == "conflict":
            d.update(reason="conflict", adopted=binding["original"])
        if old and old["evidence"] == obs["key"]:
            d["usable_color"] = old["usable_color"]
        self.entries[identity] = dict(
            **d, time=obs["time"], original=binding["original"], votes=binding["votes"], returned=returned
        )
        return self.entries[identity]


def apply_review(payload, updates, arm):
    nodes = []
    predictions = []
    for n, p in zip(payload["nodes"], payload["predictions"], strict=True):
        assert n["node_id"] == p["node_id"] and n["category"] == p["category"]
        r = updates.get(n["node_id"]) if arm else None
        attrs = dict(
            category=r["adopted"] if r else p["category"],
            visual_color=r["usable_color"] if r and arm == 2 else "unknown",
            visual_body=r["usable_body"] if r and arm == 2 else "unknown",
            evidence=r["evidence"] if r else None,
        )
        nodes.append({**n, **attrs})
        predictions.append({**p, **attrs})
    return {**payload, "nodes": nodes, "predictions": predictions}


def load_reviews():
    def load(name):
        return {v["key"]: v["output"] for v in lines(N / (S + name) / "outputs.jsonl")}

    classes = load("class1")
    colors = load("color2")
    bodies = load("body2")
    return {
        k: visual_result(v, colors.get(k, "unknown"), bodies.get(k, "unknown"))
        for k, v in classes.items()
    }


def assemble():
    visual = load_reviews()
    catalog = read(D / "catalog.json")
    store = EvidenceStore()
    updates = {}
    for key, entries in read(D / "bindings.json").items():
        scene, frame = key.split(":")
        changes = {}
        for node, binding in entries.items():
            k = binding["evidence"]
            if not k:
                continue
            obs = catalog[k]
            assert obs["frame"] <= int(frame)
            changes[node] = store.commit(
                (scene, node, binding["uid"]), binding, obs, visual[k], obs["frame"], int(frame)
            )
        updates[key] = changes
    return updates


import re

PAINT = {
    "白": "white",
    "黑": "black",
    "蓝": "blue",
    "灰": "gray",
    "银": "gray",
    "红": "red",
    "绿": "green",
    "黄": "yellow",
    "棕": "brown",
    "橙": "orange",
}
DIR = {
    "左前": "front_left",
    "右前": "front_right",
    "左后": "back_left",
    "右后": "back_right",
    "右": "right",
    "左": "left",
    "前": "front",
    "后": "back",
}
CATS = {
    "小汽车": "car",
    "卡车": "truck",
    "货车": "truck",
    "公交车": "bus",
    "行人": "pedestrian",
    "自行车": "bicycle",
    "摩托车": "motorcycle",
    "车": "car",
    "SUV": "car",
}


def parse_extra(text, answer):
    """Preserve explicit modifiers even when Qwen drops an adjective or changes roles."""
    pattern = r"(小汽车|公交车|货车|卡车|摩托车|自行车|车|SUV|行人)(左前|右前|左后|右后|前|后|左|右)(?:边|方|面|侧)?"
    m = re.search(pattern, text)
    anchor = text[: m.start(2)] if m else ""
    target = text[m.end() :] if m else text

    def paint(x):
        return next((PAINT[c] for c in x if c in PAINT), None)

    def kind(x):
        return next((v for k, v in CATS.items() if k in x), None)

    def body(x):
        return next(
            (
                v
                for k, v in [("SUV", "suv"), ("轿车", "sedan"), ("皮卡", "pickup"), ("厢式车", "van")]
                if k in x
            ),
            None,
        )

    rank = re.search("第([一二三四五12345])", text)
    side = next(
        (
            d
            for w, d in [("右边", "right"), ("左边", "left"), ("右侧", "right"), ("左侧", "left")]
            if not m and w in text
        ),
        None,
    )
    motion = target_motion(target, answer["动作"])
    return dict(
        motion=motion,
        ego_side=side,
        action=answer["动作"],
        target=kind(answer["目标"]) or kind(target),
        color=paint(target),
        body=body(target),
        anchor=kind(anchor),
        anchor_color=paint(anchor),
        anchor_body=body(anchor),
        relation=DIR[m.group(2)] if m else None,
        rank=(
            ("一二三四五".index(rank[1]) + 1 if not rank[1].isdigit() else int(rank[1]))
            if rank
            else int(answer["名次"])
        ),
        static=motion == "static",
    )


def attribute_reasons(node, q, arm, role=""):
    if node["category"] != q["anchor" if role else "target"]:
        return "category"
    if arm == 2:
        for k in ("color", "body"):
            expected = q[role + k]
            if expected and node["visual_" + k] != expected:
                return k + "_unknown" if node["visual_" + k] == "unknown" else k + "_mismatch"
    return "eligible"


def extra_select(nodes, q, arm, pose):
    import numpy as np

    from conceptgraph.navigation.single8_task_20261125 import pair_matches
    from conceptgraph.scenegraph.relation_single8_20261125 import (
        build_edges_from_centers,
    )

    edges = build_edges_from_centers(
        [dict(id=n["node_id"], center=n["center_world_m"]) for n in nodes],
        pose[:2, 2] / np.linalg.norm(pose[:2, 2]),
        max_distance_m=12.0,
    )
    anchors = [n["node_id"] for n in nodes if attribute_reasons(n, q, arm, "anchor_") == "eligible"]
    logs = []
    options = []
    for n in nodes:
        key = n["node_id"]
        why = attribute_reasons(n, q, arm)
        d = float(np.linalg.norm(np.array(n["center_world_m"])[:2] - pose[:2, 3]))
        refs = (
            [a for a in anchors if pair_matches(edges, key, a, q["relation"])[0]] if q["relation"] else []
        )
        if why == "eligible" and q.get("ego_side"):
            lateral = (np.array(n["center_world_m"])[:2] - pose[:2, 3]) @ pose[:2, 0]
            if (lateral if q["ego_side"] == "right" else -lateral) <= 0:
                why = "ego_side"
        if why == "eligible" and q["relation"] and not refs:
            why = "relation"
        required = q.get("motion", "static" if q["static"] else "any")
        if why == "eligible" and required != "any" and n["verified_motion_state"] != required:
            why = "requires_" + required
        if why == "eligible":
            options.append((d, n["original_index"], key))
        logs.append(
            dict(
                id=key,
                reason=why,
                motion=n["verified_motion_state"],
                anchor_reason=attribute_reasons(n, q, arm, "anchor_"),
                witnesses=refs,
                distance=d,
            )
        )
    ranked = [row[2] for row in sorted(options)]
    return dict(
        selected=ranked[q["rank"] - 1] if 1 <= q["rank"] <= len(ranked) else None,
        candidates=ranked,
        trace=logs,
    )


class AsyncReview:
    """One batch in flight, no backlogged observations; join at the decision deadline."""

    def __init__(self, runner):
        from concurrent.futures import ThreadPoolExecutor

        self.worker = ThreadPoolExecutor(1)
        self.runner = runner
        self.pending = None
        self.completed = {}
        self.calls = []
        self.hits = 0
        self.deferred = 0
        self.store = EvidenceStore()

    def submit(self, requests):
        self.poll()
        queue = []
        for identity, b, o in requests:
            if (identity, o["key"]) in self.completed:
                self.hits += 1
            else:
                queue.append((identity, b, o))
        if not queue:
            return
        if self.pending is not None:
            self.deferred += len(queue)
            return
        queue.sort(
            key=lambda e: (len(e[1]["votes"]) > 1, e[2]["confidence"] < 0.8, e[2]["area"]), reverse=True
        )
        self.deferred += max(0, len(queue) - 6)
        self.pending = self.worker.submit(self.runner, queue[:6])

    def poll(self):
        if self.pending and self.pending.done():
            results = self.pending.result()
            self.pending = None
            for ident, o, r, done in results:
                self.completed[ident, o["key"]] = (r, done)
                self.calls.append(dict(identity=ident, key=o["key"], returned=done, result=r))

    def take(self, requests, deadline):
        self.poll()
        updates = {}
        for ident, b, o in requests:
            hit = self.completed.get((ident, o["key"]))
            if hit:
                r = self.store.commit(ident, b, o, *hit, deadline)
                if r:
                    updates[ident[1]] = r
        return updates

    def close(self):
        self.worker.shutdown()
        self.poll()

    def available(self, requests, catalog, deadline):
        """Use a finished view only while its measurement remains on this exact track."""
        self.poll()
        updates = {}
        for ident, b, o in requests:
            keys = [
                k
                for k in b["history"]
                if (ident, k) in self.completed and self.completed[ident, k][1] <= deadline
            ]
            if not keys:
                continue
            key = max(keys, key=lambda k: catalog[k]["time"])
            r = self.store.commit(
                ident, dict(b, evidence=key), catalog[key], *self.completed[ident, key], deadline
            )
            if r:
                updates[ident[1]] = r
        return updates


class OnlineReviewBridge:
    """One bridge per navigator and sequence. Feed only commits from AsyncReview.available."""

    def __init__(self, navigator):
        self.navigator = navigator
        self.ids = {}
        self.sources = {}

    def update(self, scene, frame_idx, vehicle_pose, payload, updates, occupancy_update=None):
        from conceptgraph.completion.navigation_diagnostics import to_nodes

        reviewed = apply_review(payload, updates, 2)
        objects = reviewed["predictions"]
        nodes = {}
        for i, node in to_nodes(objects).items():
            pred = objects[i]
            track = pred["node_id"]
            uid = reviewed["nodes"][i]["measurement"]["state_uid"]
            identity = (scene, track, uid)
            idx = self.ids.setdefault(identity, len(self.ids) + 1)
            node.node_id = idx
            node.velocity = pred.get("velocity_mps", 0.0)
            node.metadata.update(
                source_node_id=track,
                state_uid=uid,
                evidence=pred["evidence"],
                attributes=dict(colors=[pred["visual_color"]], body_types=[pred["visual_body"]]),
            )
            nodes[idx] = node
            self.sources[idx] = identity
        return self.navigator.update(frame_idx, vehicle_pose, nodes, list(nodes), occupancy_update)

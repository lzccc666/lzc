"""Rerun the six-camera mapper from raw sensors with decision-time inference."""

import fcntl
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from conceptgraph.completion import nuscenes_single8_local as local
from conceptgraph.completion.nu_task_replay_20261125 import visible
from conceptgraph.completion.vehicle_frontend import detect_vehicle_frame
from conceptgraph.navigation.visual_review import (
    CLASSES,
    AsyncReview,
    D,
    EvidenceStore,
    M,
    N,
    P,
    R,
    S,
    apply_review,
    crop,
    extra_select,
    image_path,
    lines,
    observation_catalog,
    read,
    run,
    save,
    visual_result,
    write,
)
from scripts.visual_nav_infer import APPEARANCE, Vision, classify


def stats(seconds):
    return dict(
        n=len(seconds),
        mean_ms=1000 * np.mean(seconds),
        median_ms=1000 * np.median(seconds),
        p95_ms=1000 * np.percentile(seconds, 95),
        per_second=1 / np.mean(seconds),
    )


from conceptgraph.completion import nuscenes_full_20261125_run as base

data = P / "dataset/processed/nuscenes_selected99_single8_local_v1"
clock = time.perf_counter


def worker(vision, queue):
    obs = [o for _, _, o in queue]
    pics = [crop(o) for o in obs]
    tags = vision.infer(pics, [classify(o) for o in obs])
    auto = [j for j, o in enumerate(obs) if o["label"] in ("car", "truck", "bus")]
    colors = {}
    bodies = {}
    if auto:
        cars = [pics[j] for j in auto]
        colors = dict(zip(auto, vision.infer(cars, [APPEARANCE] * len(auto), True)))
        bodies = dict(
            zip(auto, vision.infer(cars, [read(D / "policy.json")["body_prompt"]] * len(auto), True))
        )
    return [
        (ident, o, visual_result(tags[j], colors.get(j, "unknown"), bodies.get(j, "unknown")), clock())
        for j, (ident, _, o) in enumerate(queue)
    ]


def cycle(models, vision, s, aug, n, stream, async_mode=False):
    if async_mode and aug:
        agent = AsyncReview(lambda batch: worker(vision, batch))
    cfg = read(data / "method_manifest.json")["configs"]["S2"]
    geo = read(data / "geometry" / f"{s}.json")
    request = next(lines(P / f"dataset/processed/nuscenes_full_20261125_v1/requests/{s}.jsonl.gz"))
    members = read(M / s / "source_members.json")["members"]
    mapper = base.FullS2(OmegaConf.create(cfg), CLASSES)
    registry = {}
    cache = local.relation.CurrentSingle8RelationCache()
    reviews = EvidenceStore()
    catalog = {}
    memo = {}
    last = {}
    for group in request["groups"][:n]:
        i = group["frame_idx"]
        stamp = group["reference_timestamp_us"] / 1e6
        frames = []
        times = {}
        pixels = {}
        contexts = {}
        frontends = []
        views = {}
        sensors = request["sensors"]
        cal = geo["calibrations"]
        pose = lambda r: base.sensor_transform(r, geo["poses"], cal)
        start = clock()
        gpu_s = 0.0
        for camera in base.CHANNELS:
            v = group["views"][camera]
            cam = sensors[v["camera"]]
            path = image_path(members[v["camera"]])
            t = clock()
            with torch.inference_mode():
                det = detect_vehicle_frame(models, path, image_size=960)
            torch.cuda.synchronize()
            gpu_s += clock() - t
            det.pop("image_crops", None)
            rgb = np.array(Image.open(path).convert("RGB"))
            h, w = rgb.shape[:2]
            k = np.array(cal[cam["calibrated_sensor_token"]]["camera_intrinsic"])
            c = pose(cam)
            lid = sensors.get(v["lidar"])
            if lid:
                pts = np.fromfile(image_path(members[v["lidar"]]), np.float32).reshape(-1, 5)
                dep, px = base.projection(pts, base.inverse_transform(c) @ pose(lid), k, h, w)
            else:
                dep = np.zeros((h, w))
                px = {x: np.empty(0, int) for x in ("pixel_y", "pixel_x", "point_index", "depth_m")}
            px["lidar_token"] = v["lidar"]
            pixels[camera] = px
            times[camera] = cam["timestamp_us"] / 1e6
            contexts[camera] = dict(
                camera_token=v["camera"],
                lidar_token=v["lidar"],
                rgb_sha256=members[v["camera"]]["sha256"],
                lidar_sha256=members[v["lidar"]]["sha256"] if lid else None,
            )
            views[camera] = dict(
                camera_timestamp_s=times[camera],
                camera_pose=c.tolist(),
                intrinsic=k.tolist(),
                height=h,
                width=w,
                **contexts[camera],
            )
            frontends.append(
                dict(
                    camera=camera,
                    boxes=det["xyxy"].tolist(),
                    confidence=det["confidence"].tolist(),
                    class_id=det["class_id"].tolist(),
                    **contexts[camera],
                )
            )
            frames.append(
                (
                    camera,
                    base.MappingFrame(
                        i, rgb, dep.astype(float) / 1000.0, k, c, det, str(path), timestamp_s=stamp
                    ),
                )
            )
        t = clock()
        mapper.begin_evidence(s, i)
        mapper._full_context = contexts
        np.random.seed(17 + i)
        pred = mapper.update_group(frames, times, pixels)
        m = local.node_record(
            "S2_6", mapper, pred, s, i, stamp, frames[0][1].camera_pose, registry, cache
        )
        ready = clock()
        calls = []
        hits = 0
        updates = {}
        if aug:
            requests = []
            f = dict(
                scene=s,
                frame_idx=i,
                views=views,
                methods={"S2_6": m},
                frontends=frontends,
                render_timestamp_s=stamp,
            )
            for o in observation_catalog(f, members):
                catalog[o["key"]] = o
            for node in m["nodes"]:
                if not visible(node["center_world_m"], views["CAM_FRONT"]):
                    continue
                meas = node["measurement"]
                ident = (s, node["node_id"], meas["state_uid"])
                hist = meas["observation_keys"]
                candidates = [
                    catalog[k] for k in hist if catalog[k]["short"] >= 28 and catalog[k]["area"] >= 1800
                ]
                if not candidates:
                    continue
                o = max(candidates, key=lambda a: a["area"] * (0.5 + a["confidence"]))
                prev = last.get(ident)
                if (
                    prev
                    and prev["key"] in hist
                    and prev["label"] == o["label"]
                    and o["area"] < 2 * prev["area"]
                ):
                    o = prev
                last[ident] = o
                key = o["key"]
                if async_mode:
                    binding = dict(
                        uid=ident[2],
                        evidence=key,
                        history=hist,
                        original=node["category"],
                        votes=dict(Counter(catalog[k]["label"] for k in hist)),
                    )
                    requests.append((ident, binding, o))
                    continue
                if key not in memo:
                    a = clock()
                    pic = crop(o)
                    tag = vision.infer([pic], [classify(o)])[0]
                    b = clock()
                    paint = body = "unknown"
                    if o["label"] in ("car", "bus", "truck"):
                        paint = vision.infer([pic], [APPEARANCE], True)[0]
                        body = vision.infer([pic], [read(D / "policy.json")["body_prompt"]], True)[0]
                    stop = clock()
                    memo[key] = (visual_result(tag, paint, body), stop)
                    calls.append(
                        dict(
                            key=key,
                            classification=b - a,
                            total=stop - a,
                            raw=[tag, paint, body],
                            available=stop - start,
                        )
                    )
                else:
                    hits += 1
                r, returned = memo[key]
                binding = dict(
                    uid=ident[2],
                    evidence=key,
                    history=hist,
                    original=node["category"],
                    votes=dict(Counter(catalog[k]["label"] for k in hist)),
                )
                updates[node["node_id"]] = reviews.commit(ident, binding, o, r, returned, clock())
            if async_mode:
                before = agent.hits
                agent.submit(requests)
                hits = agent.hits - before
                deadline = clock()
                updates = agent.available(requests, catalog, deadline)
                assert all(u["returned"] <= deadline for u in updates.values())
            m = apply_review(m, updates, 2)
        end = clock()
        if async_mode and aug:
            probe = next(q for q in probes if q["frame"].split(":")[0] == s)
            nodes = [node for node in m["nodes"] if visible(node["center_world_m"], views["CAM_FRONT"])]
            probe_result = extra_select(
                nodes, probe["parsed"], 2, np.array(views["CAM_FRONT"]["camera_pose"])
            )
            probe_result.update(text=probe["text"], id=probe["id"], observation_count=len(requests))
        else:
            probe_result = None
        row = dict(
            probe=probe_result,
            start=start,
            end=end,
            deadline=deadline if aug and async_mode else end,
            scene=s,
            i=i,
            aug=aug,
            frontend=gpu_s,
            projection_io=t - start - gpu_s,
            fusion=ready - t,
            ready=ready - start,
            total=end - start,
            calls=calls,
            hits=hits,
            updates=updates,
            nodes=[(x["node_id"], x["category"]) for x in m["nodes"]],
        )
        write(stream, row)
        stream.flush()
        print(s, i, aug, round(end - start, 3), len(calls), hits, flush=True)
    if aug and async_mode:
        agent.close()
        save(
            Path(stream.name).parent / (s + ".json"),
            dict(calls=agent.calls, hits=agent.hits, deferred=agent.deferred),
        )


if __name__ == "__main__":
    async_mode = "--async" in sys.argv
    probes = [
        q for q in lines(N / (S + "replay3") / "extra.jsonl.gz") if q["arm"] == 2 and q["id"] in (21, 24)
    ]
    scenes = ["scene-0386", "scene-0252"]
    n = int(sys.argv[2])
    out = run(
        sys.argv[1],
        [
            data / "method_manifest.json",
            D / "policy.json",
            *[M / s / "source_members.json" for s in scenes],
        ],
        scenes=scenes,
        frames=n,
        device=torch.cuda.get_device_name(),
        mode="async" if async_mode else "synchronous",
    )
    with (R.parent / "nuscenes_single8_local_v1/local_cuda.lock").open("a+") as lock, (
        out / "frames.jsonl"
    ).open("x") as fp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        models = local.load_models()
        vision = Vision()
        for j, s in enumerate(scenes):
            for aug in [bool(j), not bool(j)]:
                cycle(models, vision, s, aug, n, fp, async_mode)
    rows = list(lines(out / "frames.jsonl"))
    summary = {}
    for arm in (False, True):
        sample = [x for x in rows if x["aug"] == arm and x["i"] > 0]
        summary[str(arm)] = {
            k: stats([x[k] for x in sample])
            for k in ["frontend", "projection_io", "fusion", "ready", "total"]
        }
    if async_mode:
        save(out / "summary.json", summary)
        sys.exit()
    calls = [c for x in rows for c in x["calls"]]
    summary.update(
        single=stats([c["classification"] for c in calls]),
        with_attributes=stats([c["total"] for c in calls]),
        hits=sum(x["hits"] for x in rows),
        calls=len(calls),
    )
    save(out / "summary.json", summary)

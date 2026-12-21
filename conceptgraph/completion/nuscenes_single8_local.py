"""Run the fixed nuScenes single8 experiment on a local CUDA workstation."""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import lzma
import multiprocessing
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from conceptgraph.completion import nuscenes_full_20261125 as source
from conceptgraph.completion import nuscenes_full_20261125_run as base
from conceptgraph.completion import nuscenes_full_20261125_sharedscan as control
from conceptgraph.completion.nuscenes_full_20261125_cpu_runtime_v6 import initialize_cpu_worker
from conceptgraph.completion.nuscenes_full_20261125_single8_context import CONTRACT, PILOT_DATA, PILOT_RUN
from conceptgraph.completion.nuscenes_single8_local_source import (
    DATA, FROZEN, RAW, archive_certificate, local_path, member_plan, read_json, scene_manifest, verify_hash,
)
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory
from conceptgraph.scenegraph import relation_single8_20261125 as relation

RUN_ID = "nuscenes_full_20261125_single8_main_local_v1"
PILOT_ID = "nuscenes_full_20261125_single8_local_technical_v1"
RUN = experiment_directory("nuscenes", "validation", RUN_ID)
PILOT = experiment_directory("nuscenes", "validation", PILOT_ID)
REPORT = PROJECT_ROOT / "outputs/reports/nuscenes_single8_local_v1"
TMP = DATA / "work"
HOLD = PROJECT_ROOT / "doc/交接/20261125/执行状态.json"
LOCK = REPORT / "local_cuda.lock"
ARCHIVE_RECEIPTS = PROJECT_ROOT / "outputs/results/nuscenes/validation/iterations/nuscenes_full_20261125_resource_v1"
SEED = 17
ORIGINAL_NODE = base.node_record
ORIGINAL_CPU = base.cpu_scene
SOURCE_ROWS = source.rows
SOURCE_SHA = source.sha
PROVIDER_SHA = source.sha(relation.__file__)
RESULT_FILES = (
    "frames.jsonl.gz", "sharedscan_frames.jsonl.gz", "sharedscan_complete.json",
    "source_members.json", "frontend_receipt.json",
)
FRAME_FILES = {"frames.jsonl.gz", "sharedscan_frames.jsonl.gz"}


def frame_path(path):
    path = Path(path)
    if path.name in FRAME_FILES:
        compressed = path.with_suffix(".xz")
        if compressed.is_file():
            return compressed
    return path


def evidence_sha(path):
    return SOURCE_SHA(frame_path(path))


def evidence_rows(path):
    path = frame_path(path)
    if path.suffix == ".gz":
        yield from SOURCE_ROWS(path)
        return
    stream = lzma.open(path, "rt", encoding="utf-8") if path.suffix == ".xz" else path.open(encoding="utf-8")
    with stream:
        for line in stream:
            yield json.loads(line)


def compact_frame(path, digest):
    verify_hash(path, digest)
    compressed = path.with_suffix(".xz")
    pending = compressed.with_suffix(".xz.pending")
    uncompressed = hashlib.sha256()
    with gzip.open(path, "rb") as reader, lzma.open(pending, "wb", preset=4) as writer:
        for block in iter(lambda: reader.read(2**20), b""):
            uncompressed.update(block)
            writer.write(block)
    verified = hashlib.sha256()
    with lzma.open(pending, "rb") as reader:
        for block in iter(lambda: reader.read(2**20), b""):
            verified.update(block)
    if uncompressed.digest() != verified.digest():
        raise ValueError(f"Lossless evidence verification failed: {path}")
    pending.replace(compressed)
    return dict(file=compressed.name, original_gzip_sha256=digest, sha256=SOURCE_SHA(compressed),
                uncompressed_sha256=uncompressed.hexdigest())


def prepare():
    if read_json(HOLD)["user_handoff_hold"]["active"]:
        raise PermissionError("Record the user's local continuation before preparation")
    audit = read_json(DATA / "source_audit.json")
    scenes = scene_manifest()
    if (audit["scenes"], audit["frames"], len(audit["archives"])) != (850, 34149, 10):
        raise ValueError("Incomplete scope or audit")
    legacy = read_json(PILOT_DATA / "method_manifest.json")
    prereg = read_json(FROZEN / "phaseB_source_preseal_v1.json")
    original_names = {}
    for old, expected in prereg["source_sha256"].items():
        path = local_path(old)
        actual = source.sha(path)
        if actual != expected and path != PROJECT_ROOT / "conceptgraph/project_paths.py":
            raise ValueError(f"Frozen mapper dependency differs: {path}")
        original_names[str(path)] = dict(historical_sha256=expected, local_sha256=actual)
    weights = {str(local_path(path)): value for path, value in legacy["weights_sha256"].items()}
    for path, digest in weights.items():
        verify_hash(path, digest)
    configs, release, _ = base.configs()
    if configs != legacy["configs"] or legacy["relation_provider_sha256"] != PROVIDER_SHA:
        raise ValueError("Pilot and formal configurations differ")
    critical = [
        Path(__file__), PROJECT_ROOT / "conceptgraph/completion/nuscenes_single8_local_source.py",
        PROJECT_ROOT / "conceptgraph/completion/nuscenes_single8_local_public.py",
        Path(relation.__file__), Path(control.__file__), Path(base.__file__),
    ]
    method = dict(
        seed=SEED, configs=configs, methods=base.METHODS, auxiliary=control.CONTROL,
        relation_contract=CONTRACT, relation_provider_sha256=PROVIDER_SHA,
        relation_protocol_sha256=source.sha(PILOT_DATA / "relation_protocol_v1.json"),
        parent_manifest_sha256=audit["source_manifest_sha256"],
        member_binding_sha256=audit["member_binding_sha256"],
        weights_sha256=weights, old_method_release_sha256=source.sha(release),
        method_dependencies=original_names,
        runtime_sha256={str(path.resolve()): source.sha(path) for path in critical},
        raw_staging=dict(maximum_expected_bytes=sum(a["required_bytes"] for a in audit["archives"]),
                         public_archive_spool_bytes=105 * 2**30,
                         public_attestation="official object ETag, original index windows, exact member positions and sizes, SSH overlap hashes"),
        allocation=read_json(FROZEN / "effective_resource_policy_v8.json"),
        clock=read_json(FROZEN / "overall_execution_clock_v2.json"),
        mapper_parameters_unchanged=True, GT_in_method=False,
        new_frame_storage=dict(codec="xz", preset=4, contents="original JSON Lines bytes",
                               verify_decompressed_sha256=True, historical_gzip_supported=True),
    )
    manifest = dict(scenes=scenes, expected_scenes=850, expected_frames=34149,
                    source_manifest_sha256=audit["source_manifest_sha256"])
    for name, payload in (
        ("manifest.json", manifest), ("method_manifest.json", method),
        ("scene_role_access_overlay_v2.json", read_json(FROZEN / "scene_role_access_overlay_v2.json")),
        ("phaseB_source_preseal_v1.json", prereg),
    ):
        path = DATA / name
        if path.exists():
            if read_json(path) != payload:
                raise ValueError(f"Existing local freeze differs: {path}")
        else:
            source.dump(path, payload)
    REPORT.mkdir(parents=True, exist_ok=True)
    return method


def node_record(method, mapper, predictions, scene, index, stamp, pose, registry, cache):
    payload = ORIGINAL_NODE(method, mapper, predictions, scene, index, stamp, pose, registry, cache)
    return dict(payload, relation_contract=CONTRACT, relation_provider_sha256=PROVIDER_SHA,
                relation_statistics=cache.last_statistics)


def initialize_cpu(data, temporary):
    global DATA, TMP
    DATA, TMP = data, temporary
    initialize_cpu_worker()
    base.DATA = DATA
    base.TMP = TMP
    base.CurrentRelationCache = relation.CurrentSingle8RelationCache
    control.CurrentRelationCache = relation.CurrentSingle8RelationCache
    base.node_record = node_record


def compute_scene(scene, request, temp, receipts, geometry, frontend, io_seconds, attempt):
    if (attempt / "complete.json").is_file():
        main = read_json(attempt / "complete.json")
        aux = read_json(attempt / "sharedscan_complete.json")
    else:
        aux = control.control_scene(scene, request, temp, receipts, geometry, frontend, attempt)
        source.dump(attempt / "sharedscan_complete.json", aux)
        main = ORIGINAL_CPU(scene, request, temp, receipts, geometry, frontend, io_seconds, attempt)
    primary = compact_frame(attempt / "frames.jsonl.gz", main["frames_sha256"])
    auxiliary = compact_frame(attempt / "sharedscan_frames.jsonl.gz", aux["frames_sha256"])
    aux = dict(aux, frames_sha256=auxiliary["sha256"], frame_storage=auxiliary)
    record = dict(main, auxiliary_sharedscan=aux, relation_contract=CONTRACT,
                  frames_sha256=primary["sha256"], frame_storage=primary,
                  relation_provider_sha256=PROVIDER_SHA,
                  method_manifest_sha256=source.sha(DATA / "method_manifest.json"))
    source.dump(attempt / "worker_complete.json", record)
    return record


def verify_frames(scene, attempt, record):
    if record["counts"]["frames"] != scene["frames"] or record["relation_contract"] != CONTRACT:
        raise ValueError(f"Wrong scene denominator or relation contract: {scene['scene']}")
    verify_hash(frame_path(attempt / "frames.jsonl.gz"), record["frames_sha256"])
    verify_hash(attempt / "source_members.json", record["source_members_sha256"])
    verify_hash(frame_path(attempt / "sharedscan_frames.jsonl.gz"), record["auxiliary_sharedscan"]["frames_sha256"])
    verify_hash(attempt / "frontend_receipt.json", record["frontend_receipt_sha256"])


def publish(scene, root, attempt, record):
    record = dict(record, frontend_receipt_sha256=source.sha(attempt / "frontend_receipt.json"),
                  accepted_attempt=str(attempt))
    verify_frames(scene, attempt, record)
    for name, payload in (("complete.json", record),
                          ("sharedscan_complete.json", record["auxiliary_sharedscan"])):
        path = attempt / name
        if path.is_symlink():
            if read_json(path) != payload:
                raise ValueError(f"Historical record differs: {path}")
            continue
        pending = path.with_suffix(".pending")
        source.dump(pending, payload, exclusive=False)
        pending.replace(path)
    for name in RESULT_FILES:
        evidence = frame_path(attempt / name)
        alias = root / evidence.name
        if alias.is_symlink():
            if alias.resolve() != evidence.resolve():
                raise ValueError(f"Incomplete prior publication points elsewhere: {alias}")
        else:
            alias.symlink_to(evidence.relative_to(root))
        if evidence.name != name:
            (attempt / name).unlink(missing_ok=True)
    pending = root / ".complete.pending"
    source.dump(pending, record, exclusive=False)
    pending.rename(root / "complete.json")
    return record


class LocalSensors:
    def __init__(self):
        self.by_scene = defaultdict(list)
        self.ledgers = {}
        self.transport = {}
        for entries in member_plan().values():
            for row in entries.values():
                self.by_scene[row["scene"]].append(row)

    def ready(self, name):
        numbers = {row["archive"] for row in self.by_scene[name]}
        return all((RAW / f"archive{n:02d}/complete.json").is_file() for n in numbers)

    def member(self, row, mini=False):
        number = row["archive"]
        if mini:
            return PROJECT_ROOT / "dataset/raw/nuscenes_mini" / row["filename"], None
        root = RAW / f"archive{number:02d}"
        if number not in self.ledgers:
            receipt = read_json(root / "complete.json")
            expected = archive_certificate(number)
            if receipt["archive_sha256"] != expected["archive_sha256"]:
                from conceptgraph.completion.nuscenes_single8_local_public import CDN, MAX_TAR_PADDING, WINDOW, index_inputs

                transport = receipt["official_public_transport"]
                _, _, points, inflated = index_inputs(expected)
                required = (
                    receipt["frozen_archive_sha256"] == expected["archive_sha256"],
                    receipt["frozen_index_sha256"] == expected["seek_index_sha256"],
                    transport["url"] == CDN + Path(expected["archive"]).name,
                    transport["compressed_sha256"] == receipt["archive_sha256"],
                    transport["multipart_etag_checked"], receipt["gzip_crc_checked"],
                    receipt["exact_frozen_member_offsets_and_sizes"],
                    receipt["frozen_checkpoint_count"] == len(points),
                    receipt["frozen_checkpoint_window_bytes"] == WINDOW,
                    receipt["frozen_uncompressed_bytes"] == inflated,
                    receipt["trailing_zero_padding_bytes"] == receipt["uncompressed_archive_bytes"] - inflated,
                    0 <= receipt["trailing_zero_padding_bytes"] <= MAX_TAR_PADDING,
                )
                if not all(required):
                    raise ValueError(f"Wrong official transport attestation: {number}")
            path = root / "members.jsonl.gz"
            verify_hash(path, receipt["member_ledger_sha256"])
            self.ledgers[number] = {item["filename"]: item["sha256"] for item in source.rows(path)}
            self.transport[number] = receipt["archive_sha256"]
        return root / row["filename"], self.ledgers[number][row["filename"]]

    def materialize(self, scene, temporary, mini=False):
        rows = self.by_scene[scene]
        if sum(row["bytes"] for row in rows) > 512 * 2**20:
            raise OSError("Frozen scene exceeds the temporary disk budget")
        receipts = {}
        for row in rows:
            origin, expected = self.member(row, mini)
            target = temporary / row["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if origin.stat().st_size != row["bytes"]:
                raise ValueError(f"Wrong sensor size: {origin}")
            digest = source.sha(origin)
            if expected is not None and expected != digest:
                raise ValueError(f"Staged sensor changed: {origin}")
            os.link(origin.resolve(), target)
            receipts[row["token"]] = dict(
                row, path=str(target), sha256=digest,
                archive_sha256=archive_certificate(row["archive"])["archive_sha256"] if not mini else None,
                transport_archive_sha256=self.transport.get(row["archive"]) if not mini else None,
            )
        return receipts


def load_models():
    import numpy as np
    import torch
    from conceptgraph.completion.vehicle_frontend import configure_vehicle_prompts
    from conceptgraph.scripts.streamlined_detections import load_detection_models

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    models = load_detection_models(type("Config", (), {"device": "cuda:0"})())
    configure_vehicle_prompts(models)
    for model in models[:3]:
        if hasattr(model, "eval"):
            model.eval()
    return models


def geometry_for(scenes):
    cache = DATA / "geometry"
    cache.mkdir(exist_ok=True)
    missing = [scene for scene in scenes if not (cache / f"{scene['scene']}.json").is_file()]
    if missing:
        poses, calibrations = base.geometry_tables({"scenes": missing})
        for scene in missing:
            request = next(source.rows(scene["request"]))
            needed = request["sensors"].values()
            source.dump(cache / f"{scene['scene']}.json", dict(
                poses={row["ego_pose_token"]: poses[row["ego_pose_token"]] for row in needed},
                calibrations={row["calibrated_sensor_token"]: calibrations[row["calibrated_sensor_token"]] for row in needed},
            ))
    return cache


def check_budget(method, run, gpu_seconds):
    policy = method["allocation"]
    if time.time() >= method["clock"]["absolute_deadline_unix"]:
        raise TimeoutError("Frozen full experiment wall-clock deadline reached")
    if gpu_seconds >= policy["GPU_occupied_s"]:
        raise TimeoutError("Frozen GPU-occupancy budget reached")
    if shutil.disk_usage(run).free < policy["minimum_free_bytes"]:
        raise OSError("Free disk below the experiment guard")
    if base.snapshot_size(DATA) - base.snapshot_size(TMP) + base.snapshot_size(run) > policy["nu_persistent_bytes"]:
        raise OSError("Prediction and evaluation evidence exceeded the frozen nuScenes budget")
    if base.snapshot_size(TMP) > policy["temporary_disk_bytes"]:
        raise OSError("Retained temporary work exceeded the frozen disk guard")


def stable_size(folder):
    total = 0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        total += stable_size(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                except FileNotFoundError:
                    continue
    except FileNotFoundError:
        pass
    return total


def restore_frontend(root, scene, receipts, temp):
    for path in sorted(root.glob("attempts/*/frontend_receipt.json"), reverse=True):
        prior_members = read_json(path.parent / "source_members.json")
        if prior_members["request_sha256"] != scene["request_sha256"]:
            continue
        if ({key: value["sha256"] for key, value in receipts.items()} !=
                {key: value["sha256"] for key, value in prior_members["members"].items()}):
            continue
        old = read_json(path)
        detections = old["detections"]
        if not detections or any(not Path(value["path"]).is_file() for value in detections.values()):
            continue
        destination = temp / "_this_run_detections"
        destination.mkdir()
        for token, value in detections.items():
            verify_hash(value["path"], value["sha256"])
            target = destination / f"{token}.pkl.gz"
            os.link(value["path"], target)
            detections[token] = dict(value, path=str(target))
        return dict(old, detections=detections, reused_frontend=str(path), new_gpu_calls=0)
    return None


def run_batch(run, scenes, *, mini=False, sensors=None):
    import torch

    if not scenes:
        return []
    run.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)
    base.TMP = TMP
    base.DATA = DATA
    base.snapshot_size = stable_size
    method = read_json(DATA / "method_manifest.json")
    for path, digest in method["runtime_sha256"].items():
        verify_hash(path, digest)
    if sensors is None:
        sensors = LocalSensors()
    geometry = geometry_for(scenes)
    records = []
    attempts = run / "runtime_attempts"
    attempts.mkdir(exist_ok=True)
    prior_gpu = read_json(source.REPORT / "GPU_resource_pilot_summary.json")["total_GPU_occupied_s"]
    prior_gpu += sum(read_json(p)["wall_s"] for p in RUN.glob("runtime_attempts/*/GPU_release.json"))
    prior_gpu += sum(read_json(p)["wall_s"] for p in PILOT.glob("runtime_attempts/*/GPU_release.json"))
    if any(not (p.parent / "GPU_release.json").is_file() for p in
           list(RUN.glob("runtime_attempts/*/GPU_acquired.json")) + list(PILOT.glob("runtime_attempts/*/GPU_acquired.json"))):
        raise RuntimeError("An earlier GPU lease lacks a closure receipt")
    session = attempts / f"local_{time.time_ns()}"
    session.mkdir()
    started = time.monotonic()
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source.dump(session / "GPU_acquired.json", dict(utc=source.now(), pid=os.getpid(), prior_gpu_s=prior_gpu))
        try:
            check_budget(method, run, prior_gpu)
            models = None
            pending = {}
            max_pending = 1 if mini else 3

            def finish(block=False):
                done = [future for future in pending if future.done()]
                if block and not done and pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    scene, root, attempt = pending.pop(future)
                    try:
                        record = publish(scene, root, attempt, future.result())
                    except Exception as exc:
                        source.dump(attempt / "failed.json", dict(scene=scene["scene"], utc=source.now(),
                                    error=repr(exc), full_denominator_retained=True))
                        raise
                    records.append(record)
                    print(json.dumps(dict(scene=scene["scene"], frames=scene["frames"],
                                          gpu_images=record["counts"]["actual_GPU_image_calls"])), flush=True)

            with ProcessPoolExecutor(max_workers=max_pending, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=initialize_cpu, initargs=(DATA, TMP)) as pool:
                for scene in scenes:
                    finish()
                    while len(pending) >= max_pending:
                        finish(block=True)
                    name = scene["scene"]
                    root = run / name
                    root.mkdir(exist_ok=True)
                    sealed = root / "complete.json"
                    if sealed.is_file():
                        record = read_json(sealed)
                        verify_frames(scene, root, record)
                        records.append(record)
                        continue
                    recoverable = sorted(root.glob("attempts/*/worker_complete.json"))
                    if recoverable:
                        worker = recoverable[-1]
                        records.append(publish(scene, root, worker.parent, read_json(worker)))
                        continue
                    raw_evidence = sorted(root.glob("attempts/*/complete.json"))
                    if raw_evidence:
                        attempt = raw_evidence[-1].parent
                        worker = compute_scene(scene, None, None, None, None, None, None, attempt)
                        records.append(publish(scene, root, attempt, worker))
                        continue
                    input_bytes = sum(row["bytes"] for row in sensors.by_scene[name])
                    while pending and stable_size(TMP) + input_bytes + 64 * 2**20 > 512 * 2**20:
                        finish(block=True)
                    if stable_size(TMP) + input_bytes > 512 * 2**20:
                        raise OSError("Insufficient temporary space for the next frozen scene")
                    check_budget(method, run, prior_gpu + time.monotonic() - started)
                    attempt = root / "attempts" / session.name
                    attempt.mkdir(parents=True)
                    temp = TMP / f"{name}__{session.name}"
                    temp.mkdir()
                    try:
                        tick = time.monotonic()
                        request = next(source.rows(scene["request"]))
                        receipts = sensors.materialize(name, temp, mini)
                        io_seconds = time.monotonic() - tick
                        source.dump(attempt / "source_members.json", dict(
                            request_sha256=scene["request_sha256"], members=receipts, GT_in_method=False,
                        ))
                        frontend = restore_frontend(root, scene, receipts, temp)
                        if frontend is None:
                            if models is None:
                                models = load_models()
                                torch.cuda.reset_peak_memory_stats()
                            frontend = base.gpu_scene(models, request, temp)
                        source.dump(attempt / "frontend_receipt.json", dict(
                            (key, value) for key, value in frontend.items() if key != "detections"
                        ) | {"detections": frontend["detections"]})
                        future = pool.submit(compute_scene, scene, request, temp, receipts,
                                             geometry / f"{name}.json", frontend, io_seconds, attempt)
                        pending[future] = (scene, root, attempt)
                    except Exception as exc:
                        source.dump(attempt / "failed.json", dict(scene=name, utc=source.now(),
                                    error=repr(exc), full_denominator_retained=True))
                        raise
                while pending:
                    finish(block=True)
            check_budget(method, run, prior_gpu + time.monotonic() - started)
            peak = torch.cuda.max_memory_reserved() if models is not None else 0
        finally:
            source.dump(session / "GPU_release.json", dict(utc=source.now(), wall_s=time.monotonic() - started))
            fcntl.flock(lock, fcntl.LOCK_UN)
    source.dump(session / "summary.json", dict(scenes=len(records), peak_reserved_cuda_bytes=peak,
                wall_s=time.monotonic()-started, mini_technical_only=mini))
    return records


def verify_online_relations(run, scenes):
    from conceptgraph.completion.nuscenes_full_20261125_single8_reedge import reedge

    def verify(payload, heading):
        online_fields = {"relation_contract", "relation_statistics", "relation_provider_sha256"}
        legacy_schema = {key: value for key, value in payload.items() if key not in online_fields}
        if reedge(legacy_schema, heading)[0] != payload:
            raise ValueError("Online mapping and independent single8 re-encoding differ")

    audited = 0
    for scene in scenes:
        root = run / scene["scene"]
        forward = {}
        for frame in evidence_rows(root / "frames.jsonl.gz"):
            heading = [row[2] for row in frame["views"]["CAM_FRONT"]["camera_pose"][:2]]
            forward[frame["sample_token"]] = heading
            for payload in frame["methods"].values():
                verify(payload, heading)
                audited += 1
        for frame in evidence_rows(root / "sharedscan_frames.jsonl.gz"):
            payload = frame["payload"]
            verify(payload, forward[frame["sample_token"]])
            audited += 1
    if audited != sum(scene["frames"] for scene in scenes) * 7:
        raise ValueError("Wrong seven-condition denominator")
    return audited


def pilot():
    frozen = prepare()
    scenes = [s for s in scene_manifest() if s["scene"] in {"scene-0061", "scene-0103"}]
    pending = [scene for scene in scenes if not (PILOT / scene["scene"] / "complete.json").is_file()]
    run_batch(PILOT, pending, mini=True)
    checks = verify_online_relations(PILOT, scenes)
    result = dict(complete=True, scope="local mini technical check only", scenes=len(scenes),
                  frames=sum(s["frames"] for s in scenes), method_frames=checks,
                  source_manifest_sha256=frozen["parent_manifest_sha256"], GT_used=False)
    source.dump(PILOT / "technical_complete.json", result, False)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "pilot"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        pilot()

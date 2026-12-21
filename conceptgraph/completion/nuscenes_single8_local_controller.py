"""Complete the frozen nuScenes experiment from locally sealed sensor inputs."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from conceptgraph.completion import nuscenes_single8_local as runtime
from conceptgraph.completion.nuscenes_single8_local_source import (
    DATA, FROZEN, RAW, local_path, read_json, verify_hash,
)
from conceptgraph.project_paths import experiment_directory

source = runtime.source
PILOT_SCENES = {"scene-0061", "scene-0103"}
CACHE_SCENES = {"scene-0553", "scene-0916", "scene-1100"}
SCORER_STAGES = ("evaluation", "sharedscan_evaluation", "statistics")
NAVIGATION_PREFIX = "nu_task_single8_20261125_"
NAVIGATION_CHANNELS = ("retrieval", "confirmation")


def task_run(channel):
    return experiment_directory("nuscenes", "validation", f"{NAVIGATION_PREFIX}{channel}_local_v1")


def existing_evidence_size():
    historical = (
        FROZEN, runtime.PILOT_DATA, runtime.PILOT_RUN, runtime.ARCHIVE_RECEIPTS,
        source.REPORT,
    )
    return sum(runtime.stable_size(path) for path in historical)


def gpu_seconds():
    prior = read_json(source.REPORT / "GPU_resource_pilot_summary.json")["total_GPU_occupied_s"]
    for run in (runtime.RUN, runtime.PILOT):
        prior += sum(read_json(p)["wall_s"] for p in run.glob("runtime_attempts/*/GPU_release.json"))
    return prior


def budget(method, run, occupied, original_check=runtime.check_budget):
    original_check(method, run, occupied)
    total = existing_evidence_size() + runtime.stable_size(runtime.RUN) + runtime.stable_size(runtime.PILOT)
    total += runtime.stable_size(DATA) - runtime.stable_size(runtime.TMP)
    total += sum(runtime.stable_size(task_run(channel)) for channel in NAVIGATION_CHANNELS)
    if total > method["allocation"]["nu_persistent_bytes"]:
        raise OSError(f"Historical and local nuScenes evidence use {total} bytes")


def promote_pilot(scene, sensors, origin, *, required):
    name = scene["scene"]
    root = runtime.RUN / name
    saved = read_json(origin / "complete.json")
    if saved["request_sha256"] != scene["request_sha256"] or saved["relation_provider_sha256"] != runtime.PROVIDER_SHA:
        raise ValueError(f"Pilot source or relation provider differs: {name}")
    verify_hash(origin / "source_members.json", saved["source_members_sha256"])
    members = read_json(origin / "source_members.json")["members"]
    planned = sensors.by_scene[name]
    if set(members) != {row["token"] for row in planned}:
        raise ValueError(f"Pilot member scope differs: {name}")
    for row in planned:
        path, digest = sensors.member(row)
        old = members[row["token"]]
        if digest != old["sha256"] or any(old[key] != row[key] for key in ("filename", "offset", "archive", "bytes")):
            if required:
                raise ValueError(f"Pilot byte or binding mismatch: {row['filename']}")
            print(f"{name}: cached mini source differs at {row['filename']}; computing from staged source", flush=True)
            return False
        verify_hash(path, digest)
    root.mkdir(exist_ok=True)
    attempt = root / "attempts/reused_single8_pilot"
    attempt.mkdir(parents=True, exist_ok=True)
    for filename in runtime.RESULT_FILES:
        evidence = runtime.frame_path(origin / filename)
        link = attempt / evidence.name
        if not link.is_symlink():
            link.symlink_to(evidence)
        elif link.resolve() != evidence.resolve():
            raise ValueError(f"Pilot reuse alias differs: {link}")
    runtime.publish(scene, root, attempt, dict(
        saved, reused_from=str(origin), new_GPU_calls=0,
        verified_input_archive_sha256={str(row['archive']): sensors.transport[row['archive']] for row in planned},
        method_manifest_sha256=source.sha(DATA / "method_manifest.json"),
    ))
    return True


def verify_all(scenes):
    counts = Counter()
    for scene in scenes:
        root = runtime.RUN / scene["scene"]
        record = read_json(root / "complete.json")
        runtime.verify_frames(scene, root, record)
        counts.update(record["counts"])
    if (len(scenes), counts["frames"], counts["actual_GPU_image_calls"]) != (850, 34149, 204894):
        raise ValueError(f"Formal inference denominators differ: {counts}")
    return dict(complete=True, scenes=len(scenes), expected_scenes=850, counts=dict(counts),
                relation_contract=runtime.CONTRACT, source_manifest_sha256=source.sha(DATA / "manifest.json"),
                completed_utc=source.now(), total_gpu_occupied_s=gpu_seconds(), GT_in_method=False)


def score_phase(stage, data, run):
    from conceptgraph.completion import nuscenes_full_20261125_single8_evaluate as evaluator

    evaluator.DATA, evaluator.RUN = data, run
    source.rows, source.sha = runtime.evidence_rows, runtime.evidence_sha
    manifest = read_json(data / "manifest.json")
    scope = dict(expected_scenes=len(manifest["scenes"]),
                 expected_frames=sum(scene["frames"] for scene in manifest["scenes"]))
    if stage == "evaluation":
        if not (data / "evaluation_protocol.json").is_file():
            evaluator.freeze()
        evaluator.evaluate()
    elif stage == "sharedscan_evaluation":
        from conceptgraph.completion import nuscenes_full_20261125_single8_sharedscan_evaluate as auxiliary

        auxiliary.base.DATA, auxiliary.base.RUN = data, run
        if scope["expected_scenes"] == 99:
            def dump_auxiliary(path, record):
                if path == run / "sharedscan_evaluation/summary.json":
                    record.update(scope, evaluated_scenes=99-len(record["pending"]))
                source.dump(path, record)

            auxiliary.source = SimpleNamespace(sha=source.sha, rows=source.rows, dump=dump_auxiliary)
        auxiliary.main()
    elif stage == "statistics":
        from conceptgraph.completion import nuscenes_full_20261125_single8_statistics as statistics

        statistics.DATA, statistics.RUN = data, run
        if not (data / "statistics_protocol_v1.json").is_file():
            statistics.freeze()
        statistics.run()


def configure_auxiliary():
    original = read_json(FROZEN / "sharedscan_auxiliary_protocol_v1.json")
    paths = {str(local_path(path)): digest for path, digest in original["source_sha256"].items()}
    for path, digest in paths.items():
        verify_hash(path, digest)
    name = DATA / "sharedscan_auxiliary_protocol_v1.json"
    payload = dict(original, source_sha256=paths, relation_contract=runtime.CONTRACT)
    if name.exists():
        if read_json(name) != payload:
            raise ValueError("Local auxiliary protocol differs")
    else:
        source.dump(name, payload)


def checked_score(stage, method, *, data=DATA, run=runtime.RUN):
    target = run / stage
    summary = target / "summary.json"
    if summary.is_file() and read_json(summary)["complete"]:
        return
    if target.exists():
        historic = run / "failed_evaluation_attempts"
        historic.mkdir(exist_ok=True)
        target.rename(historic / f"{stage}_{time.time_ns()}")
    worker = multiprocessing.get_context("spawn").Process(target=score_phase, args=(stage, data, run))
    worker.start()
    try:
        while worker.is_alive():
            worker.join(10)
            if worker.is_alive():
                budget(method, run, gpu_seconds())
    except BaseException:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        raise
    if worker.exitcode != 0 or not summary.is_file() or not read_json(summary)["complete"]:
        raise RuntimeError(f"Evaluation phase did not seal: {stage}")


def technical_scoring(method, scenes):
    pilot = runtime.PILOT
    status = read_json(pilot / "technical_complete.json")
    if not status["complete"] or status["method_frames"] != 553:
        raise ValueError("Local mapping preflight incomplete")
    data = DATA / "technical_evaluation_protocol"
    data.mkdir(exist_ok=True)
    if not (data / "manifest.json").is_file():
        selected = [scene for scene in scenes if scene["scene"] in PILOT_SCENES]
        source.dump(data / "manifest.json", dict(scenes=selected))
        source.dump(data / "scene_role_access_overlay_v2.json",
                    read_json(DATA / "scene_role_access_overlay_v2.json"))
        source.dump(pilot / "inference_complete.json", dict(complete=True, technical_only=True))
    checked_score("evaluation", method, data=data, run=pilot)
    return dict(**status, evaluation_sha256=source.sha(pilot / "evaluation/summary.json"))


def storage_check(method):
    data = DATA / "technical_evaluation_protocol"
    pilot = runtime.PILOT
    run = pilot / "xz_scoring_check"
    run.mkdir(exist_ok=True)
    for name in sorted(PILOT_SCENES):
        original, dest = pilot / name, run / name
        dest.mkdir(exist_ok=True)
        saved = read_json(original / "complete.json")
        for filename, record in (("frames.jsonl.gz", saved),
                                 ("sharedscan_frames.jsonl.gz", saved["auxiliary_sharedscan"])):
            input_path = dest / filename
            if not (dest / input_path.with_suffix(".xz").name).is_file():
                if not input_path.is_symlink():
                    input_path.symlink_to(original / filename)
                record["frame_storage"] = runtime.compact_frame(input_path, record["frames_sha256"])
                input_path.unlink()
            record["frames_sha256"] = runtime.evidence_sha(input_path)
        source.dump(dest / "complete.json", saved, False)
        source.dump(dest / "sharedscan_complete.json", saved["auxiliary_sharedscan"], False)
    source.dump(run / "inference_complete.json", dict(complete=True, technical_only=True), False)
    for name in ("sharedscan_auxiliary_protocol_v1.json", "phaseB_source_preseal_v1.json"):
        source.dump(data / name, read_json(DATA / name), False)
    for stage in SCORER_STAGES:
        checked_score(stage, method, data=data, run=run)
    first = read_json(pilot / "evaluation/summary.json")
    second = read_json(run / "evaluation/summary.json")
    for field in ("frames", "node", "relations", "motion", "bylog", "by_access_role"):
        if first[field] != second[field]:
            raise ValueError(f"Lossless compression changed technical evaluation: {field}")
    for name in PILOT_SCENES:
        filename = f"{name}.jsonl.gz"
        if list(runtime.SOURCE_ROWS(pilot / "evaluation" / filename)) != list(runtime.SOURCE_ROWS(run / "evaluation" / filename)):
            raise ValueError(f"Lossless compression changed a frame evaluation: {name}")
    if (read_json(run / "sharedscan_evaluation/summary.json")["source_counts"]["frames"],
        read_json(run / "statistics/summary.json")["frames"]) != (79, 79):
        raise ValueError("Technical scoring denominator changed")
    output = dict(complete=True, technical_only=True, frames=79, evaluation_matches_gzip=True,
                  sharedscan_scoring_verified=True, statistics_verified=True,
                  scored_with_official_GT=True, GT_in_method=False)
    source.dump(run / "technical_only.json", output, False)
    return output


def verify_task_manifest(task_base, method_only=False):
    manifest = read_json(task_base.DATA / "manifest.json")
    for key in ("source_sha256", "frozen_inputs_sha256"):
        for path, digest in manifest[key].items():
            path = local_path(path)
            if method_only and key == "frozen_inputs_sha256" and path != task_base.DATA / "method_tasks.jsonl":
                continue
            verify_hash(path, digest)
    return manifest


def navigation(method_budget):
    from conceptgraph.completion import nu_task_single8_20261125 as task

    task_base = task.base
    task_base.verify = lambda *, method_only=False: verify_task_manifest(task_base, method_only)
    task_base.rows = runtime.evidence_rows
    if task.CHANNELS != NAVIGATION_CHANNELS:
        raise ValueError("Frozen navigation channels differ")
    scenes = Counter(row["scene"] for row in task_base.rows(task.DATA / "method_tasks.jsonl"))
    if sum(scenes.values()) != 2315:
        raise ValueError("Wrong frozen navigation task denominator")
    result = {}
    for channel in task.CHANNELS:
        task.configure(channel)
        root = task_run(channel)
        task_base.RUN_ID = root.name
        aggregates = {}
        for scene in sorted(scenes):
            budget(method_budget, runtime.RUN, gpu_seconds())
            folder = root / scene
            receipt = folder / "method_receipt.json"
            if not receipt.is_file():
                task_base.infer(scene, runtime.frame_path(runtime.RUN / scene / "frames.jsonl.gz"))
            complete = folder / "evaluation_summary.json"
            if not complete.is_file():
                task_base.evaluate(scene)
            for protocol, methods in read_json(complete)["methods"].items():
                for method, counts in methods.items():
                    aggregates.setdefault(protocol, {}).setdefault(method, Counter()).update(counts)
        for method in task_base.METHODS:
            if sum(group[method]["tasks"] for group in aggregates.values()) != 2315:
                raise ValueError(f"Incomplete navigation denominator for {channel}/{method}")
        result[channel] = dict(run=str(root), total_scenes=len(scenes), protocols=aggregates)
    source.dump(runtime.RUN / "navigation_summary.json", dict(complete=True, counts=result))


def write_status(**fields):
    state = read_json(runtime.HOLD)
    state["formal_experiment"].update(fields)
    pending = runtime.HOLD.with_suffix(".pending")
    source.dump(pending, state, False)
    pending.replace(runtime.HOLD)


def run():
    scope = read_json(runtime.HOLD)["formal_experiment"].get("authorized_scope_scenes")
    if scope != 850:
        raise PermissionError(f"This archived entry point requires explicit authorization for 850 scenes, current scope is {scope}")
    method = runtime.prepare()
    scenes = read_json(DATA / "manifest.json")["scenes"]
    technical = technical_scoring(method, scenes)
    configure_auxiliary()
    storage = storage_check(method)
    runtime.RUN.mkdir(exist_ok=True)
    release = runtime.RUN / "local_execution_release.json"
    if not release.exists():
        source.dump(release, dict(
            user_authorized_local=True, preflight=technical, lossless_storage_preflight=storage,
            method_manifest_sha256=source.sha(DATA / "method_manifest.json"),
            controller_sha256=source.sha(__file__),
            start_utc=source.now(), scope_scenes=850, historic_clock_preserved=True,
        ))
    else:
        verify_hash(Path(__file__), read_json(release)["controller_sha256"])
    write_status(state="local_source_and_inference", local_preflight_passed=True)
    runtime.check_budget = budget
    sensors = runtime.LocalSensors()
    previous = read_json(runtime.PILOT_DATA / "manifest.json")
    reused_scenes = {item["scene"] for item in previous["scenes"]}
    deadline = method["clock"]["absolute_deadline_unix"]
    while True:
        if time.time() >= deadline:
            raise TimeoutError("Frozen full experiment wall-clock deadline reached")
        pending = [scene for scene in scenes if not (runtime.RUN / scene["scene"] / "complete.json").is_file()]
        if not pending:
            break
        ready = [scene for scene in pending if sensors.ready(scene["scene"])]
        next_batch = []
        for scene in ready:
            name = scene["scene"]
            if name in reused_scenes:
                promote_pilot(scene, sensors, runtime.PILOT_RUN / name, required=True)
            elif not ((runtime.PILOT / name / "complete.json").is_file() and
                      promote_pilot(scene, sensors, runtime.PILOT / name, required=False)):
                next_batch.append(scene)
        if next_batch:
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "lzc-nu-single8-warm-cache"],
                              check=False).returncode == 0:
                time.sleep(20)
                continue
            batch = next_batch[:30]
            runtime.run_batch(runtime.RUN, batch)
            write_status(started=True, state="local_inference_running")
        elif not ready:
            transfer = subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "lzc-nu-single8-members"],
                check=False,
            )
            if transfer.returncode:
                absent = [n for n in range(1, 11) if not (RAW / f"archive{n:02d}/complete.json").is_file()]
                raise RuntimeError(f"Certified sensor staging stopped with pending archives: {absent}")
            time.sleep(20)
        source.dump(runtime.REPORT / "progress.json", dict(
            utc=source.now(), sealed_scenes=sum((runtime.RUN / s["scene"] / "complete.json").is_file() for s in scenes),
            expected_scenes=850, expected_frames=34149, labeled_evaluation_started=False,
        ), False)
    signal = runtime.RUN / "inference_complete.json"
    if not signal.is_file():
        source.dump(signal, verify_all(scenes))
    write_status(state="local_full_inference_sealed")
    for stage in SCORER_STAGES:
        checked_score(stage, method)
    if not (runtime.RUN / "navigation_summary.json").is_file():
        navigation(method)
    budget(method, runtime.RUN, gpu_seconds())
    source.dump(runtime.RUN / "full_experiment_complete.json", dict(
        complete=True, completed_utc=source.now(), scenes=850, frames=34149, navigation_tasks=2315,
        receipts={name: source.sha(runtime.RUN / name) for name in (
            "inference_complete.json", "evaluation/summary.json", "sharedscan_evaluation/summary.json",
            "statistics/summary.json", "navigation_summary.json",
        )},
    ), False)
    write_status(state="local_full_experiment_complete", started=True)


def warm_cache():
    method = runtime.prepare()
    runtime.check_budget = budget
    scenes = [scene for scene in read_json(DATA / "manifest.json")["scenes"] if scene["scene"] in CACHE_SCENES]
    if len(scenes) != len(CACHE_SCENES):
        raise ValueError("Warm cache selection differs from the frozen request list")
    pending = [scene for scene in scenes if not (runtime.PILOT / scene["scene"] / "complete.json").is_file()]
    runtime.run_batch(runtime.PILOT, pending, mini=True)
    verified = runtime.verify_online_relations(runtime.PILOT, scenes)
    source.dump(runtime.PILOT / "warm_cache_complete.json", dict(
        complete=True, technical_only=True, scenes=[scene["scene"] for scene in scenes],
        method_frames=verified, method_manifest_sha256=source.sha(DATA / "method_manifest.json"),
        later_formal_reuse_requires_independent_source_byte_comparison=True, GT_in_method=False,
    ), False)
    budget(method, runtime.PILOT, gpu_seconds())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "warm-cache"))
    args = parser.parse_args()
    if args.command == "check":
        method = runtime.prepare()
        result = technical_scoring(method, read_json(DATA / "manifest.json")["scenes"])
        print(json.dumps(result), flush=True)
    elif args.command == "warm-cache":
        warm_cache()
    else:
        run()

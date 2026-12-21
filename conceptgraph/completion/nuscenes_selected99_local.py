"""Freeze and stage the 99 already selected nuScenes scenes for this thesis."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conceptgraph.completion import nuscenes_single8_local as runtime
from conceptgraph.completion import nuscenes_single8_local_controller as controller
from conceptgraph.completion import nuscenes_single8_local_public as public
from conceptgraph.completion import nuscenes_single8_local_source as frozen
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory

ID = "nuscenes_selected99_single8_local_v1"
DATA = PROJECT_ROOT / "dataset/processed" / ID
RAW = PROJECT_ROOT / "dataset/raw" / ID
REPORT = PROJECT_ROOT / "outputs/reports" / ID
RUN = experiment_directory("nuscenes", "validation", ID)
SELECTIONS = {
    "original50": PROJECT_ROOT / "outputs/project_v2/lane_qwen_expansion_v1/split_manifest.json",
    "supplement19": PROJECT_ROOT / "outputs/project_v2/lane_qwen_expansion_v1/prospective_supplement_v2/split_manifest.json",
    "reserved30": PROJECT_ROOT / "dataset/splits/historical/reserved_test_scenes_v2.json",
}
PUBLIC_ARCHIVES = (1, 6, 2, 3, 4)
MINI = PROJECT_ROOT / "dataset/raw/nuscenes_mini"
MINI_META = MINI / "v1.0-mini"
source = runtime.source


def scope():
    selections = {}
    for name, path in SELECTIONS.items():
        raw = frozen.read_json(path)
        selections[name] = sorted(raw["scene_to_split"] if "scene_to_split" in raw else {r["scene"] for r in raw["scenes"]})
    selected = set().union(*selections.values())
    if [len(items) for items in selections.values()] != [50, 19, 30] or len(selected) != 99:
        raise ValueError("Historical selection changed")
    metadata = frozen.read_json(frozen.FROZEN / "manifest.json")
    known = frozen.read_json(frozen.FROZEN / "scene_role_access_overlay_v2.json")["scenes"]
    scenes = [item for item in frozen.scene_manifest() if item["scene"] in selected]
    history = {item["scene"] for item in metadata["scenes"]
               if known.get(item["scene"], item["role"])["access_role"] != "fixed_method_new_scene"}
    if selected != history or sum(s["frames"] for s in scenes) != 3943:
        raise ValueError("Selected scenes differ from the historical 99-scene cross-check")
    for scene in scenes:
        frozen.verify_hash(Path(scene["request"]), scene["request_sha256"])
    plan = {number: {name: row for name, row in rows.items() if row["scene"] in selected}
            for number, rows in frozen.member_plan().items()}
    plan = {number: rows for number, rows in plan.items() if rows}
    if len({row["scene"] for rows in plan.values() for row in rows.values()}) != 99:
        raise ValueError("Source bindings have incomplete selected coverage")
    return selections, scenes, plan


def prepare():
    if frozen.read_json(runtime.HOLD)["formal_experiment"]["authorized_scope_scenes"] != 99:
        raise PermissionError("The selected 99-scene run requires its project authorization")
    selections, scenes, plan = scope()
    original = frozen.read_json(frozen.FROZEN / "source_certification.json")
    frozen.verify_hash(frozen.FROZEN / "manifest.json", original["source_manifest_sha256"])
    frozen.verify_hash(frozen.FROZEN / "member_binding.jsonl.gz", original["member_binding_sha256"])
    manifest = dict(
        historical_selection={name: dict(file=str(SELECTIONS[name]), sha256=source.sha(SELECTIONS[name]), scenes=items)
                              for name, items in selections.items()},
        expected_scenes=99, expected_frames=3943, expected_camera_views=3943*6,
        source_manifest_sha256=original["source_manifest_sha256"],
        member_binding_sha256=original["member_binding_sha256"],
        source_roles_sha256=source.sha(frozen.FROZEN / "scene_role_access_overlay_v2.json"),
        scenes=scenes, archives={str(n): dict(members=len(rows),
            scenes=len({row["scene"] for row in rows.values()}), bytes=sum(row["bytes"] for row in rows.values()))
            for n, rows in plan.items()},
        seed=17, selected_again=False,
    )
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    path = DATA / "manifest.json"
    if path.is_file():
        if frozen.read_json(path) != manifest:
            raise ValueError("Selected scope manifest changed")
    else:
        source.dump(path, manifest)
    return manifest, plan


def mini_stage(plan):
    numbers = plan.keys() - set(PUBLIC_ARCHIVES)
    if not numbers:
        return
    frozen_roles = frozen.read_json(DATA / "manifest.json")["scenes"]
    scenes = {scene["scene"]: scene["scene_token"] for scene in frozen_roles}
    metadata = {name: frozen.read_json(MINI_META / name) for name in ("scene.json", "sample_data.json")}
    mini_scenes = {row["name"]: row["token"] for row in metadata["scene.json"]}
    mini_members = {row["token"]: row for row in metadata["sample_data.json"]}
    fingerprints = {str(MINI_META / name): source.sha(MINI_META / name) for name in metadata}
    for number in sorted(numbers):
        key = f"archive{number:02d}"
        root = RAW / key
        if (root / "complete.json").is_file():
            continue
        pending = RAW / f".{key}.mini_staging"
        pending.mkdir(exist_ok=True)
        ledger = pending / "members.jsonl.gz"
        compared = 0
        prior_ledgers = frozen.RAW / f".{key}.members/transport_progress.jsonl"
        prior = {}
        if prior_ledgers.is_file():
            with prior_ledgers.open() as stream:
                prior = {row["name"]: row["sha256"] for row in map(json.loads, stream)}
        with gzip.open(ledger, "wt", compresslevel=4) as stream:
            for name, row in plan[number].items():
                record = mini_members[row["token"]]
                path = MINI / name
                if (mini_scenes[row["scene"]] != scenes[row["scene"]] or record["filename"] != name
                        or path.stat().st_size != row["bytes"]):
                    raise ValueError(f"Official mini source differs from the frozen identity or size: {name}")
                digest = source.sha(path)
                if name in prior:
                    if prior[name] != digest:
                        raise ValueError(f"Mini sensor differs byte-for-byte from SSH evidence: {name}")
                    compared += 1
                target = pending / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(path.resolve(), target)
                else:
                    frozen.verify_hash(target, digest)
                stream.write(json.dumps(dict(row, sha256=digest), separators=(",", ":")) + "\n")
        result = dict(archive=number, members=len(plan[number]), source="local official v1.0-mini sensor files",
                      archive_sha256=None, full_trainval_archive_hash_verified=False,
                      frozen_archive_sha256=frozen.archive_certificate(number)["archive_sha256"],
                      mini_metadata_sha256=fingerprints, source_bytes_manifest_sha256=source.sha(DATA / "manifest.json"),
                      member_ledger_sha256=source.sha(ledger), matching_original_ssh_member_hashes=compared,
                      scene_tokens_and_sample_data_tokens_match=True)
        source.dump(pending / "complete.json", result, False)
        pending.rename(root)
        print(json.dumps(result, ensure_ascii=False), flush=True)


def stage_public(number, wanted):
    target = RAW / f"archive{number:02d}"
    if (target / "complete.json").is_file():
        return
    filename = Path(frozen.archive_certificate(number)["archive"]).name
    try:
        work, downloaded = public.fetch(filename, 12)
        receipt = public.extract(number, work, downloaded, wanted, target_root=RAW, selected_scope=True)
    except Exception as exc:
        print(f"Selected archive {number:02d} failed source verification: {exc}", flush=True)
        raise
    print(json.dumps(receipt), flush=True)


def stage():
    _, plan = prepare()
    mini_stage(plan)
    if shutil.disk_usage(RAW).free < 125 * 2**30:
        raise OSError("Free space is too small for three official spools and the 20 GiB reserve")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for worker in [pool.submit(stage_public, num, plan[num]) for num in PUBLIC_ARCHIVES]:
            worker.result()
    missing = [n for n in plan if not (RAW / f"archive{n:02d}/complete.json").is_file()]
    if missing:
        raise RuntimeError(f"Selected scene staging did not finish: {missing}")
    source.dump(REPORT / "source_complete.json", dict(complete=True, selected_scenes=99, selected_frames=3943,
                archive_receipts={str(n): source.sha(RAW / f"archive{n:02d}/complete.json") for n in plan}), False)


class SelectedSensors(runtime.LocalSensors):
    def __init__(self, plan):
        self.by_scene = {scene: [] for scene in {row["scene"] for rows in plan.values() for row in rows.values()}}
        for entries in plan.values():
            for row in entries.values():
                self.by_scene[row["scene"]].append(row)
        self.ledgers = {}
        self.transport = {}

    def ready(self, name):
        numbers = {row["archive"] for row in self.by_scene[name]}
        return all((RAW / f"archive{number:02d}/complete.json").is_file() for number in numbers)

    def member(self, row, mini=False):
        if mini:
            raise ValueError("Selected experiment always reads from its staged sensor ledger")
        number = row["archive"]
        root = RAW / f"archive{number:02d}"
        if number not in self.ledgers:
            receipt = frozen.read_json(root / "complete.json")
            original = frozen.archive_certificate(number)
            if receipt["frozen_archive_sha256"] != original["archive_sha256"]:
                raise ValueError(f"Incorrect historical source binding: {root}")
            if number in PUBLIC_ARCHIVES:
                checks = (receipt["scope"] == "selected_scene_members", receipt["gzip_crc_checked"],
                          receipt["exact_frozen_member_offsets_and_sizes"],
                          receipt["official_public_transport"]["multipart_etag_checked"],
                          receipt["frozen_index_sha256"] == original["seek_index_sha256"])
            else:
                checks = (receipt["scene_tokens_and_sample_data_tokens_match"],
                          receipt["source_bytes_manifest_sha256"] == source.sha(DATA / "manifest.json"))
            if not all(checks):
                raise ValueError(f"Selected input was not certified: {root}")
            ledger = root / "members.jsonl.gz"
            frozen.verify_hash(ledger, receipt["member_ledger_sha256"])
            self.ledgers[number] = {item["filename"]: item for item in source.rows(ledger)}
            self.transport[number] = receipt["archive_sha256"]
        evidence = self.ledgers[number][row["filename"]]
        if any(evidence[key] != value for key, value in row.items()):
            raise ValueError(f"Selected member binding changed: {row['filename']}")
        return root / row["filename"], evidence["sha256"]


def freeze_runtime():
    parent = frozen.read_json(frozen.DATA / "method_manifest.json")
    for name, paths in (("weights_sha256", parent["weights_sha256"]),
                        ("method_dependencies", {p: v["local_sha256"] for p, v in parent["method_dependencies"].items()})):
        for path, digest in paths.items():
            frozen.verify_hash(path, digest)
    configs, _, _ = runtime.base.configs()
    if configs != parent["configs"] or parent["relation_provider_sha256"] != runtime.PROVIDER_SHA:
        raise ValueError("Frozen comparison configuration changed")
    paths = set(parent["runtime_sha256"]) | {__file__, controller.__file__}
    protocol = dict(parent, scope=dict(scenes=99, frames=3943, historical_selection_only=True),
                    selected_manifest_sha256=source.sha(DATA / "manifest.json"),
                    parent_method_manifest_sha256=source.sha(frozen.DATA / "method_manifest.json"),
                    runtime_sha256={path: source.sha(path) for path in sorted(paths)})
    for filename, record in (
        ("method_manifest.json", protocol),
        ("scene_role_access_overlay_v2.json", frozen.read_json(frozen.FROZEN / "scene_role_access_overlay_v2.json")),
        ("phaseB_source_preseal_v1.json", frozen.read_json(frozen.FROZEN / "phaseB_source_preseal_v1.json")),
    ):
        path = DATA / filename
        if path.is_file():
            if frozen.read_json(path) != record:
                raise ValueError(f"Selected method freeze differs: {path}")
        else:
            source.dump(path, record)
    return protocol


def run():
    manifest, plan = prepare()
    method = freeze_runtime()
    runtime.DATA, runtime.TMP, runtime.RUN = DATA, DATA / "work", RUN
    controller.DATA, controller.NAVIGATION_PREFIX = DATA, "nu_task_selected99_20261126_"
    runtime.check_budget = controller.budget
    controller.configure_auxiliary()
    RUN.mkdir(exist_ok=True)
    scenes = manifest["scenes"]
    sensors = SelectedSensors(plan)
    pilot_names = {scene["scene"] for scene in frozen.read_json(runtime.PILOT_DATA / "manifest.json")["scenes"]}
    while True:
        controller.budget(method, RUN, controller.gpu_seconds())
        pending = [scene for scene in scenes if not (RUN / scene["scene"] / "complete.json").is_file()]
        ready = [scene for scene in pending if sensors.ready(scene["scene"])]
        source.dump(REPORT / "progress.json", dict(
            utc=source.now(), expected_scenes=99, expected_frames=3943, sealed_scenes=99-len(pending),
            source_ready_scenes=sum(sensors.ready(scene["scene"]) for scene in scenes),
        ), False)
        if not pending:
            break
        batch = []
        for scene in ready[:12]:
            name = scene["scene"]
            if name in pilot_names:
                controller.promote_pilot(scene, sensors, runtime.PILOT_RUN / name, required=True)
            elif not ((runtime.PILOT / name / "complete.json").is_file() and
                      controller.promote_pilot(scene, sensors, runtime.PILOT / name, required=False)):
                batch.append(scene)
        if batch:
            controller.write_status(started=True, state="local_selected99_inference_running")
            runtime.run_batch(RUN, batch, sensors=sensors)
        elif not ready:
            unit = ["systemctl", "--user", "is-active", "--quiet", "lzc-nu-selected99-source"]
            if subprocess.run(unit, check=False).returncode:
                raise RuntimeError("Selected data staging stopped with required scene inputs pending")
            time.sleep(20)
    counts = Counter()
    for scene in scenes:
        root = RUN / scene["scene"]
        record = frozen.read_json(root / "complete.json")
        runtime.verify_frames(scene, root, record)
        counts.update(record["counts"])
    if (counts["frames"], counts["actual_GPU_image_calls"]) != (3943, 3943*6):
        raise ValueError(f"Selected inference denominator changed: {counts}")
    signal = RUN / "inference_complete.json"
    if not signal.is_file():
        source.dump(signal, dict(complete=True, scenes=99, counts=counts, selected_manifest_sha256=source.sha(DATA / "manifest.json")))
    for score in controller.SCORER_STAGES:
        controller.checked_score(score, method, data=DATA, run=RUN)
    if not (RUN / "navigation_summary.json").is_file():
        controller.navigation(method)
    receipts = ("inference_complete.json", "evaluation/summary.json", "sharedscan_evaluation/summary.json",
                "statistics/summary.json", "navigation_summary.json")
    source.dump(RUN / "comparison_complete.json", dict(complete=True, scenes=99, frames=3943,
                scopes=["six mapping conditions", "sharedscan control", "navigation tasks"],
                receipts={name: source.sha(RUN / name) for name in receipts}), False)
    controller.write_status(state="local_selected99_registered_comparison_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "stage", "run"))
    command = parser.parse_args().command
    if command == "stage":
        stage()
    elif command == "run":
        run()
    else:
        manifest, plan = prepare()
        print(json.dumps(dict(scenes=manifest["expected_scenes"], frames=manifest["expected_frames"],
                              members=sum(map(len, plan.values())), manifest_sha256=source.sha(DATA / "manifest.json"))))


if __name__ == "__main__":
    main()

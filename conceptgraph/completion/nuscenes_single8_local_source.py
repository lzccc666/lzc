"""Local materialization of the frozen nuScenes sensor inputs."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from conceptgraph.completion import nuscenes_full_20261125 as original
from conceptgraph.project_paths import PROJECT_ROOT

FROZEN = original.DATA
RAW = PROJECT_ROOT / "dataset/raw/nuscenes_full_20261125_single8_local_v1"
DATA = PROJECT_ROOT / "dataset/processed/nuscenes_full_20261125_single8_local_v1"
OLD_ROOTS = (
    Path("/root/autodl-tmp/lizichong"),
    Path("/root/.codex/worktrees/lzc-integration-20261125/lizichong"),
)


def local_path(value):
    path = Path(value)
    for prefix in OLD_ROOTS:
        if path.is_relative_to(prefix):
            return PROJECT_ROOT / path.relative_to(prefix)
    return path


def read_json(path):
    return json.loads(path.read_text())


def verify_hash(path, expected):
    if original.sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def archive_certificate(number):
    return read_json(FROZEN / f"archives/archive{number:02d}_complete.json")


def scene_manifest():
    manifest = read_json(FROZEN / "manifest.json")
    return [
        dict(scene, request=str(local_path(scene["request"])))
        for scene in manifest["scenes"]
    ]


def member_plan():
    plan = defaultdict(dict)
    for row in original.rows(FROZEN / "member_binding.jsonl.gz"):
        entries = plan[row["archive"]]
        name = row["filename"]
        if name in entries or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"Duplicate or invalid certified filename: {name}")
        entries[name] = row
    return plan


def audit_inputs(archive_root):
    cert = read_json(FROZEN / "source_certification.json")
    if not cert["complete"] or cert["fully_member_available_scenes"] != 850:
        raise ValueError("Incomplete frozen source certification")
    verify_hash(FROZEN / "manifest.json", cert["source_manifest_sha256"])
    verify_hash(FROZEN / "member_binding.jsonl.gz", cert["member_binding_sha256"])
    plan = member_plan()
    archive_rows = []
    all_bindings = defaultdict(dict)
    for number in range(1, 11):
        frozen = archive_certificate(number)
        archive = archive_root / Path(frozen["archive"]).name
        stat = archive.stat()
        if stat.st_size != frozen["archive_bytes"] or (
            stat.st_mtime_ns // 10**9 != frozen["archive_mtime_ns"] // 10**9
        ):
            raise ValueError(f"Mounted source metadata differs: {archive}")
        members = local_path(frozen["members"])
        verify_hash(members, frozen["members_sha256"])
        verify_hash(local_path(frozen["seek_index"]), frozen["seek_index_sha256"])
        offsets = {name: (offset, size) for name, offset, size in original.rows(members)}
        for name, row in plan[number].items():
            if offsets.get(name) != (row["offset"], row["bytes"]):
                raise ValueError(f"Incorrect member binding: {name}")
            all_bindings[row["scene"]][row["token"]] = name
        archive_rows.append(dict(
            archive=number, mounted_path=str(archive), source_bytes=stat.st_size,
            source_mtime_ns=stat.st_mtime_ns, certified_mtime_ns=frozen["archive_mtime_ns"],
            members=len(plan[number]), required_bytes=sum(row["bytes"] for row in plan[number].values()),
        ))
    scenes = scene_manifest()
    for scene in scenes:
        request_path = Path(scene["request"])
        verify_hash(request_path, scene["request_sha256"])
        request = next(original.rows(request_path))
        sensors = {token: row["filename"] for token, row in request["sensors"].items()}
        if sensors != all_bindings[scene["scene"]] or len(request["groups"]) != scene["frames"]:
            raise ValueError(f"Incorrect scene membership: {scene['scene']}")
    manifest = read_json(FROZEN / "manifest.json")
    for path, digest in manifest["metadata_sha256"].items():
        verify_hash(local_path(path), digest)
    result = dict(
        audited_utc=original.now(), scenes=len(scenes), frames=sum(s["frames"] for s in scenes),
        logs=len({s["log_token"] for s in scenes}), archives=archive_rows,
        source_manifest_sha256=cert["source_manifest_sha256"],
        member_binding_sha256=cert["member_binding_sha256"],
        archive_content_verification="SHA-256 and decompressed member proof at local extraction",
    )
    DATA.mkdir(parents=True, exist_ok=True)
    original.dump(DATA / "source_audit.json", result, False)
    return result


def extract_archive(number, archive):
    frozen = archive_certificate(number)
    wanted = member_plan()[number]
    name = f"archive{number:02d}"
    root = RAW / name
    pending = RAW / f".{name}.extracting"
    if root.exists():
        return read_json(root / "complete.json")
    if archive.stat().st_size != frozen["archive_bytes"]:
        raise ValueError(f"Archive has unexpected size: {archive}")
    verify_hash(archive, frozen["archive_sha256"])
    needed = sum(row["bytes"] for row in wanted.values())
    if shutil.disk_usage(RAW).free < needed + original.MIN_FREE:
        raise OSError("Free disk below the extraction budget plus the 20 GiB reserve")
    pending.mkdir(exist_ok=True)
    ledger = pending / "members.jsonl.gz"
    found = set()
    counts = Counter()
    with gzip.open(archive, "rb") as decompressed, tarfile.open(fileobj=decompressed, mode="r|") as tar:
        with gzip.open(ledger, "wt", compresslevel=4) as out:
            for member in tar:
                path = member.name.removeprefix("./")
                if path in wanted:
                    row = wanted[path]
                    if path in found or not member.isfile() or (
                        member.offset_data, member.size
                    ) != (row["offset"], row["bytes"]):
                        raise ValueError(f"Actual tar member differs from certificate: {path}")
                    stream = tar.extractfile(member)
                    with stream:
                        data = stream.read()
                    if len(data) != row["bytes"]:
                        raise IOError(f"Truncated tar member: {path}")
                    dest = pending / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    digest = hashlib.sha256(data).hexdigest()
                    out.write(json.dumps(dict(row, sha256=digest), separators=(",", ":")) + "\n")
                    found.add(path)
                    counts[path.split("/")[1]] += 1
                tar.members.clear()
        # Reaching gzip EOF also validates the CRC independently of the imported index.
        while decompressed.read(2**20):
            pass
    if found != wanted.keys():
        raise ValueError(f"Missing certified members: {len(wanted.keys() - found)}")
    result = dict(
        completed_utc=original.now(), archive=number, archive_sha256=frozen["archive_sha256"],
        frozen_certificate_sha256=original.sha(FROZEN / f"archives/{name}_complete.json"),
        members=len(found), member_counts=dict(counts), bytes=needed,
        member_ledger_sha256=original.sha(ledger), gzip_crc_checked=True,
    )
    original.dump(pending / "complete.json", result, exclusive=False)
    pending.rename(root)
    return result

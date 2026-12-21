"""Resume Motional's public archives and prove their frozen sensor bindings."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import tarfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conceptgraph.completion.nuscenes_full_20261125 import dump, now, sha
from conceptgraph.completion.nuscenes_single8_local_source import (
    FROZEN, RAW, archive_certificate, local_path, member_plan, read_json, verify_hash,
)

CDN = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/"
S3 = "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/"
SPOOL = RAW / ".public_download"
GUARD_BYTES = 20 * 2**30
PART_SIZE = 8 * 2**20
BLOCK_SIZE = 2 * PART_SIZE
WINDOW = 32 * 2**10
MAX_TAR_PADDING = 128 * 2**10
ORDER = (6, 1, 3, 2, 4, 5, 7, 8, 9, 10)


def download_block(filename, fd, number, length, etag):
    start = number * BLOCK_SIZE
    end = min(start + BLOCK_SIZE, length) - 1
    expected = f"bytes {start}-{end}/{length}"
    headers = {"Range": f"bytes={start}-{end}", "If-Match": etag}
    for retry in range(6):
        try:
            url = (CDN if retry % 2 == 0 else S3) + filename
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as stream:
                if (stream.status, stream.headers["Content-Range"], stream.headers["ETag"]) != (206, expected, etag):
                    raise IOError(f"Unbound byte range: {expected}")
                offset = start
                while block := stream.read(2**20):
                    if offset + len(block) > end + 1 or os.pwrite(fd, block, offset) != len(block):
                        raise IOError(f"Invalid length for byte range: {expected}")
                    offset += len(block)
                if offset != end + 1:
                    raise IOError(f"Incomplete byte range: {expected}")
            return number
        except OSError as exc:
            if retry == 5:
                raise
            print(f"{filename} byte range {number} retry {retry+1}: {exc}", flush=True)
            time.sleep(2 ** retry)


def fetch(filename, workers):
    url = CDN + filename
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=25) as head:
        length = int(head.headers["Content-Length"])
        etag = head.headers["ETag"]
    part_count = (length + PART_SIZE - 1) // PART_SIZE
    if not etag.endswith(f'-{part_count}"'):
        raise ValueError(f"Unexpected Motional object ETag: {etag}")
    path = SPOOL / filename
    directory = SPOOL / f"{filename}.ranges"
    directory.mkdir(exist_ok=True)
    binding = dict(url=url, length=length, etag=etag, block_bytes=BLOCK_SIZE)
    receipt = directory / "object.json"
    if receipt.is_file():
        if read_json(receipt) != binding or not path.is_file():
            raise ValueError(f"Official download binding changed: {path}")
    else:
        with path.open("xb") as out:
            out.truncate(length)
        dump(receipt, binding)
    missing = [n for n in range((length + BLOCK_SIZE - 1) // BLOCK_SIZE)
               if not (directory / str(n)).exists()]
    fd = os.open(path, os.O_RDWR)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, number in enumerate(pool.map(lambda n: download_block(filename, fd, n, length, etag), missing), 1):
                (directory / str(number)).touch()
                if index % 40 == 0 or index == len(missing):
                    print(f"{filename} {index}/{len(missing)} missing ranges downloaded", flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    multipart = hashlib.md5(usedforsecurity=False)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(PART_SIZE):
            multipart.update(hashlib.md5(data, usedforsecurity=False).digest())
            digest.update(data)
    if f'"{multipart.hexdigest()}-{part_count}"' != etag:
        raise ValueError(f"Downloaded contents failed Motional multipart ETag validation: {path}")
    return path, dict(binding, compressed_sha256=digest.hexdigest(), multipart_etag_checked=True)


def index_inputs(original):
    path = local_path(original["seek_index"])
    verify_hash(path, original["seek_index_sha256"])
    header_size = struct.calcsize("<7sQQIII")
    with path.open("rb") as stream:
        magic, compressed, inflated, spacing, window, count = struct.unpack("<7sQQIII", stream.read(header_size))
        if (magic, compressed, spacing, window) != (b"GZIDX\x01\x00", original["archive_bytes"], 16 * 2**20, WINDOW):
            raise ValueError(f"Unsupported frozen seek index: {path}")
        record_size = struct.calcsize("<QQBB")
        points = [offset for _, offset, _, has_data in struct.iter_unpack("<QQBB", stream.read(record_size * count))
                  if has_data == 1]
        data_start = stream.tell()
        if not points or path.stat().st_size != data_start + window * len(points):
            raise ValueError(f"Invalid frozen checkpoint table: {path}")
    if any(b - a < WINDOW for a, b in zip(points, points[1:])) or points[0] < WINDOW or points[-1] > inflated:
        raise ValueError(f"Overlapping or out-of-range frozen checkpoints: {path}")
    return path, data_start, points, inflated


class CheckpointReader:
    def __init__(self, gzip_stream, stored_windows, points, historical_size=None):
        self.stream = gzip_stream
        self.windows = stored_windows
        self.points = iter(points)
        self.end = next(self.points, None)
        self.expected = self.windows.read(WINDOW)
        self.position = self.checked = 0
        self.historical_size = historical_size
        self.digest = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        stop = self.position + len(block)
        if self.historical_size is not None and stop > self.historical_size:
            extra = block[max(0, self.historical_size - self.position):]
            if stop - self.historical_size > MAX_TAR_PADDING or any(extra):
                raise ValueError("Official archive has unexpected data beyond the frozen tar length")
        while self.end is not None and self.end - WINDOW < stop:
            start = max(self.end - WINDOW, self.position)
            end = min(self.end, stop)
            relative = self.end - WINDOW
            if block[start - self.position:end - self.position] != self.expected[start - relative:end - relative]:
                raise ValueError(f"Official tar differs at frozen checkpoint near offset {self.end}")
            if stop < self.end:
                break
            self.checked += 1
            self.end = next(self.points, None)
            self.expected = self.windows.read(WINDOW)
        self.position = stop
        return block


def extract(number, archive, download, wanted, *, target_root=RAW, selected_scope=False):
    original = archive_certificate(number)
    key = f"archive{number:02d}"
    root = target_root / key
    pending = target_root / f".{key}.public_extracting"
    pending.mkdir(exist_ok=True)
    saved_path = RAW / f".{key}.members/transport_progress.jsonl"
    prior = {}
    if saved_path.exists():
        with saved_path.open() as stream:
            prior = {item["name"]: item["sha256"] for item in map(json.loads, stream)
                     if not selected_scope or item["name"] in wanted}
    if prior.keys() - wanted.keys():
        raise ValueError(f"Unexpected partial source receipt: {saved_path}")
    ledger = pending / "members.jsonl.gz"
    found = set()
    counts = Counter()
    checkpoints, data_start, points, inflated_size = index_inputs(original)
    selected_end = max(item["offset"] + item["bytes"] for item in wanted.values())
    unchecked_terminal = None
    if selected_scope and points[-1] == inflated_size and points[-1] - WINDOW > selected_end:
        # The repacked archive can differ in the tar end region after every selected sensor.
        unchecked_terminal = points.pop()
    with gzip.open(archive, "rb") as gz, checkpoints.open("rb") as windows, gzip.open(ledger, "wt", compresslevel=4) as out:
        windows.seek(data_start)
        audited = CheckpointReader(gz, windows, points, historical_size=None if selected_scope else inflated_size)
        with tarfile.open(fileobj=audited, mode="r|") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if name in wanted:
                    row = wanted[name]
                    if name in found or not member.isfile() or (member.offset_data, member.size) != (row["offset"], row["bytes"]):
                        raise ValueError(f"Incorrect frozen member position or size: {name}")
                    with tar.extractfile(member) as src:
                        data = src.read()
                    if len(data) != row["bytes"]:
                        raise ValueError(f"Truncated member: {name}")
                    digest = hashlib.sha256(data).hexdigest()
                    if name in prior and prior[name] != digest:
                        raise ValueError(f"Bytes differ from the original SSH copy: {name}")
                    path = pending / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    saved_copy = RAW / f".{key}.public_extracting" / name
                    if selected_scope and saved_copy.is_file() and sha(saved_copy) == digest and not path.exists():
                        os.link(saved_copy, path)
                    else:
                        temporary = path.with_name(path.name + ".partial")
                        temporary.write_bytes(data)
                        temporary.replace(path)
                    out.write(json.dumps(dict(row, sha256=digest), separators=(",", ":")) + "\n")
                    found.add(name)
                    counts[name.split("/")[1]] += 1
                tar.members.clear()
        while audited.read(2**20):
            pass
    if found != wanted.keys() or audited.position < inflated_size or audited.checked != len(points):
        raise ValueError(f"Incomplete frozen member or decompressed-stream audit: {key}")
    result = dict(completed_utc=now(), archive=number, archive_sha256=download["compressed_sha256"],
                  frozen_archive_sha256=original["archive_sha256"],
                  frozen_certificate_sha256=sha(FROZEN / f"archives/{key}_complete.json"),
                  members=len(found), member_counts=dict(counts), bytes=sum(r["bytes"] for r in wanted.values()),
                  member_ledger_sha256=sha(ledger), gzip_crc_checked=True, official_public_transport=download,
                  frozen_checkpoint_count=audited.checked, frozen_checkpoint_window_bytes=WINDOW,
                  frozen_index_sha256=original["seek_index_sha256"], matched_SSH_member_hashes=len(prior),
                  uncompressed_archive_bytes=audited.position, uncompressed_archive_sha256=audited.digest.hexdigest(),
                  frozen_uncompressed_bytes=inflated_size,
                  last_selected_sensor_end=selected_end, unchecked_terminal_checkpoint=unchecked_terminal,
                  scope="selected_scene_members" if selected_scope else "all_original_members",
                  exact_frozen_member_offsets_and_sizes=True)
    if selected_scope:
        result["decompressed_tar_length_delta_bytes"] = audited.position - inflated_size
    else:
        result["trailing_zero_padding_bytes"] = audited.position - inflated_size
    dump(pending / "complete.json", result, False)
    pending.rename(root)
    return result


def stage(number, wanted, workers):
    root = RAW / f"archive{number:02d}"
    if (root / "complete.json").is_file():
        return
    filename = Path(archive_certificate(number)["archive"]).name
    archive, download = fetch(filename, workers)
    print(json.dumps(extract(number, archive, download, wanted)), flush=True)
    archive.unlink()
    shutil.rmtree(SPOOL / f"{filename}.ranges")


def main():
    status = read_json(FROZEN.parents[2] / "doc/交接/20261125/执行状态.json")
    if status["formal_experiment"].get("authorized_scope_scenes") != 850:
        raise PermissionError("The archived full-dataset transfer is outside the current experiment scope")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--archives", type=int, nargs="*", default=ORDER, choices=range(1, 11))
    args = parser.parse_args()
    clock = read_json(FROZEN / "overall_execution_clock_v2.json")
    plan = member_plan()
    SPOOL.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(args.archives), 2):
        if time.time() >= clock["absolute_deadline_unix"]:
            raise TimeoutError("Original wall-clock cutoff reached")
        if shutil.disk_usage(RAW).free < GUARD_BYTES + 105 * 2**30:
            raise OSError("Insufficient disk for two sparse downloads, selected members and reserve")
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(stage, num, plan[num], args.workers) for num in args.archives[start:start+2]]:
                future.result()


if __name__ == "__main__":
    main()

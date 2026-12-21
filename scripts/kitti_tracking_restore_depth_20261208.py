"""Restore the frozen KITTI Tracking depth images using official ZIP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import shutil
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image

from conceptgraph.completion.kitti_local_all_20261125 import DATA, rows
from conceptgraph.completion.kitti_tracking_geometry import calibration, project_lidar
from conceptgraph.project_paths import PROJECT_ROOT, resolve_project_path

ROOT = PROJECT_ROOT / 'dataset/processed/kitti_tracking_depth_restored_20261208'
CALIBRATION = (PROJECT_ROOT / 'dataset/processed/preparation_history/kitti_tracking_center90_002'
               / 'official_small_archives/data_tracking_calib.zip')
URL = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_velodyne.zip'
ETAG = '"0d9c3cd5f4e87178e7cf7501dbc8ddee-4391"'
SIZE = 36829852418


def get_range(start, stop):
    expected = f'bytes {start}-{stop-1}/{SIZE}'
    headers = {'Range': f'bytes={start}-{stop-1}', 'If-Match': ETAG}
    for attempt in range(5):
        try:
            with urlopen(Request(URL, headers=headers), timeout=20) as reply:
                if reply.status != 206 or reply.headers['Content-Range'] != expected or reply.headers['ETag'] != ETAG:
                    raise ValueError(f'Unexpected response for {expected}')
                value = reply.read()
            if len(value) != stop-start:
                raise OSError(f'Incomplete response for {expected}')
            return value
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt+1))


class RangeIndex:
    def __init__(self):
        self.position = 0

    def seek(self, offset, whence=0):
        anchor = (0, self.position, SIZE)[whence]
        self.position = anchor + offset
        if self.position < 0:
            raise OSError('negative ZIP seek')
        return self.position

    def tell(self):
        return self.position

    def read(self, n=-1):
        stop = SIZE if n < 0 else min(SIZE, self.position+n)
        if stop <= self.position:
            return b''
        data = get_range(self.position, stop)
        self.position = stop
        return data


def lidar_bytes(entry):
    if entry.compress_type not in (0, 8):
        raise ValueError(f'Unsupported ZIP compression {entry.compress_type}')
    end = min(SIZE, entry.header_offset+30+len(entry.filename.encode())+1024+entry.compress_size)
    data = get_range(entry.header_offset, end)
    signature, *_, name_size, extra_size = struct.unpack_from('<4s5H3I2H', data)
    if signature != b'PK\x03\x04' or data[30:30+name_size].decode() != entry.filename:
        raise ValueError(f'Invalid ZIP member {entry.filename}')
    start = 30+name_size+extra_size
    compressed = data[start:start+entry.compress_size]
    raw = zlib.decompress(compressed, -15) if entry.compress_type == 8 else compressed
    if len(raw) != entry.file_size or zlib.crc32(raw) != entry.CRC:
        raise ValueError(f'ZIP CRC or size differs for {entry.filename}')
    return raw


def depth_path(row):
    original = resolve_project_path(row['depth'])
    return original if original.is_file() else ROOT / row['sequence'] / f"{row['original_frame_id']:06d}.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 20 * 2**30:
        raise OSError('Available disk below 20 GiB')
    rows_all = list(rows(DATA/'method_frames.jsonl'))
    pending = [row for row in rows_all if not depth_path(row).is_file()][:args.limit]
    with ZipFile(CALIBRATION) as calib_zip:
        calibration_files = {row['sequence']: calib_zip.read(f"training/calib/{row['sequence']}.txt") for row in rows_all}
    parsed = {seq: calibration(raw.decode()) for seq, raw in calibration_files.items()}
    with ZipFile(RangeIndex()) as lidar_zip:
        entries = {row['lidar']: lidar_zip.getinfo(f"training/velodyne/{row['sequence']}/{row['original_frame_id']:06d}.bin")
                   for row in pending}
    print(f'{len(pending)} depth frames, {sum(i.compress_size for i in entries.values()) / 2**30:.2f} GiB compressed requests', flush=True)

    def restore(row):
        raw = lidar_bytes(entries[row['lidar']])
        assert sha256(raw).hexdigest() == row['input_sha256'][row['lidar']], row['lidar']
        assert sha256(calibration_files[row['sequence']]).hexdigest() == row['input_sha256'][row['calib']], row['calib']
        depth, geometry = project_lidar(np.frombuffer(raw, dtype='<f4').reshape(-1, 4), parsed[row['sequence']], row['image_wh'])
        assert geometry == row['projection'], row['lidar']
        target = depth_path(row)
        target.parent.mkdir(parents=True, exist_ok=True)
        for optimize in (False, True):
            output = BytesIO()
            Image.fromarray(depth).save(output, format='PNG', optimize=optimize)
            data = output.getvalue()
            if sha256(data).hexdigest() == row['input_sha256'][row['depth']]:
                break
        else:
            raise ValueError(f'Frozen depth PNG hash not reproduced for {target}')
        temporary = target.with_suffix('.pending')
        temporary.write_bytes(data)
        os.replace(temporary, target)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(restore, pending), 1):
            if i == 1 or i % 25 == 0 or i == len(pending):
                print(f'{i}/{len(pending)} restored with matching hashes', flush=True)


if __name__ == '__main__':
    main()

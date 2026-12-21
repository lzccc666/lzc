"""Rebuild one frozen historical CPU baseline with local path translation."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
from omegaconf import OmegaConf
from conceptgraph.completion.fault_robustness import run_case
from conceptgraph.completion.stage9 import PROJECT, OUTPUT, digest, dump
from conceptgraph.project_paths import experiment_directory

p = argparse.ArgumentParser()
p.add_argument('--run-id', required=True)
a = p.parse_args()
run = experiment_directory('nuscenes', 'validation', a.run_id, create=True)
started = time.monotonic()
source = OUTPUT/'mapping_evaluation/causal_mapping_full_001/scene-0012/frames.jsonl'
history = OUTPUT/'faults/causal_fault_full_001/scene-0012/seed17/unperturbed'
release = json.loads((OUTPUT/'ablations/causal_modules_full_001/release.json').read_text())
frames = [json.loads(line) for line in source.read_text().splitlines()]
inputs = {}
for frame in frames:
    for key in ('rgb', 'depth', 'detections'):
        original = frame[key]
        local = Path(original.replace('/root/autodl-tmp/lizichong', str(PROJECT)))
        inputs[original] = {'local': str(local), 'sha256': digest(local)}
        frame[key] = str(local)
classes_path = Path(frames[0]['detections']).parents[2]/'gsa_classes_streamlined_yolo.json'
classes = json.loads(classes_path.read_text())
assert digest(source) in release['source_frames_sha256'].values()
assert digest(history/'report.json') == release['baseline_reports']['scene-0012']
old = json.loads((history/'report.json').read_text())
assert digest(history/'frames.jsonl') == old['records_sha256']
dump(run/'release.json', dict(scene='scene-0012', seed=17, config=release['complete_config'],
    inputs=inputs, source_sha256=digest(source), classes_sha256=digest(classes_path),
    historical_release_sha256=digest(OUTPUT/'ablations/causal_modules_full_001/release.json'),
    adapter_sha256=digest(__file__), gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'], budget_s=300))
try:
    result = run_case(frames, 'unperturbed', 17, run, classes, started+300,
                      inference_config=OmegaConf.create(release['complete_config']))
    actual = [json.loads(x) for x in (run/'frames.jsonl').read_text().splitlines()]
    expected = [json.loads(x) for x in (history/'frames.jsonl').read_text().splitlines()]
    differences = []
    def compare(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x.keys() | y.keys():
                if k not in x or k not in y: differences.append(dict(path=path+'/'+k, actual=x.get(k), historical=y.get(k)))
                else: compare(x[k], y[k], path+'/'+k)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x)!=len(y): differences.append(dict(path=path, actual_length=len(x), historical_length=len(y)))
            for i,(v,w) in enumerate(zip(x,y)): compare(v,w,path+'/'+str(i))
        elif x != y: differences.append(dict(path=path, actual=x, historical=y))
    compare(actual, expected, 'frames')
    compare(result['metrics'], old['metrics'], 'metrics')
    dump(run/'comparison.json', dict(frames=len(actual), historical_frames=len(expected),
        exact_rows=sum(x==y for x,y in zip(actual,expected)), differences=differences,
        records_byte_identical=digest(run/'frames.jsonl')==old['records_sha256'],
        wall_s=time.monotonic()-started, gpu_calls=0, current_ablation_credit=False))
    print(run)
except Exception as exc:
    dump(run/'failure.json',dict(error=repr(exc),wall_s=time.monotonic()-started))
    raise

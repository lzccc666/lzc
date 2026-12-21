"""Run a frozen text-only Qwen3 follow-instruction regression on the local GPU."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import shutil
import time

from conceptgraph.navigation import follow_language_qwen3 as language
from conceptgraph.project_paths import PROJECT_ROOT, experiment_directory


DEFAULT_TASKS = PROJECT_ROOT / 'dataset/processed/follow_language_qwen3_20261211_v1/tasks.jsonl'
MAX_STORAGE_BYTES = 16 * 1024**2
DEFAULT_MAX_SECONDS = 600


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**22), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    import torch
    import transformers

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tasks', type=Path, default=DEFAULT_TASKS)
    cli.add_argument('--model-path', type=Path, default=language.MODEL_PATH)
    cli.add_argument('--run-id', required=True)
    cli.add_argument('--max-seconds', type=int, default=DEFAULT_MAX_SECONDS)
    cli.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = cli.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(12)
    if shutil.disk_usage(PROJECT_ROOT).free < 20 * 1024**3:
        raise OSError('项目磁盘剩余不足 20 GiB。')
    tasks = read_rows(args.tasks)
    assert len({r['task_id'] for r in tasks}) == len(tasks)
    source = (Path(__file__), Path(language.__file__), Path(language.language_intent_schema.__code__.co_filename))
    model_hashes = {file.name: digest(file) for file in sorted(args.model_path.iterdir()) if file.is_file()}
    out = experiment_directory('qwen', 'validation', args.run_id, create=True)
    snapshots = out / 'source_snapshot'
    snapshots.mkdir()
    for file in source:
        shutil.copy2(file, snapshots / file.name)
    write_json(out / 'protocol.json', dict(model=language.MODEL_ID, revision=language.MODEL_REVISION,
              path=str(args.model_path), model_files_sha256=model_hashes, no_finetuning=True,
              enable_thinking=False, do_sample=False, seed=17, batch_size=4, max_new_tokens=256,
              torch=torch.__version__, transformers=transformers.__version__, device=args.device,
              gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
              design='fixed follow request replay and manually authored language regression',
              expected='check status and every available annotated slot, count exact matches',
              max_seconds=args.max_seconds, max_storage_bytes=MAX_STORAGE_BYTES,
              distinct_instructions=len({r['instruction'] for r in tasks}), duplicate_templates='reuse raw model output',
              invalid_output_policy='one model rewrite using validation diagnostics; no slot filling',
              task_path=str(args.tasks), tasks_sha256=digest(args.tasks),
              source_sha256={str(s):digest(s) for s in source}))
    counts = defaultdict(Counter)
    started = time.monotonic()
    lease_file = PROJECT_ROOT/'outputs/reports/nuscenes_single8_local_v1/local_cuda.lock'
    with ExitStack() as stack:
        if args.device == 'cuda':
            lease = stack.enter_context(lease_file.open('a+'))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.manual_seed_all(17)
        stream = stack.enter_context((out/'by_task.jsonl').open('x', encoding='utf-8'))
        torch.manual_seed(17)
        model = language.FollowLanguageParser(args.model_path, device=args.device)
        model_load_s = time.monotonic() - started
        contexts = defaultdict(list)
        for task in tasks:
            contexts[task['instruction']].append(task)
        instructions = list(contexts)
        for offset in range(0, len(instructions), 4):
            if time.monotonic() - started > args.max_seconds or stream.tell() > MAX_STORAGE_BYTES:
                raise TimeoutError('达到本轮解析时间或存储预算，已保存完成任务。')
            batch = instructions[offset:offset + 4]
            begin = time.monotonic()
            parsed = model.parse(batch)
            batch_s = time.monotonic() - begin
            for task, result in ((task, parsed_result) for text, parsed_result in zip(batch, parsed, strict=True)
                                 for task in contexts[text]):
                mismatch = {k: {'expected': v, 'received': (result['intent'] or {}).get(k)}
                            for k,v in task['expected_slots'].items()
                            if result['intent'] is None or (result['intent'] or {}).get(k) != v}
                status_match = result['status'] == task['expected_status']
                exact = status_match and not mismatch
                for scope in ('all', task['cohort']):
                    counts[scope].update(tasks=1, exact=int(exact), status_correct=int(status_match),
                                         fields_correct=int(not mismatch))
                    counts[scope][result['status']] += 1
                print(json.dumps(task | result | dict(status_match=status_match, slot_mismatch=mismatch,
                                  exact=exact, batch_seconds=batch_s), ensure_ascii=False), file=stream, flush=True)
    write_json(out/'summary.json', dict(cohorts=counts, model_load_s=model_load_s,
                                       elapsed_s=time.monotonic()-started,
                                       gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else None))
    print(out, json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()

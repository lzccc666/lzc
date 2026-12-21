"""Parse Chinese car-following instructions with local Qwen3, without running navigation."""

import argparse
import json
from pathlib import Path

from conceptgraph.navigation.follow_language_qwen3 import FollowLanguageParser, MODEL_PATH


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument('--instruction', action='append', help='Instruction, repeatable')
    source.add_argument('--input', type=Path, help='JSONL containing instruction and optional task_id fields')
    cli.add_argument('--model-path', type=Path, default=MODEL_PATH)
    cli.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    cli.add_argument('--batch-size', type=int, default=4)
    opt = cli.parse_args()
    if opt.batch_size < 1:
        cli.error('--batch-size must be positive')
    if opt.input:
        with opt.input.open(encoding='utf-8') as stream:
            tasks = [json.loads(line) for line in stream if line.strip()]
    else:
        tasks = [dict(instruction=text) for text in opt.instruction]
    model = FollowLanguageParser(opt.model_path, opt.device)
    for idx in range(0, len(tasks), opt.batch_size):
        batch = tasks[idx:idx + opt.batch_size]
        if any(not item['instruction'].strip() for item in batch):
            cli.error('instruction cannot be empty')
        parsed = model.parse([item['instruction'] for item in batch])
        for item, entry in zip(batch, parsed, strict=True):
            if 'task_id' in item:
                entry['task_id'] = item['task_id']
            print(json.dumps(entry, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

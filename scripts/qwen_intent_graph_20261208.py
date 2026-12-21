"""Replay frozen Qwen validation with a text-only intent and original graph gates."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from time import monotonic

from conceptgraph.project_paths import experiment_directory
from conceptgraph.vlm import qnext_20261124 as previous
from conceptgraph.vlm import qwen_navigation_intent as intent
from conceptgraph.vlm.qnext_20261124_input_rule import parse_language, rank_payload


WALL_S = 600
STORAGE_BYTES = 16 * 2**20


def generate(model, tokenizer, prompts):
    import torch

    templated = [tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                               add_generation_prompt=True) for prompt in prompts]
    inputs = tokenizer(templated, padding=True, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=96, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, use_cache=True, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)


def main():
    import torch
    from transformers import AutoTokenizer

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--run-id', required=True)
    flags = args.parse_args()
    start = monotonic()
    previous.disk_guard()
    manifest_path = previous.DATA / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    previous_result = previous.EVAL
    out = experiment_directory('qwen', 'validation', flags.run_id, create=True)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    sources = (Path(__file__), Path(intent.__file__), Path(previous.__file__))
    for source in sources:
        shutil.copy2(source, snapshot / source.name)
    paths = [previous.DATA / name for name in ('validation_full.jsonl', 'language_seen_regression.jsonl')]
    for path in paths:
        assert previous.sha(path) == manifest['files_sha256'][path.name]
    records = [item for path in paths for item in previous.rows(path)]
    assert len(records) == len({item['sample_id'] for item in records}) == 187
    prompts = {}
    for row in records:
        function = intent.motion_prompt if row['task'] == 'language_parse' else intent.ranking_prompt
        key = row['task'], row['query_text']
        prompts[key] = function(row['query_text'])
    checkpoint_files = sorted(p for p in previous.MODEL.rglob('*') if p.is_file())
    historical_names = ('base', 'old_adapter', 'new_adapter', 'input_only_rule_v2')
    historical_paths = {name: previous_result / name / 'raw_records.jsonl' for name in historical_names}
    previous.dump(out / 'protocol.json', dict(seed=17, wall_budget_s=WALL_S, storage_budget_bytes=STORAGE_BYTES,
        development_ranking=171, seen_language_regression=16, inputs=dict(ranking_parser=['query_text'],
        geometric_selection=['model parsed intent', 'candidate_nodes', 'relation_metadata']),
        input_hashes={str(path): previous.sha(path) for path in [manifest_path, *paths, *historical_paths.values()]},
        sources={str(path): previous.sha(path) for path in sources},
        checkpoint={str(p.relative_to(previous.MODEL)): previous.sha(p) for p in checkpoint_files},
        batch_size=8, model_updates=False, invalid_intent_fails=True, candidate_ids_supplied_to_qwen=False,
        prompt_revision='v3 revised after v1/v2 on the same known development and regression sets',
        evidence_gate='Explicit authorization and reliability conditions checked again against graph observations'))
    lock = previous.ROOT / 'outputs/reports/nuscenes_single8_local_v1/local_cuda.lock'
    outputs = {}
    with lock.open('a+') as lease, (out / 'model_intents.jsonl').open('x') as raw_output:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        tokenizer = AutoTokenizer.from_pretrained(previous.MODEL, local_files_only=True, padding_side='left')
        model = previous.load_model()
        model.eval()
        for index in range(0, len(prompts), 8):
            if monotonic() - start > WALL_S:
                raise TimeoutError('Qwen intent run exceeded wall budget')
            keys = list(prompts)[index:index + 8]
            predictions = generate(model, tokenizer, [prompts[key] for key in keys])
            for key, prediction in zip(keys, predictions, strict=True):
                outputs[key] = prediction.strip()
                raw_output.write(previous.canonical(dict(task=key[0], query=key[1], raw=outputs[key],
                    prompt_sha256=hashlib.sha256(prompts[key].encode()).hexdigest())) + '\n')
            raw_output.flush()
            print(f'Parsed {len(outputs)}/{len(prompts)} distinct instructions', flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**20
    model_rows, ungated_rows, rule_rows = [], [], []
    for row in records:
        original = outputs[row['task'], row['query_text']]
        if row['task'] == 'language_parse':
            model_answer = intent.expand_motion_intent(original)
            ungated_answer = model_answer
            rule_answer = parse_language(row['query_text'])
        else:
            parsed = intent.read_ranking_intent(original)
            require_evidence = any(text in row['query_text'] for text in ('授权', '证据可靠'))
            ungated_answer = intent.ground_ranking(parsed, row['candidate_nodes'], row['relation_metadata'])
            model_answer = intent.ground_ranking(parsed, row['candidate_nodes'], row['relation_metadata'],
                                                require_evidence=require_evidence)
            rule_answer = rank_payload(previous.payload(row))
        model_rows.append(previous.score(row, model_answer) | {'model_intent_valid': model_answer is not None})
        ungated_rows.append(previous.score(row, ungated_answer))
        rule_rows.append(previous.score(row, rule_answer))
    previous.jsonl(out / 'qwen_intent_graph_predictions.jsonl', model_rows)
    previous.jsonl(out / 'qwen_intent_without_explicit_gate_predictions.jsonl', ungated_rows)
    historical = {name: {row['sample_id']: row for row in previous.rows(path)} for name, path in historical_paths.items()}
    assert all({row['sample_id'] for row in records} == rows.keys() for rows in historical.values())
    rule_history = historical['input_only_rule_v2']
    assert all(rule_history[row['sample_id']]['raw_output'] == row['raw_output'] for row in rule_rows)
    results = {name: list(rows.values()) for name, rows in historical.items()} | {
        'qwen_intent_graph': model_rows, 'qwen_intent_without_explicit_gate': ungated_rows}
    summaries = {name: previous.summarize(rows) for name, rows in results.items()}
    model_by_id = {row['sample_id']: row for row in model_rows}
    by_kind = {}
    for name, rows in results.items():
        ranking = [row for row in rows if row['task'] == 'candidate_rerank']
        by_kind[name] = {kind: previous.summarize([row for row in ranking if row['query_kind'] == kind])
                         for kind in sorted({row['query_kind'] for row in ranking})}
    log_counts = {}
    for log in sorted({r['log_token'] for r in records if r['task'] == 'candidate_rerank'}):
        subset = [r['sample_id'] for r in records if r['task'] == 'candidate_rerank' and r['log_token'] == log]
        log_counts[log] = previous.summarize([model_by_id[key] for key in subset])
    previous.dump(out / 'summary.json', dict(variants=summaries, by_kind=by_kind, by_log=log_counts,
        model_sequences=len(outputs), total_rows=len(records), wall_s=monotonic()-start, peak_gpu_mib=peak,
        ranking_texts=sum(task == 'candidate_rerank' for task, _ in prompts), seen_language_texts=16))
    print(out)


if __name__ == '__main__':
    main()

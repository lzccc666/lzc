"""Compare local Qwen next-token choice with frozen full-JSON ranking runs."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import shutil
from time import monotonic

from conceptgraph.project_paths import experiment_directory
from conceptgraph.vlm import qnext_20261124 as previous
from conceptgraph.vlm.qnext_20261124_input_rule import is_reliable


ALPHABET = 'ABCDEFGHZ'
ARMS = ('qwen_choice', 'qwen_choice_with_evidence_gate')
WALL_S = 900


def choice_prompt(query, nodes, relations):
    entries = '\n'.join(f'{letter} {previous.WORDS.get(node["category"], node["category"])} '
                        f'距离{node["distance_m"]}米，位置{node["center_xy"]}，状态{node["motion_state"]}，'
                        f'可靠证据={"是" if is_reliable(node) else "否"}'
                        for letter, node in zip(ALPHABET, nodes))
    codes = {node['node_id']: letter for letter, node in zip(ALPHABET, nodes)}
    labels = {'left_of': '左侧', 'right_of': '右侧', 'in_front_of': '前方', 'behind': '后方'}
    facts = [f'{codes[e["source"]]}在{codes[e["target"]]}的{labels[e["relation"]]}'
             for e in relations if e['source'] in codes and e['target'] in codes and e['relation'] in labels]
    return ('根据车载感知候选选择符合指令的一个目标。候选顺序无意义。位置单位为米，x向前，y向左。'
            '最近和第二近按距离排序。“以…为参照”时，只用已给关系，任一同类参照满足即可。'
            '指令明确要求可靠证据或授权时，只能选可靠证据为是的候选。没有符合要求的候选选Z。'
            '请直接回答一个选项字母。\n指令：' + query + '\n候选：\n' + entries +
            '\n已有关系：' + '；'.join(facts) + '\nZ 无匹配目标')


def rank_candidates(model, tokenizer, observed):
    import torch

    nodes = observed['candidate_nodes']
    ids = [node['node_id'] for node in nodes]
    if not nodes:
        return {None: 0.0}, 0
    assert len(nodes) < len(ALPHABET)
    options = ALPHABET[:len(nodes)] + 'Z'
    tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in options]
    assert all(len(raw) == 1 for raw in tokens)
    scores = defaultdict(float)
    ordered = (nodes, nodes[::-1])
    prompts = [tokenizer.apply_chat_template([dict(role='user', content=choice_prompt(
        observed['query_text'], order, observed['relation_metadata']))], tokenize=False, add_generation_prompt=True)
        for order in ordered]
    encoded = tokenizer(prompts, padding=True, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        logits = model(**encoded, use_cache=False).logits[:, -1, [raw[0] for raw in tokens]].float()
    for order, ranked in zip(ordered, logits.log_softmax(dim=-1).tolist(), strict=True):
        for node_id, score in zip([n['node_id'] for n in order] + [None], ranked, strict=True):
            scores[node_id] += score / len(ordered)
    assert set(scores) == set(ids) | {None}
    return dict(scores), len(ordered)


def make_answer(scores, observed, require_evidence):
    query, nodes = observed['query_text'], observed['candidate_nodes']
    gated = require_evidence and ('证据可靠' in query or '授权' in query)
    valid = [node['node_id'] for node in nodes if not gated or is_reliable(node)] + [None]
    selected = max(valid, key=scores.__getitem__)
    ranking = sorted((node['node_id'] for node in nodes), key=scores.__getitem__, reverse=True)
    if selected is not None:
        ranking.remove(selected)
        ranking.insert(0, selected)
    return previous.canonical(dict(schema_version='1.0.0', selected_node_id=selected, ranking=ranking,
                                   no_match=selected is None, explanation='Qwen candidate choice', confidence=0.5))


def main():
    import torch
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if shutil.disk_usage(previous.ROOT).free < 20 * 2**30:
        raise OSError('Output disk has fewer than 20 GiB free')
    start = monotonic()
    validation = previous.DATA / 'validation_full.jsonl'
    manifest = json.loads((previous.DATA / 'manifest.json').read_text())
    assert previous.sha(validation) == manifest['files_sha256'][validation.name]
    rows = previous.rows(validation)
    assert len(rows) == len({row['sample_id'] for row in rows}) == 171
    bases = ['base', 'old_adapter', 'new_adapter', 'input_only_rule_v2']
    inputs = [validation] + [previous.EVAL / name / 'raw_records.jsonl' for name in bases]
    out = experiment_directory('qwen', 'validation', args.run_id, create=True)
    shutil.copy2(__file__, out / 'source_snapshot.py')
    previous.dump(out / 'protocol.json', dict(count=len(rows), budget_s=WALL_S, storage_budget_bytes=16*2**20,
        input_sha256={str(p): previous.sha(p) for p in inputs}, choice='Qwen selects one letter or Z, average scores in both orders',
        adapter='unadapted, same local Qwen2-VL-2B checkpoint', checkpoint=str(previous.MODEL),
        observed_fields=['query_text', 'candidate_nodes', 'relation_metadata'], no_parameter_updates=True, source_sha256=previous.sha(__file__)))
    recorded = {name: previous.rows(previous.EVAL / name / 'raw_records.jsonl') for name in bases}
    labels = {row['sample_id']: row for row in rows}
    for name, old in recorded.items():
        original = [row for row in old if row['task'] == 'candidate_rerank']
        assert {row['sample_id'] for row in original} == set(labels)
        recorded[name] = [previous.score(labels[row['sample_id']], row['raw_output']) for row in original]
    new = defaultdict(list)
    lock = previous.ROOT / 'outputs/reports/nuscenes_single8_local_v1/local_cuda.lock'
    with lock.open('a+') as lease, (out / 'predictions.jsonl').open('x') as stream:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tokenizer = AutoTokenizer.from_pretrained(previous.MODEL, local_files_only=True, padding_side='left')
        model = previous.load_model()
        model.eval()
        calls = 0
        for index, row in enumerate(rows, 1):
            if monotonic() - start > WALL_S:
                raise TimeoutError('Qwen run exceeded registered wall time')
            observed = previous.payload(row)
            scores, count = rank_candidates(model, tokenizer, observed)
            calls += count
            scores_row = {str(k): v for k, v in scores.items()}
            for arm in ARMS:
                record = previous.score(row, make_answer(scores, observed, arm == ARMS[1]))
                new[arm].append(record)
                stream.write(previous.canonical(dict(variant=arm, option_scores=scores_row, **record)) + '\n')
            if index % 25 == 0:
                print(f'{index}/{len(rows)} questions', flush=True)
    recorded.update(new)
    summary = {name: previous.summarize(records) for name, records in recorded.items()}
    coverage = Counter(previous.stratum(row) for row in rows)
    by_kind = {name: {kind: previous.summarize([r for r in records if r['query_kind'] == kind])
                      for kind in sorted({r['query_kind'] for r in records})} for name, records in recorded.items()}
    previous.dump(out / 'summary.json', dict(tasks=len(rows), coverage=dict(coverage), model_sequences=calls,
        seconds=monotonic()-start, variants=summary, by_query_kind=by_kind))
    print(out)


if __name__ == '__main__':
    main()

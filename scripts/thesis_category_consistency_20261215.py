"""复用原始模型回答，在同一开发集上比较加入显式类别核对前后的查询结果。"""
from conceptgraph.project_paths import PROJECT_ROOT as P,experiment_directory
from conceptgraph.vlm import qwen_navigation_intent as intent,qnext_20261124 as previous
import sys,json,hashlib,shutil
from pathlib import Path
from collections import Counter
Q=P/'outputs/results/qwen/validation/iterations/qwen_intent_graph_20261208_v3';N=P/'outputs/results/nuscenes/validation/iterations';hashes={}
def use(p):
 hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def rows(p):return map(json.loads,use(p).open())
def review(parsed,text):
 cats={c for c,word in previous.WORDS.items() if word in text}
 if parsed and len(cats)==1 and not parsed['anchor'] and not parsed['relation'] and len(parsed['targets'])==1:
  return dict(parsed,targets=sorted(cats))
 return parsed
excluded=json.loads(use(N/'structure_subset_development_navigation_20261209_v1/summary.json').read_text())['excluded_scene_ids']
answers={r['query']:r['raw']for r in rows(Q/'model_intents.jsonl')};before={r['sample_id']:r for r in rows(Q/'qwen_intent_graph_predictions.jsonl')};results=[];groups={};edits=[]
for row in rows(P/'dataset/qwen/qnext_20261124_v1/validation_full.jsonl'):
 if row['scene_id']in excluded:continue
 text=row['query_text'];raw=answers[text];parsed=intent.read_ranking_intent(raw);updated=review(parsed,text);key=row['sample_id'];item=dict(sample_id=key,query=text,raw=raw,updated=updated)
 if updated!=parsed:edits.append(key)
 for tag,u in [('base',parsed),('checked',updated)]:
  pred=intent.ground_ranking(u,row['candidate_nodes'],row['relation_metadata'],require_evidence=any(x in text for x in ('授权','证据可靠')));s=previous.score(row,pred);item[tag]=s
  if tag=='base':assert s['normalized_output']==before[key]['normalized_output']
  c=groups.setdefault(tag,{}).setdefault(s['stratum'],Counter());c.update(n=1,**{k:int(bool(s[k])) for k in ('schema_valid','target_correct','selected_nonnull')})
 results.append(item)
assert len(results)==99
out=experiment_directory('qwen','validation',sys.argv[1],create=True);src=out/'source_snapshot';src.mkdir()
for p in map(Path,[__file__,previous.__file__,intent.__file__]):shutil.copy2(use(p),src/p.name)
previous.jsonl(out/'paired.jsonl',results);summary=dict(groups=groups,modified=edits,inputs=hashes,design='post-hoc development replay; cached Qwen2-VL outputs, deterministic; no training or sampling');(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(groups,edits)

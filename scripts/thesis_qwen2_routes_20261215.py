"""用一个固定文本提示解析论文回放指令，保留逐条输入和回答。"""
import sys, json, shutil, hashlib, time, fcntl
from pathlib import Path
from collections import Counter
from conceptgraph.project_paths import PROJECT_ROOT as P,experiment_directory
from conceptgraph.vlm import qnext_20261124 as base
from scripts.qwen_intent_graph_20261208 import generate
import torch
from transformers import AutoTokenizer
N=P/'outputs/results/nuscenes/validation/iterations';reports=P/'outputs/reports'
prompt='''将中文驾驶指令翻译为一行JSON。只提取以下四项，每项一个值。不要复制原句。
动作可选：接近、接近静止目标、直行、左转、右转、本车道跟车、两车间泊车、靠边停车。去附近或旁边表示接近；目标被要求停着、静止时填接近静止目标。路边停下和靠边停都是靠边停车。
参照和目标均填写原文物体名。只有一个物体且要求接近时，只填目标。两种物体之间有方向词时，先提到的是参照，后提到的是目标。停车时只填参照物。没有的值一律写无。
按示例输出。
路口往左转 → {"动作":"左转","参照":"无","方位":"无","目标":"无"}
继续往前直行 → {"动作":"直行","参照":"无","方位":"无","目标":"无"}
跟住前面同车道的车 → {"动作":"本车道跟车","参照":"无","方位":"前方","目标":"车辆"}
车停在前面两台车之间 → {"动作":"两车间泊车","参照":"两辆车","方位":"中间","目标":"无"}
在那位行人旁的路边停一下 → {"动作":"靠边停车","参照":"行人","方位":"无","目标":"无"}
开到公交车右边那辆小汽车旁边 → {"动作":"接近","参照":"公交车","方位":"右侧","目标":"小汽车"}
驶向那辆静止的卡车 → {"动作":"接近静止目标","参照":"无","方位":"无","目标":"卡车"}
去最近的停着的公交车旁边 → {"动作":"接近静止目标","参照":"无","方位":"无","目标":"公交车"}
去最近停着的行人旁边 → {"动作":"接近静止目标","参照":"无","方位":"无","目标":"行人"}
去最近停着的小汽车旁 → {"动作":"接近静止目标","参照":"无","方位":"无","目标":"小汽车"}
去自行车左侧最近停着的小汽车附近 → {"动作":"接近静止目标","参照":"自行车","方位":"左侧","目标":"小汽车"}
去卡车后方最近停着的自行车附近 → {"动作":"接近静止目标","参照":"卡车","方位":"后方","目标":"自行车"}
去公交车前方停着的公交车旁边 → {"动作":"接近静止目标","参照":"公交车","方位":"前方","目标":"公交车"}
去小汽车右侧停着的货车旁边 → {"动作":"接近静止目标","参照":"小汽车","方位":"右侧","目标":"货车"}
请解析下一条指令，只输出JSON。
'''
def main():
 start=time.monotonic();out=experiment_directory('qwen','validation',sys.argv[1],create=True); src=out/'source_snapshot';src.mkdir();files={}
 def keep(p):files[str(p)]=base.sha(p);return p
 for p in [Path(__file__),Path(base.__file__),P/'scripts/qwen_intent_graph_20261208.py']:shutil.copy2(keep(p),src/p.name)
 nav=json.loads(keep(N/'structure_subset_development_navigation_20261209_v1/summary.json').read_text());tasks={}
 for scene in nav['retrieval']['retained']['scene_ids']:
  for r in map(json.loads,keep(N/f'nu_task_selected99_20261126_retrieval_local_v1/{scene}/method_predictions.jsonl').open()):
   if r['method']=='S2_6':tasks[r['task_id']]=r['query_text']
 assert len(tasks)==1944
 plans=keep(P/'dataset/processed/navstage2_20261124_v2/method_inputs.jsonl');tasks['4.3']=next(r['instruction']for r in map(json.loads,plans.open())if r['task_id']=='reference:scene-0386-main-06')
 replay=json.loads(keep(reports/'chapter4_navigation_figures_20261212/language_model_outputs.json').read_text());texts={r['instruction']for r in replay['lane']+replay['follow_short_variants']};
 for j,s in enumerate(['沿当前车道继续直行。','前面路口右转。','跟着本车道的前车。'],4):assert s in texts;tasks[f'4.{j}']=s
 park=json.loads(keep(reports/'chapter4_parking_figures_20261212/figure_sources.json').read_text());tasks['4.7']=park['between_vehicles']['source_task_instruction'];tasks['4.8']=park['pedestrian_curb']['source_task_instruction']
 tasks['illustration1']='在前面那位行人附近靠边停一下。';tasks['illustration2']='开到摩托车右边离咱们最近的那辆小汽车旁边。'
 for t in map(json.loads,plans.open()):
  if t["scene"] not in nav["excluded_scene_ids"]:tasks[t["task_id"]]=t["instruction"]
 queries=list(dict.fromkeys(tasks.values()));base.dump(out/'inputs.json',tasks);base.dump(out/'protocol.json',dict(prompt=prompt,suffix=" → ",seed=17,model=str(base.MODEL),dtype='bfloat16',do_sample=False,batch=8,inputs=files,model_files={p.name:base.sha(p)for p in base.MODEL.glob('*')if p.is_file()},device=torch.cuda.get_device_name(),purpose='fixed prompt replay of existing commands, no training, no images, no rescoring routes'))
 with (reports/'nuscenes_single8_local_v1/local_cuda.lock').open('a+') as lock,(out/'responses.jsonl').open('x') as stream:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.manual_seed(17);tokenizer=AutoTokenizer.from_pretrained(base.MODEL,local_files_only=True,padding_side='left');model=base.load_model().eval();answer={}
  for i in range(0,len(queries),8):
   batch=queries[i:i+8];pred=generate(model,tokenizer,[prompt+s+" → " for s in batch]);
   for s,a in zip(batch,pred,strict=True):answer[s]=a.strip();print(json.dumps(dict(instruction=s,raw=a),ensure_ascii=False),file=stream,flush=True)
   print(i,len(answer),flush=True)
 base.dump(out/'replay.json',dict(elapsed=time.monotonic()-start,unique=len(answer),items={k:{'text':s,'response':answer[s]}for k,s in tasks.items()}))
if __name__=='__main__':main()

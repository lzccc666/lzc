"""Strict paired localization on identical frame/GT-instance observations."""
import gzip,json,csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path('/home/lzc/lzc');SRC=ROOT/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_near20_cpu_20261127_v1';OUT=ROOT/'outputs/reports/thesis_v7_metrics_20261127'
pairs=[('original_fusion','R1','front'),('S2_3','S2_6','union6')];records=defaultdict(list);inputs={}
for path in sorted(SRC.glob('scene-*.jsonl.gz')):
 inputs[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
 with gzip.open(path,'rt') as stream:
  for row in map(json.loads,stream):
   for a,b,scope in pairs:
    methods=row['result'][scope]
    def distances(m):
     obj=methods[m];tokens=obj['GT_instance_tokens'];assert len(tokens)==len(set(tokens))
     return {tokens[x['truth_index']]:x['distance_m'] for x in obj['metrics']['matches']}
    x,y=distances(a),distances(b)
    for token in sorted(x.keys()&y.keys()):records[a,b,scope].append(dict(scene=row['scene'],log=row['log'],frame_idx=row['frame_idx'],instance_token=token,baseline_error_m=x[token],method_error_m=y[token],delta_m=y[token]-x[token]))
results=[]
for a,b,scope in pairs:
 rs=records[a,b,scope];x=np.array([r['baseline_error_m'] for r in rs]);y=np.array([r['method_error_m'] for r in rs]);logs=sorted({r['log'] for r in rs});groups=np.array([[sum(r['delta_m'] for r in rs if r['log']==log),sum(r['log']==log for r in rs)] for log in logs]);rng=np.random.default_rng(17);sample=groups[rng.integers(0,len(logs),(10000,len(logs)))].sum(axis=1);d=sample[:,0]/sample[:,1]
 result=dict(baseline=a,method=b,scope=scope,paired_GT_observations=len(rs),contributing_logs=len(logs),baseline_mean_m=float(x.mean()),method_mean_m=float(y.mean()),baseline_median_m=float(np.median(x)),method_median_m=float(np.median(y)),mean_paired_delta_m=float((y-x).mean()),median_paired_delta_m=float(np.median(y-x)),difference_of_medians_m=float(np.median(y)-np.median(x)),exploratory_log_cluster_CI95_mean_delta_m=np.quantile(d,[.025,.975]).tolist(),bootstrap_seed=17,bootstrap_repetitions=10000)
 results.append(result)
 with (OUT/f'paired_localization_{a}_vs_{b}_{scope}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
assert results[0]['paired_GT_observations']==765 and results[1]['paired_GT_observations']==9084
(OUT/'paired_localization.json').write_text(json.dumps(dict(rule='Same scene/frame/GT instance; intersection of matched GT observations; sealed <=20m CAM_FRONT XY, original visibility, same-class 3m greedy matching',conditional=True,results=results,input_sha256=inputs,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
t='\n\n## 严格共同GT实例配对定位误差\n\n封存20 m评价内，按同场景、同帧、GT_instance_tokens真实实例对齐，仅取两方法均匹配对象。原可见范围、同类3 m贪心匹配均不变；分母为共同成功匹配的对象观测，不能代表全部GT或未匹配对象。差值定义为后者减前者。\n\n|比较/范围|共同观测n|前者均值m|后者均值m|均值差m|前者中位m|后者中位m|中位数之差m|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for r in results:
 t+=f"|{r['baseline']}→{r['method']} / {r['scope']}|{r['paired_GT_observations']}|{r['baseline_mean_m']:.6f}|{r['method_mean_m']:.6f}|{r['mean_paired_delta_m']:.6f}|{r['baseline_median_m']:.6f}|{r['method_median_m']:.6f}|{r['difference_of_medians_m']:.6f}|\n"
 t+=f"\n{r['baseline']}→{r['method']}：逐笔差值中位数{r['median_paired_delta_m']:.6f} m；{r['contributing_logs']}个有共同观测log，探索性95%聚类区间（均值差）[{r['exploratory_log_cluster_CI95_mean_delta_m'][0]:.6f}, {r['exploratory_log_cluster_CI95_mean_delta_m'][1]:.6f}] m。\n"
t+='\n区间按log有放回采样10000次、seed17，保留log内全部配对，估计对象观测加权均值差；属于探索性新比较，不属于原五项召回检验族。两列中位数之差不等于逐笔差值中位数，均另存。复现：`OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=\'\' /home/lzc/.cg1003/bin/python scripts/paired_near20_localization_cpu.py`。逐笔CSV、输入哈希及脚本哈希见同目录。\n'
p=OUT/'核验报告.md';p.write_text(p.read_text()+t);print(json.dumps(results,indent=2))

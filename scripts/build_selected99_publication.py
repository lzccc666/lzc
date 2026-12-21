"""Read-only figures from completed selected99 receipts."""
from pathlib import Path
import json,hashlib,csv,subprocess,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parents[1];run=R/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1';data=R/'dataset/processed/nuscenes_selected99_single8_local_v1';out=R/'outputs/reports/thesis_selected99_publication_20261126';out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=read(run/'comparison_complete.json');assert c['complete'] and (c['scenes'],c['frames'])==(99,3943)
proof={}
for name,h in c['receipts'].items():
 p=run/name;assert sha(p)==h,name;assert read(p)['complete'];proof[str(p)]=h
E=read(run/'evaluation/summary.json');S=read(run/'sharedscan_evaluation/summary.json');T=read(run/'statistics/summary.json');N=read(run/'navigation_summary.json')
for payload,key,name in [(E,'evaluation_protocol_sha256','evaluation_protocol.json'),(S,'protocol_sha256','sharedscan_auxiliary_protocol_v1.json'),(T,'statistics_protocol_sha256','statistics_protocol_v1.json')]:
 assert sha(data/name)==payload[key];proof[str(data/name)]=payload[key]
assert T['input_evaluation_sha256']==sha(run/'evaluation/summary.json')
subprocess.run([sys.executable,str(R/'scripts/export_selected99_publication.py'),'--evaluation',str(run/'evaluation/summary.json'),'--output',str(out/'counts_validation')],check=True)
def flat(d,prefix=''):
 result={}
 for k,v in d.items():
  key=prefix+k
  if isinstance(v,dict):result.update(flat(v,key+'.'))
  else:result[key]=json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v
 return result
def table(name,rows):
 rows=[flat(x) for x in rows];fields=list(dict.fromkeys(k for row in rows for k in row))
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 with (out/(name+'.md')).open('w') as f:
  f.write('| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n')
  for row in rows:f.write('| '+' | '.join(str(row.get(k,'')) for k in fields)+' |\n')
for name,rows in [('建图与身份_主六条件',E['node']),('八方向关系_全量与端点条件',E['relations']),('共享扫描_辅助控制',S['node']),('共享扫描_关系',S['relations']),('配对差异与区间',T['bootstrap'])]:table(name,rows)
nav=[]
for channel,group in N['counts'].items():
 for protocol,methods in group['protocols'].items():
  for method,counts in methods.items():
   assert counts['positive']+counts['negative']+counts['pending']==counts['tasks']
   assert counts['selected']+counts['rejected']==counts['tasks']
   nav.append(dict(channel=channel,protocol=protocol,method=method,scenes=group['total_scenes'],**counts,positive_correct_rate=counts['positive_selected_correct']/counts['positive'],negative_false_rate=counts['negative_false_selection']/counts['negative']))
table('导航_检索与确认_38场景',nav)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font);plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
methods=['single_frame','original_fusion','R1','S2_1','S2_3','S2_6'];labels=['单帧','原融合','R1','S2单相机','S2三相机','S2六相机']
def save(fig,name):
 fig.tight_layout(rect=(0,.12,1,.9))
 for ext in ['svg','pdf','png']:fig.savefig(out/(name+'.'+ext),dpi=250,bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(10,4))
for ax,scope in zip(axs,['front','front3','union6']):
 rows={x['method']:x for x in E['node'] if x['scope']==scope};truth={x['counts']['truth'] for x in rows.values()};assert len(truth)==1
 for metric,marker in [('recall','o'),('precision','s'),('IDF1','^')]:ax.plot(range(6),[rows[m]['scores'][metric]*100 for m in methods],marker=marker,label=metric)
 ax.set_xticks(range(6),labels,rotation=45,ha='right');ax.set_title(f'{scope}：GT={next(iter(truth))}');ax.set_ylabel('分数 / %');ax.grid(alpha=.2)
axs[0].legend();fig.suptitle('99场景，3943帧：共同评价范围内的主六条件');fig.text(.5,.01,'点估计；配对差异区间见独立图；多相机主条件的LiDAR支持量可变，共享扫描为辅助控制',ha='center',fontsize=8);save(fig,'主六条件_共同分母')
rows=[x for x in T['bootstrap'] if x['primary_family_member']];fig,ax=plt.subplots(figsize=(8,3.8))
for i,x in enumerate(rows):
 v=x['paired_delta']*100;lo,hi=[a*100 for a in x['CI']];ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3)
ax.set_yticks(range(len(rows)),[f"{x['method']} − {x['baseline']} ({x['scope']})" for x in rows]);ax.axvline(0,color='gray',lw=1);ax.set_xlabel('召回率配对差 / 百分点');fig.suptitle('40个采集log配对聚类bootstrap：五项预声明召回比较');fig.text(.5,.01,'99%区间；10000次重采样；Bonferroni五比较族；保留跨零结果',ha='center',fontsize=8);save(fig,'召回率_配对区间')
(out/'核验记录.json').write_text(json.dumps(dict(status='passed_numeric_and_receipts',receipts=proof,comparison_sha256=sha(run/'comparison_complete.json'),figures={p.name:sha(p) for p in out.glob('*.svg')},navigation_scope='38 scenes; legacy1115 695/420; unified1200 138/1002/60 pending'),ensure_ascii=False,indent=2))
# Compact manuscript tables retain count denominators alongside scores.
compact=[]
for row in E['node']+[dict(x,method='S2_6_sharedscan') for x in S['node']]:
 q=row['counts'];v=row['scores']
 compact.append(dict(方法=row['method'],范围=row['scope'],角色='辅助' if row['method'].endswith('sharedscan') else '主条件',帧=q['frames'],GT=q['truth'],预测=q['predictions'],TP=q['true_positive'],召回率=v['recall'],精确率=v['precision'],IDF1=v['IDF1'],IDTP=q['IDTP'],身份GT分母=q['GT_observations'],身份预测分母=q['prediction_observations'],匹配误差米=v['center_error_m'],返回机会=q['official_return_opportunities'],返回同ID=q['official_return_same_id'],返回变ID=q['official_return_changed_id'],返回未知=q['official_return_unknown_id']))
table('论文主表_节点身份与辅助控制',compact)
compact=[]
for x in E['relations']:
 q=x['counts'];v=x['scores'];assert q['TP']+q['full_FN']==q['all_truth'];assert q['resolved_pred']+q['unresolved_pred']==q['all_pred']
 compact.append(dict(方法=x['method'],范围=x['scope'],关系=x['kind'],TP=q['TP'],全预测=q['all_pred'],全参考=q['all_truth'],端点已配对预测=q['resolved_pred'],端点已配对参考=q['conditional_truth'],未知端点预测=q['unresolved_pred'],缺端点FN=q['missing_endpoint_FN'],全量P=v['full_precision'],全量R=v['full_recall'],全量F1=v['full_F1'],条件P=v['conditional_precision'],条件R=v['conditional_recall'],条件F1=v['conditional_F1']))
table('论文主表_八方向关系',compact)

"""v7 figure: same-universe scores and unmatched prediction diagnostics."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
R=Path(__file__).resolve().parents[1];O=R/'outputs/reports/thesis_v7_figures_20261127';O.mkdir(exist_ok=True)
source=R/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_near20_cpu_20261127_v1/all_ranges.csv';diag=R/'outputs/reports/thesis_v7_metrics_20261127/precision_decomposition.json'
rows={x['method']:x for x in csv.DictReader(source.open()) if x['scope']=='union6' and x['method'] in ['S2_1','S2_3','S2_6']};methods=['S2_1','S2_3','S2_6'];d=json.loads(diag.read_text());c=d['counts'];keys=['same_class_3m_GT_occupied','different_class_only_within_3m','no_GT_within_3m'];counts=[c[k] for k in keys]
assert sum(counts)==c['unmatched_predictions']==int(rows['S2_6']['FP']);assert c['predictions']==int(rows['S2_6']['predictions']);assert c['true_positive']==int(rows['S2_6']['TP']);assert c['truth']==21373
for x in rows.values():
 tp,gt,pred=map(int,[x['TP'],x['GT'],x['predictions']]);assert gt==21373 and int(x['frames'])==3943
 for key,value in [('precision',tp/pred),('recall',tp/gt),('F1',2*tp/(gt+pred))]:assert abs(float(x[key])-value)<1e-12
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font);plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':9,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'width_ratios':[1,1.15]})
ax=axs[0]
for metric,label,style,marker,col in [('precision','精确率','-','s','.15'),('recall','召回率','--','o','.4'),('F1','F1','-.','^','.6')]:
 vals=[float(rows[m][metric])*100 for m in methods];ax.plot(range(3),vals,label=label,linestyle=style,marker=marker,color=col,lw=1.2)
ax.set_xticks(range(3),['单相机','三相机','六相机']);ax.set_ylim(0,100);ax.set_ylabel('分数 / %');ax.legend(frameon=False,fontsize=8,loc='upper left');ax.grid(axis='y',color='.9',lw=.5);ax.set_title('（a）共同范围内的S2对照',fontsize=10)
ax=axs[1];names=['同类GT已被配对','近邻仅有异类GT','3 m内无GT'];bars=ax.barh(range(3),counts,color=['.3','.55','.8'],edgecolor='.2',height=.52)
for bar,hatch in zip(bars,['///','xxx','...']):bar.set_hatch(hatch)
ax.set_yticks(range(3),names,fontsize=8);ax.invert_yaxis();ax.set_xlim(0,26000);ax.set_xlabel('未匹配预测计数');ax.set_title('（b）S2六相机失配分解',fontsize=10);ax.tick_params(axis='x',labelsize=8)
for i,n in enumerate(counts):ax.text(n+300,i,f'{n:,} ({n/sum(counts):.1%})',va='center',fontsize=8)
fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.86,wspace=.65)
for ext in ['png','svg','pdf']:fig.savefig(O/('S2共同范围与失配分解.'+ext),dpi=600)
plt.close(fig)
im=Image.open(O/'S2共同范围与失配分解.png');im.resize((1150,round(im.height*1150/im.width))).save(O/'栏宽灰度预览.png')
with (O/'绘图数据.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows['S2_1']));w.writeheader();w.writerows(rows[m] for m in methods)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(O/'核验与来源.json').write_text(json.dumps(dict(scope='99 scenes;3943 frames;union6;CAM_FRONT XY<=20m',GT=21373,unmatched_categories=dict(zip(keys,counts)),checks='P/R/F1 recounted; three disjoint diagnostic counts sum to FP; S2_6 source counts agree',sources={str(p):sha(p) for p in [source,diag,Path(__file__)]}),ensure_ascii=False,indent=2))

"""重绘统一中心补偿与车道约束统计图。"""
from pathlib import Path
import json,hashlib,gzip,lzma,sys,math
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon as Patch,Rectangle
from matplotlib.font_manager import fontManager,FontProperties
from PIL import Image
from shapely.geometry import Polygon,box
from scipy.spatial.transform import Rotation
import numpy as np
D=Path(__file__).resolve().parents[1];S=D/'sources';P=D.parents[1];sys.path.insert(0,str(P));N=P/'outputs/results/nuscenes/validation/iterations';V='nuscenes_selected99_single8_local_v1';read=lambda p:json.loads(p.read_text());save=lambda p,v:p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
from conceptgraph.completion.reference_regions import load_reference_prior
f=json.loads((S/'figures.json').read_text())
fontManager.addfont('/home/lzc/.local/share/fonts/SimSun.ttf');mpl.rcParams.update({'font.family':'SimSun','axes.unicode_minus':False});Q=P/'outputs/results/qwen/validation/iterations';nav=N/'thesis_unified_20261215_v2';reply=Q/'thesis_route_intents_20261215_v1/replay.json'

T=read(S/'tables.json');evidence={};blue='#00578c';rust='#a64113';ink='#162d38';mpl.rcParams.update({'font.size':9.4,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42});C=N/'thesis_compensated_cameras_20261215_v1';A=N/'thesis_continuous_audit_20261215_v1';L=N/'thesis_lane_transitions_20261215_v1'
steel='#78909c';grid='#dbe3e8';teal='#00756f';mpl.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#81959f','xtick.color':ink,'ytick.color':ink,'font.size':9.4,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9.3})
def finish(k,caption,alt,sources,numbers):
 item=f[k];file=Path(item['path']).with_suffix('');fig.savefig(str(file)+'.pdf');fig.savefig(str(file)+'.png',dpi=400);plt.close(fig);item.update(caption=caption,alt_text=alt,source=list(map(str,sources)),generator='scripts/figures_v51.py',evidence='sources/绘图数据_v51.json#'+k);evidence[k]=numbers
BLUE, AMBER, INK = '#285976', '#ba6b3a', '#26343a'
def mapping():
    global fig
    tables = T
    fig = plt.figure(figsize=(5.75,2.64))
    axes=[fig.add_axes([.154,.20,.311,.558]),fig.add_axes([.673,.20,.305,.558])]
    for ax, key, title, names in [
        (axes[0], 'nuscenes_front_methods', '（a）前视建图', ['单帧定位','跨帧融合','深度筛选\n跨帧融合']),
        (axes[1], 'nuscenes_multiview_main', '（b）六相机联合视域', ['单相机','三相机','六相机\n完整图','六相机\n仅当前帧']),
    ]:
        y = np.arange(len(names))
        for d, shift, color in [('50m', -.18, BLUE), ('20m', .18, AMBER)]:
            vals = [float(r[5]) for r in tables[key]['rows'] if r[0] == d]
            bars = ax.barh(y + shift, vals, height=.31, color=color, label=d.replace('m',' m'))
            ax.bar_label(bars, fmt='%.2f', padding=1.6, fontsize=8.6, color=INK)
        ax.set(yticks=y, yticklabels=names, xlim=(0, 94), xticks=range(0,81,20), xlabel='F1 / %', title=title)
        ax.invert_yaxis()
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0,labelsize=9);ax.tick_params(axis='x',labelsize=8.8);ax.set_title(title,fontsize=10,pad=5)
        ax.grid(axis='x', color='#e9edef', linewidth=.7)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncols=2, frameon=False)

    finish('mapping_results',f['mapping_results']['caption'],'右图四组共用小汽车中心补偿，六相机两组仅输出范围不同。',[C/'summary.json',N/'selected69_range50_20261210_v1/summary.json'],[T[k]['rows'] for k in ('nuscenes_front_methods','nuscenes_multiview_main')])


mapping()
src=C/'by_scene.json';scenes=read(src);values={};fig,axes=plt.subplots(1,2,figsize=(5.75,2.97),sharey=True);fig.subplots_adjust(left=.104,right=.99,top=.851,bottom=.21,wspace=.13)
for i,(a,distance)in enumerate(zip(axes,[20,50])):
 vals=np.array([[200*z['true_positive']/(z['truth']+z['predictions']) for typ in ['S2_6','current'] for z in [v[f'{distance}_{typ}']]] for v in scenes.values()]);assert len(vals)==69 and (vals[:,1]>vals[:,0]).all();values[distance]=dict(zip(scenes,vals.tolist()));median=np.median(vals,axis=0);print(distance,median,vals.min(),vals.max());a.set(xlim=(-.48,1.48),ylim=(0,100),xticks=[0,1],xticklabels=['完整场景图','仅当前帧']);a.grid(axis='y',color=grid,lw=.55);a.set_axisbelow(True);a.tick_params(length=2);a.plot([0,1],vals.T,color=steel,lw=.64,alpha=.38);a.plot([0,1],median,color=blue,lw=2.1,marker='o',ms=5.4);a.set_title(('(a) 'if not i else '(b) ')+str(distance)+' m',pad=8,fontsize=10)
 for x,y in enumerate(median):a.text(x+(.07 if x else -.07),y,f'{y:.2f}',ha='left'if x else 'right',va='center',color=blue,fontsize=9.4)
axes[0].set_ylabel('建图 F1（%）',labelpad=1);fig.text(.54,.023,'细线表示单个场景，粗线连接两组的中位数',ha='center',fontsize=9.2);finish('scenes','图5.2 六相机建图两种输出方式的逐场景F1','每条细线连接同一场景的两次评价，69个场景的仅当前帧F1均有所提高。',[src],values)
rows=T['planning_map_constraints']['rows'];fig=plt.figure(figsize=(5.75,2.85));a=fig.add_axes([.235,.17,.741,.683]);y=np.arange(5);a.set(yticks=y,yticklabels=[r[0] for r in rows],xlim=(0,125),ylim=(4.57,-.57),xlabel='路线数（条）');a.set_axisbelow(True);a.grid(axis='x',color=grid,lw=.55);a.tick_params(axis='y',length=0,pad=6)
for j,(name,color) in enumerate([('生成路线',steel),('通过车道规则检查',blue)]):
 bars=a.barh(y+(-.16 if not j else .16),[r[1+2*j] for r in rows],.27,color=color,label=name);a.bar_label(bars,padding=3,fontsize=9)
a.legend(loc='lower center',bbox_to_anchor=(.40,1.0),ncol=2,frameon=False);f['maps']['path']=str(D/'figures/图5.4_五种地图约束下的路线检查.png');f['maps']['pdf']=f['maps']['path'][:-3]+'pdf';finish('maps','图5.4 五种地图约束下的路线生成与检查结果','同时考虑方向和连接时，60条已生成路线全部通过车道复核。',[N/'structure_subset_development_navigation_20261209_v1/summary.json',A/'summary.json',L/'summary.json'],rows)

fig=plt.figure(figsize=(5.75,2.57));ax=fig.add_axes([.207,.213,.759,.592]);rows={};blue='#215c7c';rust='#a94d24'
for name in ['S2_6','current']:
 c=read(C/'summary.json')['results']['20_'+name]['counts'];rows[name]=[c['true_positive'],c['duplicate_nodes'],c['unmatched_predictions']-c['duplicate_nodes']]
left=np.zeros(2)
for vals,co,lab,hatch in zip(np.array(list(rows.values())).T,[blue,'#f1d7c2','#dee4e8'],['正确配对','重复预测','其余未配对预测'],[None,'////',None]):
 ax.barh([1,0],vals,height=.45,left=left,color=co,edgecolor=rust if hatch else 'white',lw=.6,hatch=hatch,label=lab)
 for i,v in enumerate(vals):ax.text(left[i]+v/2,1-i,str(v),ha='center',va='center',color='white' if co==blue else ink,fontsize=8.8,bbox=None if not hatch else dict(fc='#fff8ef',ec='none',pad=.4))
 left+=vals
ax.set(xlim=(0,35000),xticks=range(0,35001,7000),yticks=[0,1],yticklabels=['仅当前帧','完整场景图'],xlabel='预测数 / 次',ylim=(-.5,1.5));ax.grid(axis="x",color=grid,lw=.55);ax.set_axisbelow(True);fig.legend(loc='upper center',ncol=3,columnspacing=1.3,frameon=False)
finish('output','图5.8 nuScenes车周20 m内两种节点输出策略的预测构成','两组均使用小汽车中心补偿。完整场景图有18421次未配对预测，仅当前帧有7331次。',[C/'summary.json'],rows)
save(S/'figures.json',f);save(S/'绘图数据_v51.json',evidence)
m=json.loads((D.parent/'修订稿_v50/sources/绘图依据指纹.json').read_text().replace('修订稿_v50','修订稿_v51'))
for x in [S/'论文正文.md',S/'figures.json',S/'tables.json',S/'绘图数据_v51.json',C/'summary.json',C/'by_scene.json',L/'summary.json',A/'summary.json']:m[str(x)]=sha(x)
save(S/'绘图依据指纹.json',m)

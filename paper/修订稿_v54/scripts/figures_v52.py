"""用表5.3同一批中心补偿结果绘制逐场景对照图。"""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
D=Path(__file__).resolve().parents[1]
S=D/'sources'
N=D.parents[1]/'outputs/results/nuscenes/validation/iterations'
src=N/'thesis_compensated_cameras_20261215_v1/by_scene.json'
read=lambda p:json.loads(p.read_text())
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
scenes=read(src)
figures=json.loads((S/'figures.json').read_text().replace('修订稿_v51','修订稿_v52'))
entry=figures['scenes']
fontManager.addfont(str(Path.home()/'.local/share/fonts/SimSun.ttf'))
ink='#1b2c36';gray='#64737b'
mpl.rcParams.update({'font.family':'SimSun','font.size':10.2,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':gray,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.75,'axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(5.73,2.98))
fig.subplots_adjust(left=.10,right=.978,top=.97,bottom=.235,wspace=.33)
values={}
def f1(z):
    return 200*z['true_positive']/(z['truth']+z['predictions'])
for ax,rad,sub in zip(axs,[20,50],['(a) 20 m','(b) 50 m']):
    pairs={key:[f1(v[f'{rad}_{mode}']) for mode in ['S2_6','current']] for key,v in scenes.items()}
    values[str(rad)]=pairs
    x,y=np.array(list(pairs.values())).T
    assert len(x)==69 and np.all((30<x)&(x<y)&(y<95))
    print(rad,len(x),np.median(x),np.median(y))
    ax.plot([30,95],[30,95],color=gray,ls='--',lw=1)
    ax.scatter(x,y,s=14,ec='#215c7c',fc='none',lw=.85)
    ticks=[30,45,60,75,90]
    ax.set(xticks=ticks,yticks=ticks,xlim=(30,95),ylim=(30,95),aspect='equal',xlabel='完整场景图 F1 / %',ylabel='仅当前帧 F1 / %')
    ax.grid(color='#dce2e5',lw=.5);ax.set_axisbelow(True)
    ax.text(.5,-.30,sub,transform=ax.transAxes,ha='center')
assert values==read(S/'绘图数据_v51.json')['scenes']
fig.savefig(entry['path'],dpi=400,facecolor='white');fig.savefig(entry['pdf'],facecolor='white');plt.close(fig)
entry.update(generator='scripts/figures_v52.py',evidence='sources/绘图数据_v52.json#scenes',alt_text='横轴为完整场景图的建图F1，纵轴为仅当前帧的建图F1。每个点对应一个场景，两个距离范围内的69个点均位于等值虚线上方。',source=[str(src)])
save(S/'figures.json',figures);save(S/'绘图数据_v52.json',dict(scenes=values))
m=json.loads((S/'绘图依据指纹.json').read_text().replace('修订稿_v51','修订稿_v52'))
for p in [S/'论文正文.md',S/'figures.json',S/'绘图数据_v52.json',src]:
    m[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
save(S/'绘图依据指纹.json',m)

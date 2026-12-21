"""用实验原始评分与方法参数重建图3.3、图3.4。"""
import json, math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Wedge, Arc, FancyArrowPatch
import numpy as np
D=Path(__file__).resolve().parents[1]; S=D/'sources'; meta=json.loads((S/'figures.json').read_text())
font=FontProperties(fname=str(Path.home()/'.local/share/fonts/SimSun.ttf'))
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Serif','font.size':9,'axes.unicode_minus':False})
blue='#155d80';rust='#99471f';ink='#172f3b';gray='#566773';light='#bbc8ce'
def text(a,x,y,s,size=9.5,c=ink,**kw):
    a.text(x,y,s,ha=kw.pop('ha','center'),va='center',fontproperties=font,fontsize=size,color=c,**kw)
def frame(h):
    f=plt.figure(figsize=(5.75,h/72));a=f.add_axes([0,0,1,1],xlim=(0,414),ylim=(0,h));a.axis('off');return f,a
def line(a,x,y,X,Y,c=gray,w=1,ls='-',**kw):
    a.plot([x,X],[y,Y],lw=w,color=c,ls=ls,solid_capstyle='butt',**kw)
def arrow(a,x,y,X,Y,c=gray,w=1):
    a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=9,lw=w,color=c,shrinkA=0,shrinkB=0))
def save(f,k):
    p=D/'figures'/Path(meta[k]['path']).name
    f.savefig(p,dpi=480);f.savefig(p.with_suffix('.pdf'));plt.close(f)
# 图3.3。每个点代表累计分数，表3.2给出单项贡献。
f,a=frame(172);xs=[57,158,259,360];Y=lambda z:24+z*55
for j in range(5):
    y=Y(j/2);line(a,30,y,400,y,light if j else gray,.45 if j else .8);text(a,21,y,f'{j/2:g}',9)
line(a,30,24,30,145,gray,.8);text(a,6,86,'累计得分',9.5,rotation=90)
clusters=json.loads((S/'绘图数据_v39.json').read_text())['depth']['evidence']['cluster_scores']
for j,(cl,c,marker,ls) in enumerate(zip(clusters,[blue,rust],['o','s'],['-','--'])):
    vals=np.cumsum([.5*math.log1p(cl['points']),cl['core'],-.15*cl['spread_m']/max(1,.03*cl['median_m']),-.5*cl['past_depth_cost']]);assert abs(vals[-1]-cl['score'])<1e-8
    a.plot(xs,[Y(v) for v in vals],ls=ls,lw=1.5,marker=marker,ms=5,color=c,mfc='white' if j else c,zorder=3)
    for i,(x,v) in enumerate(zip(xs,vals)):
        text(a,x,Y(v)+(10 if (i==0)==bool(j) else -10),f'{v:.3f}',9.4,c,bbox=dict(facecolor='white',pad=.25,edgecolor='none'))
    x=50+188*j;line(a,x,162,x+26,162,c,1.5,ls);a.plot(x+13,162,marker=marker,ms=5,mfc='white' if j else c,color=c)
    text(a,x+32,162,('近簇','远簇')[j]+f"（{cl['points']}个点，{cl['median_m']:.2f} m）",9.6,c,ha='left')
for x,s in zip(xs,['点数得分','加上中心项','扣除离散项','扣除历史项']):text(a,x,10,s,9.5)
save(f,'depth')
# 图3.4。同一候选二分图，两组不同的一对一匹配。
f,a=frame(176)
for x in (138,276):line(a,x,23,x,171,light,.65)
for j,(edges,c,caption) in enumerate([([(0,0),(0,1),(1,1)],gray,'(a) 候选配对'),([(0,1)],rust,'(b) 仅匹配 1 对'),([(0,0),(1,1)],blue,'(c) 最终匹配 2 对')]):
    left=138*j+31;right=left+76;yy=[131,91,51]
    text(a,left,163,'当前观测');text(a,right,163,'历史节点')
    for u,v in edges:line(a,left,yy[u],right,yy[v],c,1.1 if not j else 2,'--' if not j else '-')
    for col,x in enumerate([left,right]):
        for i,y in enumerate(yy):
            active=any(edge[col]==i for edge in edges);border=c if active else '#95a5ac'
            a.add_patch(Circle((x,y),11.2,fc=(c if j else '#edf2f5') if active else 'white',ec=border,lw=1.15,zorder=3))
            a.text(x,y-.35,('123','ABC')[col][i],fontsize=11,ha='center',va='center',color='white' if active and j else ink if active else gray,zorder=4)
    text(a,left+38,11,caption,10)
    if j==2:
        text(a,left,29,'新建节点',8.7,gray);text(a,right,29,'暂时保留',8.7,gray)
save(f,'assignment')

"""用实验原始评分与方法参数重建第三章四幅插图。"""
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
# 图3.5。实心点只标实际观测，时间边界仅作辅助线。
f,a=frame(121);X=lambda t:75+84*t
for x in [0,1,2,2.5]:
    line(a,X(x),22,X(x),93,gray if x==2 else light,.8 if x==2 else .55,(0,(3,3)));text(a,X(x),10,f'{x:g} s',9.3)
text(a,X(2),108,'下排的 2 s 界限',9.3,gray);text(a,360,108,'2.5 s 时的状态',9.5)
a.plot(12,108,'o',ms=5.6,color=blue);text(a,22,108,'实际观测',9.3,ha='left')
for y,s,res,c in [(79,'再次匹配','间隔 1.5 s，保留',blue),(37,'持续缺测','间隔 2.5 s，移除',rust)]:
    text(a,32,y,s);line(a,X(0),y,X(2.5 if y==79 else 2),y,blue if y==79 else gray,1.55);text(a,360,y,res,9.5,c)
    a.plot(X(0),y,'o',ms=6,color=blue)
a.plot(X(1),79,'o',ms=6,color=blue);line(a,X(2),37,X(2.5),37,rust,1.25,'--');text(a,X(1),65,'重新计时',9,blue);text(a,X(2)-6,51,'此时仍保留',8.7,gray,ha='right')
save(f,'expiry')
# 图3.6。保留正文给定的前向与相对位移，明确标出夹角和对应扇区。
f,a=frame(212);ox,oy=98,116
for i,name in enumerate(['前','左前','左','左后','后','右后','右','右前']):
    deg=90+45*i;rad=math.radians(deg)
    a.add_patch(Wedge((ox,oy),86,deg-22.5,deg+22.5,facecolor='#c5dfe9' if i==1 else '#f2f6f7' if i%2 else '#e6edf0',ec='#8096a1',lw=.6))
    text(a,ox+63*math.cos(rad),oy+63*math.sin(rad),name,10.3,blue if i==1 else ink)
a.plot(ox,oy,'o',color=ink,ms=4);text(a,ox,oy,'b',10,ink,bbox=dict(boxstyle='circle,pad=.28',fc='white',ec=gray,lw=.75))
line(a,205,28,205,201,light,.55)
x,y=344,49;u,v=x-93,y+124
arrow(a,378,y,221,y);arrow(a,x,31,x,200);text(a,365,195,'前向');text(a,236,36,'左向')
line(a,u,y,u,v,gray,.8,'--');line(a,u,v,x,v,gray,.8,'--');arrow(a,x,y,u,v,blue,1.7)
a.add_patch(Arc((x,y),80,80,theta1=90,theta2=126.87,color=rust,lw=1.2));text(a,x-17,y+53,'36.9°',9.5,rust,rotation=18)
a.plot(x,y,'o',color=ink,ms=5);a.plot(u,v,'o',color=blue,ms=5);text(a,x+29,y-12,'b (0, 0)');a.text(u+6,v+14,'a (−3, 4)',ha='center',va='center',fontsize=9.5,color=blue)
text(a,297.5,y-12,'3 m');text(a,361,120,'4 m');text(a,282,107,'5 m',10,blue,rotation=-53.13)
text(a,98,11,'(a) 八方向扇区',10.3);text(a,311,11,'(b) 对象 a 在 b 的左前方',10.3)
save(f,'relations_case')

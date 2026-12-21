"""基于 v43 的扇区原图绘制图3.6，按同一时效规则和存档关系图更新图3.5、3.7。"""
from pathlib import Path
import math,json,sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.patches import Wedge,Arc,Rectangle,FancyArrowPatch
D=Path(__file__).resolve().parents[1];P=D.parents[1];S=D/'sources';sys.path.insert(0,str(P))
from conceptgraph.scenegraph import relation_single8_20261125 as provider
meta=json.loads((S/'figures.json').read_text());data=json.loads((S/'绘图数据_v39.json').read_text());font=Path.home()/'.local/share/fonts/SimSun.ttf';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'pdf.fonttype':42,'mathtext.fontset':'stix','font.size':9.7,'axes.unicode_minus':False})
blue='#215c7c';rust='#9a4d22';ink='#192e39';gray='#536571';edge='#b9c7cd'
def frame(h):
    fig=plt.figure(figsize=(5.75,h/72));ax=fig.add_axes([0,0,1,1],xlim=(0,414),ylim=(0,h));ax.axis('off');return fig,ax
def text(x,y,label,size=9.7,c=ink,**options):
    ax.text(x,y,label,fontsize=size,ha=options.pop('ha','center'),va='center',color=c,**options)
def line(x,y,X,Y,c=gray,w=.9,ls='-'):
    ax.plot([x,X],[y,Y],lw=w,color=c,ls=ls,solid_capstyle='butt',zorder=2)
def arrow(x,y,X,Y,c=blue,w=1.4):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='->',mutation_scale=8,color=c,lw=w,shrinkA=0,shrinkB=0,zorder=3))
def save(key):
    p=Path(meta[key]['path']);assert p.parent==D/'figures';fig.savefig(p,dpi=480,facecolor='white');fig.savefig(p.with_suffix('.pdf'));plt.close(fig)
# 阈值按严格大于判断，仅在更新时检查。
manifest=json.loads((P/'dataset/processed/nuscenes_full_20261125_single8_local_v1/method_manifest.json').read_text());ttl=manifest['configs']['S2']['dynamic_ttl_s'];assert ttl==data['expiry']['ttl_s']==2 and data['expiry']['comparison']=='>'
fig,ax=frame(132);X=lambda t:72+92*t
for t in np.arange(0,2.51,.5):
    line(X(t),23,X(t),101,edge,.5,(0,(2,3)));text(X(t),11,f'{t:g}',9.4)
text(32,11,'时间 / s',9.4);ax.plot(12,119,'o',color=blue,ms=5.5);text(23,119,'匹配成功',9.4,ha='left');text(196,119,'距上次匹配超过 2 s 时移除',9.6);text(361,119,'2.5 s 时的判定',9.6)
for y,hits,label in [(86,[0,1],'再次匹配'),(39,[0],'持续缺测')]:
    text(32,y,label);dt=2.5-hits[-1];expired=dt>ttl;c=rust if expired else blue
    line(X(0),y,X(min(2.5,hits[-1]+ttl)),y,blue if not expired else gray,1.45)
    for t in hits:ax.plot(X(t),y,'o',ms=6,color=blue,zorder=5)
    text(361,y,f'{dt:.1f} s，'+('移除' if expired else '保留'),10,c)
line(X(2),39,X(2.5),39,rust,1.4,(0,(3.3,2.5)));line(X(2),34,X(2),45,gray,1.05)
text(X(2),54,'满 2 s',9.5,gray,bbox=dict(facecolor='white',edgecolor='none',pad=.25));text(X(1),72,'重新计时',9.2,blue)
ax.plot(X(2.5),39,marker='x',color=rust,mew=1.55,ms=6.5,zorder=5);save('expiry')
# 沿用 v43 的扇区、颜色、坐标轴与位移线。正文已有公式和存储说明，图内仅标相关几何量。
assert provider.build_edge_snapshot([dict(id='a',center=[-3.,4.]),dict(id='b',center=[0.,0.])],[0.,1.])['edges']==[dict(source='a',target='b',relation='front_left',distance_m=5.)]
fig,ax=frame(209);cx,cy=98,95;r=75;gold='#986321'
text(98,200,'(a) 八方向扇区',10.5);text(313,200,'(b) 相对方位示例',10.5)
for k,label in enumerate(['前','左前','左','左后','后','右后','右','右前']):
    deg=90+45*k;theta=math.radians(deg);bound=math.radians(deg-22.5)
    ax.add_patch(Wedge((cx,cy),r,deg-22.5,deg+22.5,facecolor=['#eaf2f8','#f5efe3'][k%2],edgecolor='none'))
    line(cx,cy,cx+r*math.cos(bound),cy+r*math.sin(bound),'#8999a4',.65,(0,(3,2)))
    text(cx+60*math.cos(theta)-(12 if k==0 else 0),cy+60*math.sin(theta)+(10 if k==2 else 0),label,10)
arrow(cx,cy,cx,183);arrow(cx,cy,10,cy);text(cx+5,179,r'前向 $f$',9.6,blue,ha='left');text(7,84,r'左向 $\ell$',9.6,blue,ha='left')
ax.add_patch(Arc((cx,cy),68,68,theta1=67.5,theta2=112.5,color=gold,lw=1.15));text(cx+14,cy+42,'45°',9.3,gold)
ax.plot(cx,cy,'o',color=ink,ms=4.4,zorder=5);text(cx+10,cy-11,'$b$',11,ink,bbox=dict(fc='#eaf2f8',ec='none',pad=.2))
x,y=335,35;u,v=x-78,y+104
arrow(228,y,403,y,'#747b80',.85);arrow(x,13,x,182,'#747b80',.85);text(401,23,'$X$',10);text(346,179,'$Y$',10)
arrow(x,y,x,y+74);arrow(x,y,x-65,y);text(x+5,y+68,'$f=(0,1)$',10.5,blue,ha='left');text(x-41,y-13,r'$\ell=(-1,0)$',10.5,blue)
line(u,v,u,y,'#97a5ae',.8,':');line(x,y,u,v,gold,1.7)
ax.scatter([x,u],[y,v],s=24,c=[ink,gold],zorder=5);text(u,v+14,'$a=(-3,4)$',10.5);text(x+25,y-13,'$b=(0,0)$',10.5);text(280,86,'5 m',10,gold)
save('relations_case')
# 每个单元格依据原有边的两个端点确定正反方向，按车型分别编号。
case=data['relations_matrix'];ids=case['registry_ids'];pos=np.array(case['right_forward_m']);names=meta['relations_matrix']['labels'];edges={(e['source'],e['target']):e for e in case['edges']}
assert len(edges)==9 and [x['category']for x in meta['case']['cases'][0]['visual_verification']]==['motorcycle']+['car']*4
fig,ax=frame(187);x0=80;w=66;dy=26;yt=153
line(3,185,410,185,ink,1.05);line(3,yt,410,yt,ink,.75);line(3,yt-dy*5,410,yt-dy*5,ink,1.05)
line(3,185,x0,yt,gray,.65);text(59,177,'参照车',9.4);text(22,161,'查询车',9.4)
for i,label in enumerate(names):
    y=yt-(i+.5)*dy;text(x0+(i+.5)*w,169,label,9.8);text(41,y,label,9.8)
    for j in range(5):
        x=x0+(j+.5)*w;dist=np.linalg.norm(pos[i]-pos[j]);bg='#f3f5f6';c=gray;value='—'
        if i!=j:
            e=edges.get((ids[i],ids[j]),edges.get((ids[j],ids[i])))
            if e:
                assert math.isclose(dist,e['distance_m']) and e['relation'] in ['left','right']
                left=(e['relation']=='left')==(e['source']==ids[i]);c=blue if left else rust;bg='#e6f0f6' if left else '#fbefe5';value=('左 ' if left else '右 ')+f'{dist:.2f}'
            else:
                assert dist>12;value='超出范围';bg='white'
        ax.add_patch(Rectangle((x-w/2+.5,y-dy/2+.5),w-1,dy-1,fc=bg,ec='none'));text(x,y,value,9.8,c)
text(207,9,'方位及地面距离（m）',9.5);save('relations_matrix')

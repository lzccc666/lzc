"""Analytical method illustration; no experimental samples."""
from pathlib import Path
import sys,json,hashlib,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge,Arc
from matplotlib import font_manager
from conceptgraph.scenegraph import relation_single8_20261125 as provider
from conceptgraph.completion.relation_single8_independent_20261125 import fixture_checks,independent_label
R=Path(__file__).resolve().parents[1];O=R/'outputs/reports/single8_method_figure_20261126';O.mkdir(exist_ok=True)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
checks=fixture_checks();assert checks['passed']
f=[0.,1.];a=[-3.,4.];b=[0.,0.];edge=provider.build_edge_snapshot([dict(id='a',center=a),dict(id='b',center=b)],f)['edges'];assert edge==[dict(source='a',target='b',relation='front_left',distance_m=5.)];assert independent_label(a,f)=='front_left'
fig,axs=plt.subplots(1,2,figsize=(11,5.8));labels=['前','左前','左','左后','后','右后','右','右前']
ax=axs[0]
for k,label in enumerate(labels):
 theta=90+k*45
 ax.add_patch(Wedge((0,0),2.55,theta-22.5,theta+22.5,facecolor=['#edf3f8','#f5f0e5'][k%2],edgecolor='none'))
 rad=math.radians(theta); tx,ty=2.1*math.cos(rad),2.1*math.sin(rad)
 if k==0:tx=-.38
 if k==2:ty=.32
 ax.text(tx,ty,label,ha='center',va='center')
 boundary=math.radians(theta-22.5);ax.plot([0,2.55*math.cos(boundary)],[0,2.55*math.sin(boundary)],'--',color='#a0a6ab',lw=.9)
ax.annotate('',(0,3),(0,0),arrowprops=dict(arrowstyle='->',lw=1.8,color='#285d80'));ax.text(.12,2.83,'前轴 f',color='#285d80')
ax.annotate('',(-3,0),(0,0),arrowprops=dict(arrowstyle='->',lw=1.8,color='#285d80'));ax.text(-3,-.3,'左轴 ℓ',color='#285d80')
ax.add_patch(Arc((0,0),2.5,2.5,theta1=67.5,theta2=112.5,color='#986b27',lw=1.6));ax.text(.28,1.35,'45°',color='#986b27');ax.plot(0,0,'o',color='#263b4b');ax.text(.62,-.52,'参考节点 b',fontsize=9)
ax.set_title('（a）八方向扇区',pad=18);ax.set_xlim(-3.35,3.35);ax.set_ylim(-3.1,3.3)
ax=axs[1]
ax.annotate('',(2,0),(-4.2,0),arrowprops=dict(arrowstyle='->',color='#777'));ax.annotate('',(0,5.6),(0,-.8),arrowprops=dict(arrowstyle='->',color='#777'));ax.text(1.9,-.35,'世界 X');ax.text(.2,5.25,'世界 Y')
ax.annotate('',(0,3),(0,0),arrowprops=dict(arrowstyle='->',color='#285d80',lw=2));ax.text(.15,2.6,'f = (0, 1)')
ax.annotate('',(-2.4,0),(0,0),arrowprops=dict(arrowstyle='->',color='#285d80',lw=2));ax.text(-2.7,-.5,'ℓ = (−1, 0)')
ax.plot([0,-3],[0,4],color='#986b27',lw=2.2);ax.plot([-3,-3,0],[4,0,0],':',color='#9da4aa',lw=1)
ax.scatter([0,-3],[0,4],s=70,color=['#263b4b','#986b27'],zorder=5);ax.text(.15,-.55,'b = (0, 0)');ax.text(-3.8,4.3,'a = (−3, 4)');ax.text(-3.1,1.8,'d = a − b\n距离 = 5 m',ha='center',bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
ax.text(-4.05,5.35,'示例取 f 与世界 Y 同向',fontsize=9,color='#555');ax.set_title('（b）对象对示例',pad=18);ax.set_xlim(-4.3,2.3);ax.set_ylim(-.8,5.7)
for ax in axs:ax.set_aspect('equal');ax.axis('off')
fig.text(.5,.19,'θ = atan2(d·ℓ, d·f)；k = floor((θ + 22.5°) / 45°) mod 8',ha='center',fontsize=11)
fig.text(.5,.105,'θ ≈ 36.87° → 左前；存储边：a [front_left, 5 m] b',ha='center',fontsize=10)
fig.text(.5,.035,'方法示意：相机前轴投影至地面 XY；每个对象对存储一条方向与距离边。',ha='center',fontsize=9)
fig.subplots_adjust(left=.04,right=.97,top=.91,bottom=.27,wspace=.17)
for ext in ['svg','pdf','png']:fig.savefig(O/('八方向关系方法示意.'+ext),dpi=350,bbox_inches='tight')
plt.close(fig)
paths=['conceptgraph/scenegraph/relation_single8_20261125.py','conceptgraph/completion/relation_single8_independent_20261125.py']
(O/'核验.json').write_text(json.dumps(dict(independent_fixtures=checks,example=edge,theta_degrees=math.degrees(math.atan2(3,4)),source_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in paths}),ensure_ascii=False,indent=2))

from PIL import Image,ImageOps
im=Image.open(O/'八方向关系方法示意.png').convert('RGB')
im.resize((1200,round(im.height*1200/im.width))).save(O/'栏宽预览.png')
ImageOps.grayscale(im).resize((1200,round(im.height*1200/im.width))).save(O/'灰度预览.png')

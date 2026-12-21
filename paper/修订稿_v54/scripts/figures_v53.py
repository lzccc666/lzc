"""真实前视图、绑定检测框与回放统计。"""
from pathlib import Path
import json,gzip
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle
from PIL import Image
from collections import Counter
W=Path(__file__).resolve().parents[1]
P=W.parents[1]
D=P/'dataset/processed/visual_navigation_20261220'
V=P/'outputs/results/nuscenes/validation/iterations/visual_review_20261220_v53queries2'
def read(p):return json.loads(p.read_text())
q=[json.loads(l) for l in gzip.open(V/'extra.jsonl.gz','rt')]
lookup={(r['id'],r['arm']):r for r in q}
u=read(V/'updates.json')
c=read(D/'catalog.json')
fp=Path.home()/'.local/share/fonts/SimSun.ttf'
fm.fontManager.addfont(str(fp))
mpl.rcParams.update({'font.family':fm.FontProperties(fname=fp).get_name(),'font.size':10,'pdf.fonttype':42,'text.color':'#18232a','axes.unicode_minus':False})
teal='#00685d';red='#a54320'
def export(f,name):
 for ext in ('pdf','png'):f.savefig(W/'figures'/(name+'.'+ext),dpi=370,facecolor='white')
 plt.close(f)
 im=Image.open(W/'figures'/(name+'.png'));im.thumbnail((850,780));im.convert('RGB').save('/tmp/'+name[:4]+'.jpg',quality=95)
def pic(rect,im):
 ax=f.add_axes(rect);ax.imshow(im);ax.axis('off');return ax
f=plt.figure(figsize=(6.12,4.62))
for num,y in [(28,.532),(30,.032)]:
 row=lookup[num,2];nid=row['selected'];pre=lookup[num,0]['selected']
 ev=u[row['frame']][nid];o=c[ev['evidence']];im=Image.open(o['path'])
 assert nid.endswith('13' if num==28 else '27') and pre.endswith('29' if num==28 else '28')
 ax=pic([.01,y+.048,.592,.445],im)
 for key in ([nid] if num==28 else [pre,nid]):
  v=c[u[row['frame']][key]['evidence']];assert o['path']==v['path']
  x1,y1,x2,y2=v['box'];col=teal if key==nid else red
  for color,w in [('white',2.35),(col,1.25)]:ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec=color,lw=w))
  ax.text((x1+x2)/2,y1-30,str(int(key.split('-')[1])),ha='center',va='bottom',color='white',fontsize=10,bbox=dict(fc=col,ec='white',pad=1,lw=.5))
 pic([.624,y+.257,.362,.229],im.crop(o['roi']))
 info=['公交车 → 货车','目标由29号改为13号'] if num==28 else ['28号白车，15.78 m','27号灰车，16.46 m']
 for j,t in enumerate(info):f.text(.805,y+.194-j*.080,t,ha='center',va='center',fontsize=10.3,color=teal if j==1 else '#172530')
 f.text(.50,y+.015,'(a)  13号车的历史观测与类别复核' if num==28 else '(b)  前视图中的白车与灰车',ha='center',va='center',fontsize=11)
export(f,'图4.1_车辆类别复核与颜色选点')
a=read(D/'answers.json')
f,ax=plt.subplots(figsize=(6.12,2.52));f.subplots_adjust(left=.239,right=.927,bottom=.20,top=.79)
for i,(key,title) in enumerate([('target','目标车颜色'),('anchor','参照车颜色'),('park','车旁停车'),('absent','无匹配目标')]):
 items=[x for x in a if x['kind']==key]
 for arm,dy,color,hatch,lab in [(0,.18,'#adc2d6','///','多帧类别'),(2,-.18,'#26786c','','类别复核与颜色筛选')]:
  value=sum(lookup[x['id'],arm]['selected']==x['expected'] for x in items)
  ax.barh(3-i+dy,value,height=.31,fc=color,ec='#244461',lw=.6,hatch=hatch,label=lab if not i else None)
  ax.text(value+.15,3-i+dy,str(value),va='center',fontsize=10)
ax.set_yticks([3,2,1,0],['目标车颜色（12）','参照车颜色（7）','车旁停车（3）','无匹配目标（4）'])
ax.set_xlim(0,11);ax.set_xticks(range(0,11,2));ax.set_xlabel('选对目标或正确拒绝的指令数（条）',labelpad=1)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',lw=.4,color='#ced7de');ax.set_axisbelow(True)
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.4,.98),frameon=False)
export(f,'图5.3_颜色指令选点结果')

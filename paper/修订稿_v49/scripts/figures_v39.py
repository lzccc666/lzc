"""从本地冻结记录与算法实现绘制论文插图，不运行推理。"""
from pathlib import Path
import json,lzma,hashlib,sys,math,ast
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,Polygon,FancyArrowPatch,Arc
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
D=Path(__file__).resolve().parents[1]; P=D.parents[1]; S=D/'sources'; F=D/'figures'; sys.path.insert(0,str(P))
N=P/'outputs/results/nuscenes/validation/iterations'; K=P/'outputs/results/kitti/validation/iterations'; C=P/'conceptgraph'; A=N/'nuscenes_selected99_single8_local_v1/scene-0916/frames.jsonl.xz'; R=N/'selected69_range50_20261210_v1/by_scene.json'; V=N/'structure_subset_development_navigation_20261209_v1/summary.json'; Q=P/'outputs/results/qwen/validation/iterations/qwen_navigation_scope_20261209_v1/summary.json'; T=K/'kitti_tracking_vehicle_center_20261208_v1/summary.json'
font=Path.home()/'.local/share/fonts/SimSun.ttf';fontManager.addfont(font);name=FontProperties(fname=font).get_name()
ink='#1b2c36';blue='#215c7c';rust='#a94d24';gray='#64737b';ice='#e5eff5';sand='#faeee3';grid='#dce2e5'
mpl.rcParams.update({'font.family':name,'font.size':10.2,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':gray,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.75,'axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'legend.frameon':False,'legend.fontsize':9.5,'pdf.fonttype':42,'mathtext.fontset':'stix','lines.linewidth':1.25})
def read(p):return json.loads(p.read_text())
meta=read(S/'figures.json'); tables=read(S/'tables.json'); data={}; hashes={}
def save(fig,key,tag,alt,src,info,kind='实验统计'):
 path=F/('图'+tag+'.png');fig.savefig(path,dpi=400,facecolor='white');fig.savefig(path.with_suffix('.pdf'));plt.close(fig)
 for p in src:
  if str(p) not in hashes:hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 meta[key]=dict(**({"caption":meta[key]["caption"]} if key in meta and "caption" in meta[key] else {}),path=str(path),pdf=str(path.with_suffix('.pdf')),alt_text=alt,source=list(map(str,src)),generator='scripts/figures_v39.py',kind=kind,evidence='sources/绘图数据_v39.json#'+key)
 data[key]=info

def canvas(h):
 fig=plt.figure(figsize=(5.73,h*5.73/14.6));ax=fig.add_axes([0,0,1,1],xlim=(0,14.6),ylim=(0,h));ax.axis('off');return fig,ax
def text(x,y,t,sz=10,c=ink,**kw):ax.text(x,y,t,fontsize=sz,color=c,ha=kw.pop('ha','center'),va='center',**kw)
def box(x,y,w,h,t,c=blue,bg=ice,sz=10,ls='-'):
 ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,ec=c,fc=bg,lw=1,ls=ls));text(x,y,t,sz)
def line(pts,c=gray,ls='-',lw=1):ax.plot(*zip(*pts),c=c,ls=ls,lw=lw,zorder=1)
def arrow(p,q,c=ink,ls='-',lw=1):ax.add_patch(FancyArrowPatch(p,q,mutation_scale=10,lw=lw,color=c,arrowstyle='-|>',shrinkA=0,shrinkB=0,linestyle=ls))
def axes(h,l=.13,r=.96,b=.23,t=.94):
 fig,ax=plt.subplots(figsize=(5.73,h));fig.subplots_adjust(left=l,right=r,bottom=b,top=t);return fig,ax
def gridx(ax):ax.grid(axis='x',color=grid,lw=.55);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=5)
with lzma.open(A,'rt') as stream: frame=next(a for a in map(json.loads,stream) if a['frame_idx']==14)
g=frame['methods']['S2_6'];cam=frame['views'];sample={'scene':frame['scene'],'frame_idx':14,'sample_token':frame['sample_token'],'method':'S2_6'}
assert len({v['lidar_token'] for v in cam.values()})==1
order=['FRONT_LEFT','FRONT','FRONT_RIGHT','BACK_RIGHT','BACK','BACK_LEFT']; times=[cam['CAM_'+k] for k in order]; dt=[(x['camera_timestamp_s']-x['lidar_timestamp_s'])*1000 for x in times]
fig,ax=axes(2.32,.135,.961,.235,.955);y=np.arange(6);ax.hlines(y,0,dt,color=blue,lw=1.3);ax.scatter(dt,y,s=25,color=blue);ax.set(yticks=y,yticklabels=['左前视','前视','右前视','右后视','后视','左后视'],xlim=(0,56),ylim=(5.55,-.55),xlabel='相对激光雷达采样时刻的时间差 / ms');gridx(ax)
for i,x in enumerate(dt):ax.text(x+1,i,f'{x:.2f}',va='center',fontsize=9.5)
save(fig,'time_example','2.2_六路相机采样时差','同一次雷达扫描对应六路相机，左前视与左后视的采样时差分别为6.96和49.54毫秒。',[A],{**sample,'times':{k:{f:v[f] for f in ('camera_timestamp_s','lidar_timestamp_s','lidar_token')} for k,v in zip(order,times)},'delta_ms':dt},'回放')
fig,ax=canvas(3.65);text(.46,1.8,'$x$',14);line([(.78,1.8),(1.42,1.8)],ink);ax.scatter(1.42,1.8,c=ink,s=12)
for yy in [2.84,.78]:line([(1.42,1.8),(1.42,yy)],ink)
arrow((1.42,2.84),(4.52,2.84));box(6.68,2.84,4.3,1.1,'冻结权重  $W_0$  $(m × n)$',gray,'white',10);arrow((8.83,2.84),(12.07,2.84));line([(12.07,2.84),(12.07,2.65)],ink);arrow((12.07,2.65),(12.07,2.16))
arrow((1.42,.78),(2.13,.78));box(3.54,.78,2.82,1.1,'$A$  $(r × n)$');arrow((4.95,.78),(5.62,.78));box(7.03,.78,2.82,1.1,'$B$  $(m × r)$');arrow((8.44,.78),(9.07,.78));box(10.1,.78,2.06,1.1,'缩放 $α/r$',gray,'white');line([(11.13,.78),(12.07,.78)],ink);arrow((12.07,.78),(12.07,1.44));ax.add_patch(Circle((12.07,1.8),.36,ec=ink,fc='white'));text(12.07,1.8,'+',13);arrow((12.43,1.8),(13.76,1.8));text(14.08,1.8,'$h$',14);text(5.27,1.81,'可训练的低秩分支',9.5,blue)
save(fig,'lora','2.3_低秩适配','同一输入分别通过冻结权重和低秩分支，低秩增量经缩放后与原输出相加。',[S/'论文正文.md'],{'locator':'式（2.6）','dimensions':['m×n','r×n','m×r']},'原理示意')
o=next(v for v in g['raw_observations'] if v['source_key'][0]=='CAM_FRONT' and v['category']=='motorcycle'); e=o['depth_evidence'];cl=e['cluster_scores'];assert [x['points'] for x in cl]==[9,11] and e['selected_cluster']==0
fig,ax=plt.subplots(1,2,figsize=(5.73,2.47));fig.subplots_adjust(left=.11,right=.99,bottom=.31,top=.93,wspace=.39)
for a,k,lab,mx in zip(ax,['points','score'],['有效点数 / 个','综合得分'],[13.6,2.22]):
 vals=[v[k] for v in cl];bars=a.bar([0,1],vals,color=[blue,'white'],edgecolor=[blue,rust],width=.54);bars[1].set_hatch('////');a.set(xticks=[0,1],xticklabels=['11.65','14.25'],ylabel=lab,ylim=(0,mx),xlim=(-.65,1.65),xlabel='簇内中位深度 / m');a.bar_label(bars,fmt='%.2f' if k=='score' else '%d',padding=2,fontsize=10);a.set_yticks([0,3,6,9,12] if k=='points' else [0,.5,1,1.5,2]);a.grid(axis='y',lw=.5,color=grid);a.set_axisbelow(True)
fig.text(.29,.03,'(a) 各簇的点数',ha='center');fig.text(.805,.03,'(b) 各簇的得分',ha='center');save(fig,'depth','3.3_摩托车深度簇筛选','实心柱为选中的近簇，点数为9，得分为1.83。斜线柱为远簇，点数为11，得分为0.60。',[A,C/'slam/sparse_observations.py'],{**sample,'key':o['key'],'evidence':e},'回放')
fig,ax=canvas(5.1)
for z,sub in [(0,'(a) 允许关联的对象对'),(7.46,'(b) 一对一分配结果')]:
 text(z+1.3,4.68,'当前观测');text(z+5.83,4.68,'历史节点');text(z+3.55,.31,sub)
 for i,yy in enumerate([3.76,2.48,1.2]):
  box(z+1.3,yy,1.84,.84,'观测 '+str(i+1));box(z+5.83,yy,1.85,.84,'节点 '+chr(65+i),gray,'white')
 for i,j in [(0,0),(1,1)]:arrow((z+2.22,3.76-i*1.28),(z+4.88,3.76-j*1.28),blue)
 if not z:arrow((z+2.22,3.76),(z+4.88,2.48),blue)
 else:text(z+3.58,1.2,'新建',9.5,rust);text(z+5.83,.61,'',9);line([(z+2.22,1.2),(z+3.03,1.2)],rust,'--');text(z+5.83,1.80,'未匹配',8.4,gray)
line([(7.29,.78),(7.29,4.9)],grid)
save(fig,'assignment','3.4_跨帧一对一分配','观测1可与A或B关联，观测2只与B关联。分配后观测1接续A，观测2接续B，观测3单独建点，C未匹配。',[C/'completion/association.py'],{'illustration':'合法边1A、1B、2B，最大匹配唯一，无实测分数'},'方法示意')
fig,ax=canvas(3.87);x0=3.38;edge=10.6;line([(edge,.72),(edge,3.67)],gray,'--');text(edge,3.57,'2 s',10,bbox=dict(fc='white',ec='none',pad=1));text(1.55,2.66,'再次观测');text(1.55,1.40,'持续缺测');
for yy,stop in [(2.66,7.67),(1.40,edge)]:
 line([(x0,yy),(stop,yy)],blue,'-',1.9);ax.scatter(x0,yy,s=30,c=blue,zorder=3)
line([(7.67,2.66),(14.03,2.66)],blue,'-',1.9);ax.scatter(7.67,2.66,s=32,c=blue,zorder=3);text(7.67,3.20,'更新观测时刻',9.5,blue);text(12.46,3.2,'节点保留',9.5);ax.scatter(edge,1.4,s=27,c=blue,zorder=3);line([(edge,1.4),(14.03,1.4)],rust,':',1.4);text(12.42,1.92,'超时移除',9.5,rust);text(6.93,1.93,'保留原编号',9.5);arrow((x0,.67),(14.12,.67));text(x0,.28,'上次观测');text(13.38,.28,'时间');save(fig,'expiry','3.5_短期节点过期判定','短期节点在2秒以内再次获得观测会更新计时起点，持续缺测超过2秒才从活动集合中移除。',[C/'slam/streamlined_mapping.py'],{'locator':'式（3.11）','ttl_s':2,'comparison':'>'},'方法示意')
# 只使用原始前视预测和关系记录。矩阵的反向项由交换端点得到。
registry=g['relation_node_registry']; ids=[60,43,16,49,58]; names=[registry[str(i)] for i in ids];xy={v['node_id']:np.asarray(v['center'][:2]) for v in g['predictions']};ed={(v['source'],v['target']):v for v in g['edges'] if v['source'] in ids and v['target'] in ids};assert len(ed)==9
pos=np.array([xy[n] for n in names]);pose=np.array(cam['CAM_FRONT']['camera_pose']);f=pose[:2,2];f/=np.linalg.norm(f);pt=(pos-pose[:2,3])@np.stack([[f[1],-f[0]],f]).T
fig,ax=canvas(6.3)
for i in range(5):
 for j in range(5):
  x=4.53+j*2.14;y=4.92-i*.9;tag='';color=gray;bg='#f2f4f5'
  if i!=j:
   dist=np.linalg.norm(pt[i]-pt[j]);edge=ed.get((ids[i],ids[j]),ed.get((ids[j],ids[i])))
   if edge:
    assert abs(dist-edge['distance_m'])<1e-7 and edge['relation'] in ['left','right'];left=(edge['relation']=='left')==(edge['source']==ids[i]);tag=('左 ' if left else '右 ')+f'{dist:.2f}';color=blue if left else rust;bg=ice if left else sand
   else:assert dist>12;tag='无边';bg='white'
  else:tag='—'
  ax.add_patch(Rectangle((x-1.06,y-.44),2.12,.88,fc=bg,ec='white'));text(x,y,tag,9.9,color)
  if not i:text(x,5.84,'参照 '+str(j+1))
  if not j:text(1.86,y,str(i+1)+('  摩托车' if i==0 else '  小汽车'))
text(1.86,5.84,'查询对象');text(7.3,.38,'方位及地面距离（m）',9.6)
save(fig,'relations_matrix','3.7_前视对象关系查询','按行查询对象相对列中参照物的方位与距离。5个对象的10个对象对中有9对建边，1号与5号间距超过12米。',[A,C/'scenegraph/relation_single8_20261125.py'],{**sample,'node_ids':names,'registry_ids':ids,'right_forward_m':pt.tolist(),'edges':list(ed.values()),'unlinked_distance_m':float(np.linalg.norm(pt[0]-pt[4]))},'回放')
fig,ax=canvas(5.35)
for y,t in [(4.4,'指令中的类别、方位\n和参照物'),(2.55,'当前场景图中的\n对象和关系')]:
 box(1.97,y,3.74,1.32,t,gray,'white');line([(3.84,y),(4.22,y),(4.22,3.47)])
arrow((4.22,3.47),(4.66,3.47));box(6.25,3.47,3.15,1.4,'筛选候选对象\n核对参照关系');arrow((7.83,3.47),(8.38,3.47));box(9.93,3.47,3.09,1.4,'计算候选得分\n判断是否选取');arrow((11.48,3.47),(12,3.47));box(13.27,3.47,2.5,1.4,'返回目标\n及位置');arrow((9.93,2.77),(9.93,1.42));box(9.93,.86,3.09,1.1,'不返回目标',rust,sand);text(10.24,2.10,'证据不足',9.4,rust,ha='left');line([(6.25,2.77),(6.25,.86)]);arrow((6.25,.86),(8.37,.86));text(5.96,1.68,'无候选',9.4,rust,ha='right')
save(fig,'retrieval_flow','4.1_场景图目标检索流程','指令条件与场景图共同限定候选。无候选或证据不足时不返回目标。',[S/'论文正文.md',C/'navigation/semantic.py'],{'locator':'4.2.1、4.2.2，概括查询顺序，未把静止确认合并到检索结果'},'流程图')
selector=C/'navigation/target_selector.py'; fn=next(n for n in ast.parse(selector.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_bbox_ring_points');scope={'np':np,'math':math};exec(compile(ast.Module(body=[fn],type_ignores=[]),'ring','exec'),scope);xy=np.array([3.45,3.19]);ext=np.array([3.0,1.55]);ring=np.array(scope['_bbox_ring_points'](xy,ext,1.46,12));fig,ax=canvas(6.4)
ax.add_patch(Rectangle(xy-ext/2,*ext,ec=blue,fc=ice));
for p in ring:line([xy,p],'#82929b','--',.85)
ax.scatter(*ring.T,s=27,ec=blue,fc='white',lw=1.2,zorder=5);ax.scatter(*xy,s=26,marker='+',color=ink,zorder=5);text(3.45,2.8,'目标',9.4,bbox={'fc':ice,'ec':'none','pad':.35});text(3.45,5.95,'环形候选点',10);arrow((4.36,5.87),ring[2]+[.05,.12]);text(3.45,.38,'(a) 从包围框边界向外取点');line([(7.16,.89),(7.16,6.02)],grid)
box(11.05,5.64,4.25,.95,'投影到合法车道');arrow((11.05,5.16),(11.05,4.59));box(11.05,4.1,4.25,.95,'剔除重复的投影点',gray,'white');arrow((11.05,3.62),(11.05,3.05));box(11.05,2.56,4.25,.95,'检查目标距离与净空',gray,'white');arrow((11.05,2.08),(11.05,1.57));box(11.05,1.22,4.25,.68,'保留可供搜索的终点');text(11.05,.38,'(b) 车道投影与终点筛选')
save(fig,'ring','4.2_接近点生成与筛选','左图按相等角度从目标包围框向外取12个候选点，右图为车道投影、去重和净空检查。',[selector],{'functions':['_bbox_ring_points','_generate_lane_goal_candidates'],'count':12,'illustration':'示意比例，无实测尺度'},'方法示意')
scenes=read(R);assert len(scenes)==69;stats={};fig,axs=plt.subplots(1,2,figsize=(5.73,2.98));fig.subplots_adjust(left=.10,right=.978,top=.97,bottom=.235,wspace=.33)
for a,rad,sub in zip(axs,[20,50],['(a) 20 m','(b) 50 m']):
 records={};
 for key,v in scenes.items():
  pair=[v['center'][typ]['union6_ego'+str(rad)]['all'][arm]['counts'] for typ,arm in [('complete','baseline'),('current','compensated')]];records[key]=[200*i['tp']/(i['gt']+i['pred']) for i in pair]
 x,y=np.array(list(records.values())).T;assert np.all(y>x);a.plot([30,95],[30,95],color=gray,ls='--',lw=1);a.scatter(x,y,s=14,ec=blue,fc='none',lw=.85);ticks=[30,45,60,75,90];a.set(xticks=ticks,yticks=ticks,xlim=(30,95),ylim=(30,95),aspect='equal',xlabel='完整场景图 F1 / %',ylabel='最终输出 F1 / %');a.grid(color=grid,lw=.5);a.set_axisbelow(True);a.text(.5,-.30,sub,transform=a.transAxes,ha='center');stats[str(rad)]=dict(by_scene_pct=records,median_pct=[np.median(x),np.median(y)],higher=int(sum(y>x)))
save(fig,'scenes','5.2_逐场景建图对照','两个子图的每个点对应一个场景，两种距离下69个场景的最终输出F1均高于完整图。',[R],stats)
summary=read(V);names=['单相机','三相机','六相机'];keys=['S2_1','S2_3','S2_6']; sel={k:summary[k]['retained']['protocols']['combined'] for k in ['retrieval','confirmation']};fig,axs=plt.subplots(1,2,figsize=(5.73,2.89));fig.subplots_adjust(left=.114,right=.98,bottom=.29,top=.83,wspace=.33)
for a,metric,tag in zip(axs,['positive_selected_correct','negative_false_selection'],['(a) 有目标时选对（608条）','(b) 无目标时误选（1276条）']):
 for (k,dt0),shift,color,label in zip(sel.items(),[-.19,.19],[blue,rust],['目标检索','静止确认']):
  vals=[dt0[i][metric] for i in keys];bars=a.bar(np.arange(3)+shift,vals,width=.34,fc=color if shift<0 else 'white',ec=color,hatch=None if shift<0 else '////',label=label);a.bar_label(bars,padding=2,fontsize=9)
 a.set(ylim=(0,265),xticks=range(3),xticklabels=names,yticks=range(0,251,50),ylabel='指令数 / 条');a.grid(axis='y',color=grid,lw=.55);a.set_axisbelow(True);a.text(.5,-.40,tag,transform=a.transAxes,ha='center',fontsize=9.5)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2);save(fig,'retrieval','5.3_静止确认前后目标选择','六相机输入时，静止确认使有目标时选对的指令数由221降至61，无目标时误选的指令数由221降至16。',[V],{k:{m:v[m] for m in keys} for k,v in sel.items()})
m=summary['map_ablation']['retained'];assert m['queries']==143;conds=m['conditions'];keys=['free_space','drivable_area','lane_area','lane_direction','lane_connection','lane_direction_connection'];fig,ax=axes(2.87,.266,.962,.19,.862);y=np.arange(6);names=['自由空间','可行驶区域','车道区域','车道＋方向','车道＋连接','车道＋方向＋连接'];
for k,dy,co,mark,lab in [('route_generated',-.16,blue,'o','生成路线'),('full_lane_legal',.16,rust,'s','通过车道规则检查')]:
 vals=[conds[i][k] for i in keys];ax.hlines(y+dy,0,vals,color=co,lw=1.25,ls='-' if dy<0 else '--');ax.scatter(vals,y+dy,s=20,marker=mark,c=co,label=lab);[ax.text(x+3.2,i+dy,str(x),va='center',fontsize=9) for i,x in enumerate(vals)]
ax.set(xlim=(0,152),xticks=[0,30,60,90,120,143],ylim=(5.52,-.6),yticks=y,yticklabels=names,xlabel='路线数 / 条');gridx(ax);fig.legend(loc='upper center',ncol=2);save(fig,'maps','5.4_六种地图约束下的路线检查','自由空间生成136条路线，25条通过车道检查。加入车道方向和连接约束后生成60条，57条通过。',[V],m)
kt=read(T)['by_sequence'];rows={k:v['full']['car']['paired']['counts'] for k,v in kt.items()};assert sum(v['common'] for v in rows.values())==2625;fig,ax=axes(2.6,.14,.982,.23,.965);y=[(v['paired_error_before_m']-v['paired_error_after_m'])*100/v['common'] if v['common'] else np.nan for v in rows.values()];bars=ax.bar(np.arange(11),y,width=.6,color=blue);ax.set(ylim=(0,10.7),xticks=range(11),xticklabels=list(rows),ylabel='平均中心误差减少量 / cm',xlabel='KITTI Tracking 序列编号',xlim=(-.7,10.85));ax.grid(axis='y',lw=.6,color=grid);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=8.6);ax.bar_label(bars,fmt='%.2f',fontsize=8.6,padding=2);ax.text(10,5,'无共同配对',rotation=90,va='center',ha='center',c=gray,fontsize=9.3)
save(fig,'kitti','5.5_KITTI逐序列补偿效果','各序列在小汽车共同配对上的补偿前后平均误差之差，0004序列减少9.13厘米，0013没有共同配对。',[T],{'counts':rows,'decrease_cm':[v if np.isfinite(v) else None for v in y]})
variants=read(Q)['real_graph']['variants'];arms=['base','old_adapter','new_adapter','input_only_rule_v2','qwen_choice_with_evidence_gate','qwen_intent_graph_v3'];stats={k:variants[k]['retained'] for k in arms};fig,ax=axes(2.78,.282,.946,.209,.826);y=np.arange(6);n=np.array([v['ordinary_covered_correct'] for v in stats.values()]);assert all(v['ranking']['ordinary_covered']==18 and v['ordinary_positive_denominator']==55 for v in stats.values());assert list(n)==[v[1] for v in tables['qwen_candidate_choice']['rows']];ax.barh(y,n,height=.57,color=blue,label='选对');ax.barh(y,18-n,left=n,height=.57,color='white',hatch='////',ec=gray,lw=.7,label='未选对');
for i,v in enumerate(n):
 for x,t,c in [(v/2,v,'white'),((18+v)/2,18-v,ink)]:ax.text(x,i,str(t),ha='center',va='center',color=c,fontsize=10,bbox=None if c=='white' else dict(fc='white',ec='none',pad=.4))
ax.set(yticks=y,yticklabels=['原始Qwen','旧LoRA','短训LoRA','固定规则','候选编号＋证据检查','意图解析＋图查询'],xlim=(0,18),xticks=range(0,19,3),xlabel='正确对象已进入候选池的请求数 / 条',ylim=(5.5,-.5));ax.tick_params(axis='y',length=0);fig.legend(loc='upper center',ncol=2);save(fig,'qwen','5.6_候选池内的目标选择','55条有目标请求中18条包含正确候选。固定规则选对15条，意图解析结合图查询选对13条。',[Q],stats)
fig,ax=axes(2.57,.207,.966,.213,.805);rows={};
for i,(typ,tag) in enumerate([('complete','完整场景图'),('current','当帧观测')]):
 arr=[v['center'][typ]['union6_ego20']['all']['baseline']['counts'] for v in scenes.values()];tp,pred,dup=[sum(x[k] for x in arr)for k in ['tp','pred','duplicates']];rows[typ]=[tp,dup,pred-tp-dup];assert [tp,pred]==[[14589,33020],[13795,21136]][i]
left=np.zeros(2)
for vals,co,lab,hatch in zip(np.array(list(rows.values())).T,[blue,'#f1d7c2','#dee4e8'],['正确配对','重复预测','其余未配对预测'],[None,'////',None]):
 ax.barh([1,0],vals,height=.45,left=left,color=co,edgecolor=rust if hatch else 'white',lw=.6,hatch=hatch,label=lab)
 for i,v in enumerate(vals):ax.text(left[i]+v/2,1-i,str(v),ha='center',va='center',color='white' if co==blue else ink,fontsize=8.8,bbox=None if not hatch else dict(fc='#fff8ef',ec='none',pad=.4))
 left+=vals
ax.set(xlim=(0,35000),xticks=range(0,35001,7000),yticks=[0,1],yticklabels=['当帧观测','完整场景图'],xlabel='预测数 / 次',ylim=(-.5,1.5));gridx(ax);fig.legend(loc='upper center',ncol=3,columnspacing=1.3);save(fig,'output','5.7_六相机预测构成','20米范围内，仅保留当帧有观测的对象后，重复预测由4892次减至2204次，正确配对减少794次。',[R],{'union6_ego20_before_compensation':rows,'columns':['tp','duplicates','pred-tp-duplicates']})
(S/'绘图数据_v39.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');(S/'绘图依据指纹.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n');(S/'figures.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n');print(len(data),len(meta),data['relations_matrix']['unlinked_distance_m'],rows)

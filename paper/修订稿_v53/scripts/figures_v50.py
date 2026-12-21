"""图4.3由前视图、同帧激光扫描和Qwen2-VL回放轨迹绘制。"""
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
f=json.loads((S/'figures.json').read_text().replace('修订稿_v49','修订稿_v50'))
fontManager.addfont('/home/lzc/.local/share/fonts/SimSun.ttf');mpl.rcParams.update({'font.family':'SimSun','axes.unicode_minus':False});Q=P/'outputs/results/qwen/validation/iterations';nav=N/'thesis_unified_20261215_v2';reply=Q/'thesis_route_intents_20261215_v1/replay.json'
inputs=[nav/'4.3.json',P/'dataset/processed/navstage2_20261124_v2/method_inputs.jsonl',N/V/'scene-0386/frames.jsonl.xz',N/V/'scene-0386/source_members.json',P/'dataset/processed'/V/'geometry/scene-0386.json'];taskid='reference:scene-0386-main-06';task=next(v for v in map(json.loads,inputs[1].open())if v['task_id']==taskid);b=read(inputs[0])['result'];fr=next(v for v in map(json.loads,lzma.open(inputs[2],'rt'))if v['frame_idx']==6);assert task['sample_token']==fr['sample_token'];v=fr['views']['CAM_FRONT'];m=read(inputs[3])['members'];g=read(inputs[4]);geo=load_reference_prior(task['map_location']);inputs.append(Path(geo['path']))
def raw(typ,ck):
 a=m[v[typ+'_token']];path=P/'dataset/raw'/V/('archive%02d'%a['archive'])/a['filename'];assert sha(path)==v[ck+'_sha256']==a['sha256'];inputs.append(path);return path
photo=raw('camera','rgb');lidar=raw('lidar','lidar');node=next(r for r in fr['methods']['S2_6']['nodes']if r['node_id']==b['selected_node_id']);assert node['measurement']['observation_keys'][-1]=='scene-0386:6:CAM_FRONT:1533281881.112460:0';det=next(r for r in fr['frontends'] if r['camera']=='CAM_FRONT')['boxes'][0]
pose=g['poses'][v['lidar_token']];cal,=[c for c in g['calibrations'].values() if not c['camera_intrinsic']];pts=np.fromfile(lidar,dtype=np.float32).reshape(-1,5)[:,:3]
def transform(p,c):return Rotation.from_quat(np.roll(c['rotation'],-1)).apply(p)+np.array(c['translation'])
world=transform(transform(pts,cal),pose);states=[x['state']for x in b['predicted_rows']];xy=np.array([[s['x'],s['y']] for s in states]);origin=xy[0];yaw=states[0]['yaw_rad'];mat=np.array([[math.sin(yaw),math.cos(yaw)],[-math.cos(yaw),math.sin(yaw)]]);local=lambda coords:(np.asarray(coords)[...,:2]-origin)@mat;points=local(world);path=local(xy);goal1,goal2=[local(z['proposal']['goal_xy']) for z in b['planning_attempts']];c=np.array(b['selected']['center'][:2]);e=np.array(b['selected']['extent'][:2])/2;corners=local(box(*(c-e),*(c+e)).exterior.coords);car=local(c);print('positions',car,goal1,goal2,path[-1],np.quantile(world[:,2],[.01,.2,.5,.9]));
blue='#00578c';rust='#a64113';ink='#162d38';mpl.rcParams.update({'font.size':9.4,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42});fig=plt.figure(figsize=(5.75,4.99));w=414;h=359;axis=lambda x,y,dx,dy:fig.add_axes([x/w,y/h,dx/w,dy/h]);label=lambda x,y,t:fig.text(x/w,y/h,t,ha='center',va='center',fontsize=9.7)
a=axis(0,227,214,120.375);a.imshow(Image.open(photo));a.set_axis_off();x,y,X,Y=det
for col,lw in [('#2c160a',2.1),('#ffab43',1.28)]:a.add_patch(Rectangle((x,y),X-x,Y-y,fill=False,edgecolor=col,lw=lw))
a.annotate('1号车',xy=((x+X)/2,y-6),xytext=(1170,210),ha='center',color='white',fontsize=9.5,bbox=dict(fc='#80340e',ec='none',pad=1.6),arrowprops=dict(arrowstyle='-',lw=1.15,color='#ffb44e'));label(107,212,'(a) 起始帧前视图像')
a=axis(0,26,214,163);a.set(xlim=(-9,12),ylim=(8,24),aspect='equal');a.set_axis_off();a.add_patch(Rectangle((-9,8),21,16,fc='#f2f5f6',ec='#d0d9de',lw=.75));
for mask,col,size in [(world[:,2]<.18,'#a6b6c0',.56),(world[:,2]>=.18,'#334d5b',1.45)]:
 mask=mask&(points[:,0]>-9)&(points[:,0]<12)&(points[:,1]>8)&(points[:,1]<24);a.scatter(*points[mask].T,s=size,c=col,lw=0)
a.add_patch(Patch(corners,fc='none',ec=rust,lw=1.4));a.annotate('1号车',xy=car+[1,1],xytext=(-4,21.5),fontsize=9.5,color=rust,ha='center',bbox=dict(fc='white',ec='none',pad=.5),arrowprops=dict(arrowstyle='-',color=rust,lw=.8));a.plot([-7,-2],[9,9],color=ink,lw=1.5);a.text(-4.5,9.5,'5 m',ha='center',fontsize=8.8,bbox=dict(fc='#f2f5f6',ec='none',pad=1));label(107,10,'(b) 目标附近的激光点云俯视图')
a=axis(227,26,187,321.375);a.set(xlim=(-9.0,7.0),ylim=(-3.0,24.5),aspect='equal');a.axis('off');a.add_patch(Rectangle((-9.0,-3.0),16,27.5,fc='#f1f3f3',ec='#d1d9dc',lw=.7));window=Polygon(np.array([[-9.0,-3.0],[7.0,-3.0],[7.0,24.5],[-9.0,24.5]])@mat.T+origin)
def draw(geom,fc,ec,z):
 g=geom.intersection(window)
 for p in getattr(g,'geoms',[g]):
  if p.geom_type=='Polygon' and not p.is_empty:a.add_patch(Patch(local(p.exterior.coords),fc=fc,ec=ec,lw=.75,zorder=z))
draw(geo['drivable'],'white','#b7c3c8',1)
for lane in geo['lanes']:
 if lane['token'] in b['selected_lane_tokens']:
  draw(Polygon(lane['polygon']),'#dceaf1','#91abba',2);a.plot(*local(lane['centerline']).T,'--',c='#87a5b4',lw=.7,zorder=3)
a.add_patch(Patch(corners,fc='#fae2cc',ec=rust,lw=1.2,zorder=4));a.plot(*path.T,color=blue,lw=2.25,zorder=6);a.annotate('',xy=path[49],xytext=path[33],arrowprops=dict(arrowstyle='-|>',lw=1.7,color=blue,mutation_scale=12),zorder=7)
for p,txt,pos,col,marker in [(car,'1号车',(-3.7,20.5),rust,None),(goal2,'候选点 B',(-4.6,11.0),blue,'o'),(goal1,'候选点 A',(-4.6,7.1),ink,'o'),(path[0],'自车起点',(-4.6,0.2),blue,'s')]:
 if marker:a.scatter(*p,s=34,marker=marker,facecolor='white' if txt.endswith('A')else col,ec=col,lw=1.1,zorder=9)
 a.annotate(txt,xy=p,xytext=pos,ha='center',va='center',color=col,fontsize=9.4,zorder=8,arrowprops=dict(arrowstyle='-',lw=.75,color=col,shrinkB=4 if marker else 19))
a.text(3.9,3.5,'规划轨迹',color=blue,ha='center');a.plot([.4,1.85],[3.5,3.5],color=blue,lw=.8,zorder=6);a.plot([.3,5.3],[-2,-2],color=ink,lw=1.5);a.text(2.8,-1.4,'5 m',ha='center',fontsize=8.8);a.annotate('前方',xy=(4.9,23.9),xytext=(4.9,21.2),ha='center',fontsize=9,arrowprops=dict(arrowstyle='-|>',color=ink,lw=1));label(320.5,10,'(c) 候选停车点与规划轨迹')
assert any(lane['token']==b['selected_lane_tokens'][-1] and Polygon(lane['polygon']).covers(__import__('shapely').geometry.Point(c)) for lane in geo['lanes']);inputs.append(reply)
file=D/'figures/图4.3_起始帧与停车轨迹';fig.savefig(str(file)+'.png',dpi=400);fig.savefig(str(file)+'.pdf');plt.close(fig);f['navigation_route'].update(path=str(file)+'.png',pdf=str(file)+'.pdf',source=list(map(str,inputs)),generator='scripts/figures_v50.py',caption='图4.3 目标车辆的观测结果与接近轨迹',alt_text='前视相机与激光点云中的1号小汽车，以及与两个候选停车点对应的车道位置。实心点B为选定的候选点。',arm='baseline',sample_token=fr['sample_token']);save(S/'figures.json',f);save(S/'图4.3原始证据_v50.json',dict(file_sha256={str(p):sha(p)for p in inputs},bbox=det,observation=node['measurement']['observation_keys'][-1],sample=fr['sample_token'],lidar_count=len(world),coordinates_m=dict(target=car.tolist(),A=goal1.tolist(),B=goal2.tolist(),end=path[-1].tolist())))
T=read(S/'tables.json');evidence={};f['navigation_route'].update(scene=task['scene'],frame_idx=6,task_id=taskid,path_length_m=b['path_length_m'],instruction=task['instruction'],intent=b['model_intent']);f['navigation_route'].pop('arm',None)
for i,k in enumerate(['navigation_route','navigation_keep_lane','navigation_turn_right','navigation_follow_lead','navigation_park_gap','navigation_park_pedestrian'],3):
 tag='4.'+str(i);item=f[k];item.update(replay=str(nav/(tag+'.json')),parser='Qwen2-VL-2B-Instruct',model_input=read(reply)['items'][tag],intent_source=str(reply))
steel='#78909c';grid='#dbe3e8';teal='#00756f';mpl.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#81959f','xtick.color':ink,'ytick.color':ink,'font.size':9.4,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9.3})
def finish(k,caption,alt,sources,numbers):
 item=f[k];file=Path(item['path']).with_suffix('');fig.savefig(str(file)+'.pdf');fig.savefig(str(file)+'.png',dpi=400);plt.close(fig);item.update(caption=caption,alt_text=alt,source=list(map(str,sources)),generator='scripts/figures_v50.py',evidence='sources/绘图数据_v50.json#'+k);evidence[k]=numbers
src=N/'selected69_range50_20261210_v1/by_scene.json';scenes=read(src);values={};fig,axes=plt.subplots(1,2,figsize=(5.75,2.97),sharey=True);fig.subplots_adjust(left=.104,right=.99,top=.851,bottom=.21,wspace=.13)
for i,(a,distance)in enumerate(zip(axes,[20,50])):
 vals=np.array([[200*z['tp']/(z['gt']+z['pred']) for typ,arm in [('complete','baseline'),('current','compensated')] for z in [v['center'][typ]['union6_ego'+str(distance)]['all'][arm]['counts']]]for v in scenes.values()]);assert len(vals)==69 and (vals[:,1]>vals[:,0]).all();values[distance]=dict(zip(scenes,vals.tolist()));median=np.median(vals,axis=0);print(distance,median,vals.min(),vals.max());a.set(xlim=(-.48,1.48),ylim=(0,100),xticks=[0,1],xticklabels=['完整场景图','最终输出']);a.grid(axis='y',color=grid,lw=.55);a.set_axisbelow(True);a.tick_params(length=2);a.plot([0,1],vals.T,color=steel,lw=.64,alpha=.38);a.plot([0,1],median,color=blue,lw=2.1,marker='o',ms=5.4);a.set_title(('(a) 'if not i else '(b) ')+str(distance)+' m',pad=8,fontsize=10)
 for x,y in enumerate(median):a.text(x+(.07 if x else -.07),y,f'{y:.2f}',ha='left'if x else 'right',va='center',color=blue,fontsize=9.4)
axes[0].set_ylabel('建图 F1（%）',labelpad=1);fig.text(.54,.023,'细线表示单个场景，粗线连接两组的中位数',ha='center',fontsize=9.2);finish('scenes','图5.2 六相机建图两种输出方式的逐场景F1','每条细线连接同一场景的两次评价，69个场景的最终输出F1均有所提高。',[src],values)
rows=T['navigation_v5']['rows'];fig=plt.figure(figsize=(5.75,2.26));a=fig.add_axes([.112,.18,.866,.65]);a.set(xticks=[0,1],xticklabels=['固定规则','Qwen2-VL'],ylim=(0,265),yticks=range(0,251,50),ylabel='误选次数');a.set_axisbelow(True);a.grid(axis='y',color=grid,lw=.55);a.set_xlim(-.56,1.56)
for j,(name,color)in enumerate([('普通检索',steel),('静止确认',blue)]):
 bars=a.bar(np.arange(2)+(-.16 if not j else .16),[1276-row[3]for row in rows[j*2:j*2+2]],.28,color=color,label=name);a.bar_label(bars,padding=3,fontsize=9.6)
a.legend(loc='lower center',bbox_to_anchor=(.51,1.0),frameon=False,ncol=2);finish('retrieval','图5.3 静止确认前后无目标指令的误选次数','1276条无目标指令中，Qwen2-VL解析后误选次数由168降至18。',[Path(T['navigation_v5']['source'])],rows)
rows=T['planning_map_constraints']['rows'];fig=plt.figure(figsize=(5.75,2.85));a=fig.add_axes([.235,.17,.741,.683]);y=np.arange(5);a.set(yticks=y,yticklabels=[r[0] for r in rows],xlim=(0,125),ylim=(4.57,-.57),xlabel='路线数（条）');a.set_axisbelow(True);a.grid(axis='x',color=grid,lw=.55);a.tick_params(axis='y',length=0,pad=6)
for j,(name,color) in enumerate([('生成路线',steel),('通过车道规则检查',blue)]):
 bars=a.barh(y+(-.16 if not j else .16),[r[1+2*j] for r in rows],.27,color=color,label=name);a.bar_label(bars,padding=3,fontsize=9)
a.legend(loc='lower center',bbox_to_anchor=(.40,1.0),ncol=2,frameon=False);f['maps']['path']=str(D/'figures/图5.4_五种地图约束下的路线检查.png');f['maps']['pdf']=f['maps']['path'][:-3]+'pdf';finish('maps','图5.4 五种地图约束下的路线生成与检查结果','同时考虑方向和连接时，60条已生成的路线中57条通过车道复核。',[N/'structure_subset_development_navigation_20261209_v1/summary.json'],rows)
rows=T['qwen_candidate_choice']['rows'];fig=plt.figure(figsize=(5.75,2.45));a=fig.add_axes([.238,.24,.735,.73]);a.set(xlim=(0,100),ylim=(3.56,-.56),yticks=range(4),yticklabels=['模型直接选编号','固定规则','解析后查图','查图前核对类别'],xlabel='候选内目标选择正确率（%）',xticks=np.arange(0,101,20));a.grid(axis='x',color=grid,lw=.55);a.set_axisbelow(True);a.tick_params(axis='y',length=0,pad=6)
for j,index in enumerate([0,3,5,6]):
 r=rows[index];a.barh(j,float(r[3]),height=.58,color=[steel,steel,blue,teal][j]);a.text(float(r[3])-1.8,j,f'{r[2]}/18',va='center',ha='right',color='white',fontsize=9.7);a.text(float(r[3])+1.5,j,r[3]+'%',va='center',fontsize=9.5)
finish('qwen','图5.7 目标已进入候选集合时的选择正确率','同一批18条指令，直接选编号、固定规则、解析后查图和增加类别核对分别选对6、15、13和15条。',[Q/'qwen_navigation_scope_20261209_v1/summary.json',Q/'thesis_category_consistency_20261215_v1/summary.json'],rows);save(S/'figures.json',f);save(S/'绘图数据_v50.json',evidence)

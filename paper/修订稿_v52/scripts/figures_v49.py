"""图4.2沿用原绘图参数。图4.3由前视图、同帧激光扫描和基准组轨迹绘制。"""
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
f=read(S/'figures.json');namespace={'__file__':__file__};orig=(D/'scripts/figures_v39.py').read_text();cmd=orig[:orig.index('with lzma.open(A')]+orig[orig.index("selector=C/'navigation/target_selector.py'"):orig.index('scenes=read(R)')];exec(cmd.replace('检查目标距离与净空','检查与目标及障碍物的距离').replace('去重和净空检查','去重并检查与障碍物的距离').replace("box(11.05,2.56,4.25","box(11.05,2.56,4.85"),namespace);f['ring']=namespace['meta']['ring'];f['ring']['generator']='scripts/figures_v49.py'
inputs=[N/'vehicle_center_planning_20261208_v1/planning_by_task.jsonl.gz',P/'dataset/processed/navstage2_20261124_v2/method_inputs.jsonl',N/V/'scene-0394/frames.jsonl.xz',N/V/'scene-0394/source_members.json',P/'dataset/processed'/V/'geometry/scene-0394.json'];taskid='reference:scene-0394-main-16';task=next(v for v in map(json.loads,inputs[1].open())if v['task_id']==taskid);b=next(v for v in map(json.loads,gzip.open(inputs[0],'rt'))if v['task_id']==taskid)['arms']['baseline'];fr=next(v for v in map(json.loads,lzma.open(inputs[2],'rt'))if v['frame_idx']==16);assert task['sample_token']==fr['sample_token'];v=fr['views']['CAM_FRONT'];m=read(inputs[3])['members'];g=read(inputs[4]);geo=load_reference_prior(task['map_location']);inputs.append(Path(geo['path']))
def raw(typ,ck):
 a=m[v[typ+'_token']];path=P/'dataset/raw'/V/('archive%02d'%a['archive'])/a['filename'];assert sha(path)==v[ck+'_sha256']==a['sha256'];inputs.append(path);return path
photo=raw('camera','rgb');lidar=raw('lidar','lidar');node=next(r for r in fr['methods']['S2_6']['nodes']if r['node_id']==b['selected_node_id']);assert node['measurement']['observation_keys'][-1]=='scene-0394:16:CAM_FRONT:1535731286.762404:2';det=next(r for r in fr['frontends'] if r['camera']=='CAM_FRONT')['boxes'][2]
pose=g['poses'][v['lidar_token']];cal,=[c for c in g['calibrations'].values() if not c['camera_intrinsic']];pts=np.fromfile(lidar,dtype=np.float32).reshape(-1,5)[:,:3]
def transform(p,c):return Rotation.from_quat(np.roll(c['rotation'],-1)).apply(p)+np.array(c['translation'])
world=transform(transform(pts,cal),pose);states=[x['state']for x in b['predicted_rows']];xy=np.array([[s['x'],s['y']] for s in states]);origin=xy[0];yaw=states[0]['yaw_rad'];mat=np.array([[math.sin(yaw),math.cos(yaw)],[-math.cos(yaw),math.sin(yaw)]]);local=lambda coords:(np.asarray(coords)[...,:2]-origin)@mat;points=local(world);path=local(xy);goal1,goal2=[local(z['proposal']['goal_xy']) for z in b['planning_attempts']];c=np.array(b['selected']['center'][:2]);e=np.array(b['selected']['extent'][:2])/2;corners=local(box(*(c-e),*(c+e)).exterior.coords);car=local(c);print('positions',car,goal1,goal2,path[-1],np.quantile(world[:,2],[.01,.2,.5,.9]));
blue='#00578c';rust='#a64113';ink='#162d38';mpl.rcParams.update({'font.size':9.4,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42});fig=plt.figure(figsize=(5.75,4.99));w=414;h=359;axis=lambda x,y,dx,dy:fig.add_axes([x/w,y/h,dx/w,dy/h]);label=lambda x,y,t:fig.text(x/w,y/h,t,ha='center',va='center',fontsize=9.7)
a=axis(0,227,214,120.375);a.imshow(Image.open(photo));a.set_axis_off();x,y,X,Y=det
for col,lw in [('#2c160a',2.1),('#ffab43',1.28)]:a.add_patch(Rectangle((x,y),X-x,Y-y,fill=False,edgecolor=col,lw=lw))
a.annotate('338号车',xy=((x+X)/2,y-6),xytext=(360,240),ha='center',color='white',fontsize=9.5,bbox=dict(fc='#80340e',ec='none',pad=1.6),arrowprops=dict(arrowstyle='-',lw=1.15,color='#ffb44e'));label(107,212,'(a) 起始帧前视图像')
a=axis(0,26,214,163);a.set(xlim=(-15,6),ylim=(10,26),aspect='equal');a.set_axis_off();a.add_patch(Rectangle((-15,10),21,16,fc='#f2f5f6',ec='#d0d9de',lw=.75));
for mask,col,size in [(world[:,2]<.18,'#a6b6c0',.56),(world[:,2]>=.18,'#334d5b',1.45)]:
 mask=mask&(points[:,0]>-15)&(points[:,0]<6)&(points[:,1]>10)&(points[:,1]<26);a.scatter(*points[mask].T,s=size,c=col,lw=0)
a.add_patch(Patch(corners,fc='none',ec=rust,lw=1.4));a.annotate('338号车',xy=car+[1,1],xytext=(-5,23.3),fontsize=9.5,color=rust,ha='center',bbox=dict(fc='white',ec='none',pad=.5),arrowprops=dict(arrowstyle='-',color=rust,lw=.8));a.plot([-2.0,3.0],[11,11],color=ink,lw=1.5);a.text(.5,11.5,'5 m',ha='center',fontsize=8.8,bbox=dict(fc='#f2f5f6',ec='none',pad=1));label(107,10,'(b) 目标附近的激光点云俯视图')
a=axis(227,26,187,321.375);a.set(xlim=(-12.5,5.25),ylim=(-3.4,27.1),aspect='equal');a.axis('off');a.add_patch(Rectangle((-12.5,-3.4),17.75,30.5,fc='#f1f3f3',ec='#d1d9dc',lw=.7));window=Polygon(np.array([[-12.5,-3.4],[5.25,-3.4],[5.25,27.1],[-12.5,27.1]])@mat.T+origin)
def draw(geom,fc,ec,z):
 g=geom.intersection(window)
 for p in getattr(g,'geoms',[g]):
  if p.geom_type=='Polygon' and not p.is_empty:a.add_patch(Patch(local(p.exterior.coords),fc=fc,ec=ec,lw=.75,zorder=z))
draw(geo['drivable'],'white','#b7c3c8',1)
for lane in geo['lanes']:
 if lane['token'] in b['selected_lane_tokens']:
  draw(Polygon(lane['polygon']),'#dceaf1','#91abba',2);a.plot(*local(lane['centerline']).T,'--',c='#87a5b4',lw=.7,zorder=3)
a.add_patch(Patch(corners,fc='#fae2cc',ec=rust,lw=1.2,zorder=4));a.plot(*path.T,color=blue,lw=2.25,zorder=6);a.annotate('',xy=path[116],xytext=path[88],arrowprops=dict(arrowstyle='-|>',lw=1.7,color=blue,mutation_scale=12),zorder=7)
for p,txt,pos,col,marker in [(car,'338号车',(-8.6,23.7),rust,None),(goal2,'候选点 B',(-4.30,18.6),ink,'o'),(goal1,'候选点 A',(-4.30,16.0),blue,'o'),(path[0],'自车起点',(-6.75,.6),blue,'s')]:
 if marker:a.scatter(*p,s=34,marker=marker,facecolor='white' if txt.endswith('B')else col,ec=col,lw=1.1,zorder=9)
 a.annotate(txt,xy=p,xytext=pos,ha='center',va='center',color=col,fontsize=9.4,zorder=8,arrowprops=dict(arrowstyle='-',lw=.75,color=col,shrinkB=4 if marker else 19))
a.text(-4.30,8.4,'规划轨迹',color=blue,ha='center');a.plot([-2.05,-.2],[8.4,8.4],color=blue,lw=.8,zorder=6);a.plot([-11,-6],[-2,-2],color=ink,lw=1.5);a.text(-8.5,-1.4,'5 m',ha='center',fontsize=8.8);a.annotate('前方',xy=(3.1,26.2),xytext=(3.1,22.5),ha='center',fontsize=9,arrowprops=dict(arrowstyle='-|>',color=ink,lw=1));label(320.5,10,'(c) 候选停车点与规划轨迹')
file=D/'figures/图4.3_起始帧与停车轨迹';fig.savefig(str(file)+'.png',dpi=400);fig.savefig(str(file)+'.pdf');plt.close(fig);f['navigation_route'].update(path=str(file)+'.png',pdf=str(file)+'.pdf',source=list(map(str,inputs)),generator='scripts/figures_v49.py',caption='图4.3 目标车辆的观测结果与接近轨迹',alt_text='前视相机与激光点云中的338号小汽车，以及与两个候选停车点对应的车道位置。实心点A为选定的候选点。',arm='baseline',sample_token=fr['sample_token']);save(S/'figures.json',f);save(S/'图4.3原始证据_v49.json',dict(file_sha256={str(p):sha(p)for p in inputs},bbox=det,observation=node['measurement']['observation_keys'][-1],sample=fr['sample_token'],lidar_count=len(world),coordinates_m=dict(target=car.tolist(),A=goal1.tolist(),B=goal2.tolist(),end=path[-1].tolist())))

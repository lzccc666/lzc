"""Render a real GT-audited follow replay with camera and directed lane map."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

from conceptgraph.completion import navsemantic_tasks_20261124 as ref
from conceptgraph.completion.navbench_stage1_20261124 import rows
from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, footprint_polygon
from scripts.run_follow_graph_20261211 import SOURCE_DATA, SOURCE_RUN, compressed_rows, load, request


NAVY = '#17334c'
BLUE = '#1676bb'
ORANGE = '#be601e'
TEAL = '#3d6b67'
LANE = '#789aaa'
PALE = '#e1edf2'


def length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def coords(states):
    return np.array([[s['x'],s['y']] for s in states])


def polygons(shape):
    if shape.geom_type == 'Polygon':
        yield shape
    elif hasattr(shape,'geoms'):
        for component in shape.geoms:
            yield from polygons(component)


def project_box(obj, camera):
    w, l, h = obj['size']
    offsets = np.array([[dx,dy,dz] for dx in (-l/2,l/2)
                        for dy in (-w/2,w/2) for dz in (-h/2,h/2)])
    box_pose = ref.transform(obj)
    corners = offsets@box_pose[:3,:3].T+box_pose[:3,3]
    pose = np.asarray(camera['camera_pose'])
    local = (corners-pose[:3,3])@pose[:3,:3]
    assert np.all(local[:,2]>0)
    pixel = local@np.asarray(camera['intrinsic']).T
    pixel = pixel[:,:2]/pixel[:,[2]]
    return pixel.min(axis=0), pixel.max(axis=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    args = cli.parse_args()
    success={r['task_id']:r for r in rows(args.run/'success_cases.jsonl') if r['arm']=='baseline'}
    pred = max((r for r in rows(args.run/'baseline/predictions.jsonl') if r['task_id'] in success),
               key=lambda r:(length(coords(r['predicted_states'])),r['task_id']))
    record=success[pred['task_id']]
    task=next(r for r in rows(args.run/'baseline/audit_replay_inputs/method_inputs.jsonl')
              if r['task_id']==record['task_id'])
    witness=load(Path(record['witness']))
    target=witness['initial_official_annotation']
    target_token=target['instance_token']
    past=pred['predicted_states']
    ego=np.array([past[0]['x'],past[0]['y']])
    yaw=past[0]['yaw_rad']
    rotate=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    local=lambda p:(np.asarray(p)-ego)@rotate
    front=np.array([next(o['translation'][:2] for o in anchor['objects'] if o['instance_token']==target_token)
                    for anchor in witness['future_official_anchors']])
    t=np.array([a['time_s'] for a in witness['future_official_anchors']])
    t_end=past[-1]['time_s']
    front=np.r_[front[t<t_end],[[np.interp(t_end,t,front[:,i]) for i in (0,1)]]]
    plan=coords(past)
    reference=coords(witness['reference_states'])
    scene=record['scene']
    frame_idx=record['frame_idx']
    manifest=next(s for s in load(SOURCE_DATA/'manifest.json')['scenes'] if s['scene']==scene)
    req=request(manifest)
    directory=SOURCE_RUN/scene
    frame_path=next(p for p in (directory/'frames.jsonl.xz',directory/'frames.jsonl.gz') if p.is_file())
    frame=next(r for r in compressed_rows(frame_path) if r['frame_idx']==frame_idx)
    assert frame['sample_token']==target['sample_token']==task['sample_token']
    camera=frame['views']['CAM_FRONT']
    sensor=req['sensors'][camera['camera_token']]
    filename=sensor['filename']
    raw=SOURCE_DATA.parents[1]/'raw/nuscenes_selected99_single8_local_v1'
    image_path=next(p for p in sorted(raw.glob(f'archive*/{filename}'))
                    if sha256(p.read_bytes()).hexdigest()==camera['rgb_sha256'])
    camera_img=Image.open(image_path).convert('RGB')
    assert camera_img.size==(camera['width'],camera['height'])
    gt_px, gt_hi=project_box(target,camera)
    assert np.all(gt_px>=0) and np.all(gt_hi<camera_img.size)
    clip_xlim=(-6., max(45.,local(front)[-1,0]+5.))
    clip_ylim=(-6.6,7.3)
    shape=box(clip_xlim[0],clip_ylim[0],clip_xlim[1],clip_ylim[1])
    world_clip=affinity.translate(affinity.rotate(shape,yaw,origin=(0,0),use_radians=True),*ego)
    prior=load_reference_prior(task['map_location'])
    route=set(pred['selected_lane_tokens'])
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,
                         'pdf.fonttype':42,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY})
    fig=plt.figure(figsize=(11.2,6.7),facecolor='white')
    grid=fig.add_gridspec(2,2,height_ratios=[1.55,1],width_ratios=[1.23,1],
                          left=.068,right=.973,top=.877,bottom=.155,wspace=.12,hspace=.4)
    ax_frame,ax_info=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])
    ax=fig.add_subplot(grid[1,:])
    fig.text(.068,.963,'同车道前车跟随',fontsize=18,weight='bold',color=NAVY)
    fig.text(.068,.922,f'nuScenes · {scene} · 第 {frame_idx} 帧  |  {task["instruction"]}',
             fontsize=10.2,color='#3c566a')
    ax_frame.set_title('（a）前视相机原始画面',fontsize=11,loc='left',color=NAVY)
    ax_frame.imshow(camera_img)
    ax_frame.add_patch(Rectangle(gt_px,*(gt_hi-gt_px),fill=False,ec='#ffac55',lw=1.65))
    ax_frame.annotate('标注前车',xy=(gt_hi[0],gt_px[1]),xytext=(gt_hi[0]+150,gt_px[1]-87),
          color='white',fontsize=9,ha='center',va='center',
          bbox=dict(boxstyle='round,pad=.25',facecolor='#803907',edgecolor='none'),
          arrowprops=dict(arrowstyle='-',lw=.9,color='#ffac55'))
    ax_frame.set_axis_off()
    ax_info.axis('off')
    ax_info.text(.02,.83,'3 秒内原始规划轨迹',fontsize=12,color=NAVY,weight='bold',transform=ax_info.transAxes)
    ax_info.text(.02,.57,f'{length(plan):.2f} m',fontsize=27,color=BLUE,weight='bold',transform=ax_info.transAxes)
    low=min(c['gap_m'] for c in record['checks'])
    high=max(c['gap_m'] for c in record['checks'])
    ax_info.text(.02,.43,f'规划速度  {pred["command_speed_mps"]:.2f} m/s',fontsize=10.5,color=NAVY,transform=ax_info.transAxes)
    ax_info.text(.02,.31,f'记录自车行驶  {length(reference):.2f} m',fontsize=10.5,color=NAVY,transform=ax_info.transAxes)
    ax_info.text(.02,.19,f'审计车身间距  {low:.2f}–{high:.2f} m',fontsize=10.5,color=NAVY,transform=ax_info.transAxes)
    ax_info.text(.02,.03,'前车身份、道路范围与整车轨迹均通过检查',fontsize=9.6,color=TEAL,transform=ax_info.transAxes)
    for road in polygons(prior['drivable'].intersection(world_clip)):
        ax.fill(*local(road.exterior.coords).T,color='#f0f2f4',zorder=0)
        for hole in road.interiors: ax.fill(*local(hole.coords).T,color='white',zorder=0)
    for lane in prior['lanes']:
        poly=Polygon(lane['polygon'])
        if not poly.intersects(world_clip): continue
        marked=lane['token'] in route
        for part in polygons(poly.intersection(world_clip)):
            ax.fill(*local(part.exterior.coords).T,facecolor=PALE if marked else 'none',
                    edgecolor=LANE if marked else '#c8d0d7',lw=.75 if marked else .45,zorder=1)
        if not marked: continue
        line=LineString(np.asarray(lane['centerline'])[:,:2])
        ax.plot(*local(line.coords).T,ls=(0,(5,3)),color=LANE,lw=.8,zorder=2)
        for s in np.arange(5,line.length-1,10):
            here=local(line.interpolate(s).coords[0])
            later=local(line.interpolate(min(s+1.7,line.length)).coords[0])
            if clip_xlim[0]<here[0]<clip_xlim[1] and clip_ylim[0]<here[1]<clip_ylim[1]:
                ax.annotate('',xy=later,xytext=here,arrowprops=dict(arrowstyle='-|>',lw=1.0,color=TEAL),zorder=3)
    target_box=object_polygon(target)
    ax.fill(*local(target_box.exterior.coords).T,fc='#ffddb4',ec=ORANGE,lw=1.0,zorder=5)
    spec=VehicleSpec()
    ego_body=footprint_polygon(VehicleState(**past[0]),spec)
    ax.fill(*local(ego_body.exterior.coords).T,fc='#c7e4f5',ec=BLUE,lw=1.0,zorder=5)
    ax.plot(*local(reference).T,ls='--',lw=1.2,color=TEAL,zorder=6)
    ax.plot(*local(front).T,ls='-.',lw=1.3,color=ORANGE,zorder=6)
    p=local(plan)
    ax.plot(*p.T,lw=2.3,color=BLUE,zorder=7)
    ax.scatter(*p[[0,-1]].T,s=24,c=BLUE,edgecolors='white',lw=.65,zorder=8)
    target_pred=local(pred['selected_center'][:2])
    ax.scatter(*target_pred,s=36,fc='white',ec=ORANGE,marker='D',lw=1.2,zorder=9)
    ax.annotate('0 s 起点',p[0],xytext=(1,-3.4),fontsize=8.3,color=NAVY,
                arrowprops=dict(arrowstyle='-',color=NAVY,lw=.75),zorder=10)
    ax.annotate('3 s 终点',p[-1],xytext=(p[-1,0]+2,-3.65),fontsize=8.3,color=NAVY,
                arrowprops=dict(arrowstyle='-',color=NAVY,lw=.75),zorder=10)
    end_target=local(front[-1])
    ax.scatter(*end_target,s=21,fc=ORANGE,ec='white',lw=.5,zorder=8)
    ax.annotate('3 s 标注前车中心',end_target,xytext=(end_target[0]-12,-3.4),fontsize=8.3,color=ORANGE,
                arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.75),zorder=10)
    ax.annotate('前车预测中心',target_pred,xytext=(target_pred[0]-9,3.5),fontsize=8.3,color=ORANGE,
                arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.75),zorder=10)
    x_bar=clip_xlim[1]-13
    ax.plot([x_bar,x_bar+10],[5.4,5.4],lw=1.4,color=NAVY)
    ax.vlines([x_bar,x_bar+10],5.14,5.66,color=NAVY,lw=.8)
    ax.text(x_bar+5,5.65,'10 m',ha='center',fontsize=8,color=NAVY)
    ax.set_title('（b）车道场景图与跟车规划轨迹',fontsize=11,loc='left',color=NAVY)
    ax.set(xlim=clip_xlim,ylim=clip_ylim,xlabel='纵向距离（m）',ylabel='横向距离（m）')
    ax.set_aspect('equal')
    ax.xaxis.labelpad = 3
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values(): spine.set_color('#758594')
    proxies=[Patch(fc=PALE,ec=LANE,label='规划所在车道'),
             Line2D([],[],c=TEAL,marker='>',lw=.8,label='车道行驶方向'),
             Patch(fc='#c7e4f5',ec=BLUE,label='初始自车'),
             Patch(fc='#ffddb4',ec=ORANGE,label='初始标注前车'),
             Line2D([],[],color=BLUE,lw=2.2,label='规划轨迹'),
             Line2D([],[],color=TEAL,ls='--',label='记录自车轨迹'),
             Line2D([],[],color=ORANGE,ls='-.',label='标注前车轨迹')]
    fig.legend(handles=proxies,loc='lower center',bbox_to_anchor=(.5,.022),
               frameon=False,ncol=7,fontsize=8.5,columnspacing=1.25)
    prefix=args.run/'follow_lane_audited_scene0053_f30'
    fig.savefig(prefix.with_suffix('.png'),dpi=240)
    fig.savefig(prefix.with_suffix('.pdf'))
    prefix.with_suffix('.json').write_text(json.dumps(dict(
        task_id=task['task_id'],arm='baseline',instruction=task['instruction'],sample_token=task['sample_token'],
        selected_node=pred['selected_node_id'],gt_target=target_token,camera_file=str(image_path),
        camera_sha256=camera['rgb_sha256'],map_file=prior['path'],lane_tokens=sorted(route),
        planned_distance_m=length(plan),actual_distance_m=length(reference),command_speed_mps=pred['command_speed_mps'],
        horizon_s=t_end,min_audited_gap_m=low,max_audited_gap_m=high,joint_success=True,
        planned_states=past,reference_states=witness['reference_states']), ensure_ascii=False,indent=2)+'\n')
    print(prefix)


if __name__=='__main__':
    main()

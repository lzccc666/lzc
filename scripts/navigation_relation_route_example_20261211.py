"""Draw original image, annotated identities and real replay paths."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon as Patch
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box

from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from scripts.navigation_relation_route_ego20_compare_20261211 import QUALIFIED
from scripts.navigation_relation_route_eligible_20261211 import BATCH, REFERENCE
from scripts.navigation_relation_route_retrieval_pilot_20261211 import annotations
from scripts.vehicle_center_navigation_20261208 import OFFSETS, TASKS, VALIDATION, jsonl, load_frames, read_json, sha
from scripts.vehicle_center_selected99_20261208 import DATA, rows

TASK_ID='legacy1115:scene-0047:12:3'
C={'target':'#007e78','anchor':'#db7a19','second':'#7161b2','with':'#0079a9','without':'#b24834','gt':'#28343b','ego':'#243946'}


def transform(array, ego, forward):
    xy=np.asarray(array)-ego
    return np.column_stack([xy@np.array([forward[1],-forward[0]]),xy@forward])


def paths_for(task, ref, backup):
    objects={}
    for r in read_json(REFERENCE/'certified_reachable_tasks_frozen.json'):
        if r['task_id']==TASK_ID:
            objects=r
            break
    with gzip.open(REFERENCE/'oracle_reference_by_target.jsonl.gz','rt',encoding='utf-8') as stream:
        gt=next(row for row in map(json.loads,stream) if row['scene']==task['scene'] and row['sample_token']==task['sample_token']
                and row['instance_token']==ref['target'])
    assert gt['correct_clear_near_route'] and gt['terminal_2_to_8_m'] and gt['body_clear'] and gt['control_valid']
    arms=backup['arms']['strict']
    with_edges,without_edges=arms['with_edges'],arms['without_edges']
    assert with_edges['correct_clear_near_route'] and with_edges['retrieval_identity']==ref['target']
    assert not without_edges['correct_clear_near_route'] and without_edges['retrieval_identity']==ref['anchor']
    return [('gt',gt),('with',with_edges),('without',without_edges)]


def main():
    task=next(t for t in read_json(QUALIFIED/'qualified_tasks_frozen.json') if t['task_id']==TASK_ID)
    scene,sample=task['scene'],task['sample_token']
    with gzip.open(BATCH/'by_task.jsonl.gz','rt',encoding='utf-8') as stream:
        backup=next(b for b in map(json.loads,stream) if b['task_id']==TASK_ID)
    other=backup['arms']['strict']['without_edges']['retrieval_identity']
    ref=next(p for p in task['pairs'] if p['anchor']==other)
    alternate=next(p for p in task['pairs'] if p['anchor']!=other)
    trajectories=paths_for(task,ref,backup)
    meta=next(t for t in jsonl(TASKS/'method_tasks.jsonl') if t['task_id']==TASK_ID)
    index={r['scene']:r for r in read_json(OFFSETS/'protocol.json')['scene_inputs']}
    frame=next(load_frames([meta],index))
    camera=frame['views']['CAM_FRONT']
    src_scene=next(s for s in read_json(DATA/'manifest.json')['scenes'] if s['scene']==scene)
    req=next(rows(Path(src_scene['request'])))
    img_name=req['sensors'][camera['camera_token']]['filename']
    raw=DATA.parents[1]/'raw/nuscenes_selected99_single8_local_v1'
    image_path=next(p for p in sorted(raw.glob(f'archive*/{img_name}')) if sha(p)==camera['rgb_sha256'])
    source=next(p for p in read_json(BATCH/'pose_and_frame_provenance.json') if p['scene']==scene and p['sample_token']==sample)
    ego=np.asarray(source['rear_axle_pose'])[:2,3]
    forward=np.asarray(source['rear_axle_pose'])[:2,0]
    forward=forward/np.linalg.norm(forward)
    poses=np.asarray(camera['camera_pose'])
    intrinsic=np.asarray(camera['intrinsic'])
    gt_objects=annotations({sample})[sample]
    gt_ids={o['instance_token']:o for o in gt_objects}
    markers=[('target','A',ref['target']),('anchor','B',ref['anchor']),('second','C',alternate['anchor'])]
    assert all(what in gt_ids for _,_,what in markers)
    image=Image.open(image_path)
    prior=load_reference_prior(source['map_location'])
    fig=plt.figure(figsize=(12.2,5.7),facecolor='white')
    gs=fig.add_gridspec(1,2,width_ratios=[1.4,1],left=.035,right=.975,bottom=.20,top=.88,wspace=.17)
    ax_img,ax=fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1])
    plt.rcParams['font.family']='Noto Sans CJK SC'
    fig.text(.035,.952,'关系边如何改变目标选择',fontsize=15,weight='bold',color='#132c39')
    fig.text(.035,.895,'nuScenes  scene-0047  第 12 帧  |  指令：去行人前方停着的行人旁边',fontsize=10.5,color='#394853')
    ax_img.imshow(image)
    pix={}
    for color,label,token in markers:
        xyz=np.asarray(gt_ids[token]['translation'])
        uv=intrinsic@(poses[:3,:3].T@(xyz-poses[:3,3])); uv=uv[:2]/uv[2]
        assert np.all((uv>=0)&(uv<np.array(image.size)))
        pix[label]=uv.tolist()
        ax_img.scatter(*uv,s=25,color=C[color],zorder=9,edgecolor='white',linewidth=1)
        offset={'A':(-32,-43),'B':(-54,24),'C':(26,28)}[label]
        ax_img.annotate(label,uv,xytext=offset,textcoords='offset points',ha='center',va='center',fontsize=12,weight='bold',
                       color='white',bbox=dict(boxstyle='circle,pad=.22',fc=C[color],ec='white',linewidth=1.2),
                       arrowprops=dict(arrowstyle='-',color='white',lw=1.,shrinkA=2,shrinkB=5))
    ax_img.set_xlim(0,image.size[0]-1);ax_img.set_ylim(image.size[1]-1,0);ax_img.set_axis_off()
    ax_img.text(0,-.055,'(a) 前视相机原始帧  ·  标记来自官方标注中心',transform=ax_img.transAxes,fontsize=9,color='#394853')
    win=box(*(ego-28),*(ego+28))
    road=prior['drivable'].intersection(win)

    def draw_polygon(geom, fc, ec, alpha,width=.45,z=1):
        if geom.is_empty:return
        if geom.geom_type=='Polygon':
            ax.add_patch(Patch(transform(geom.exterior.coords,ego,forward),closed=True,fc=fc,ec=ec,alpha=alpha,lw=width,zorder=z))
            for interior in geom.interiors:
                ax.add_patch(Patch(transform(interior.coords,ego,forward),closed=True,fc='white',ec=ec,alpha=1,lw=width,zorder=z))
        elif hasattr(geom,'geoms'):
            for part in geom.geoms:draw_polygon(part,fc,ec,alpha,width,z)

    draw_polygon(road,'#e6eced','#aab7bb',1.,.55,1)
    for lane in prior['lanes']:
        lane_poly=Polygon(lane['polygon'])
        if lane_poly.intersects(win):
            draw_polygon(lane_poly.intersection(win),'none','#a9bac1',.62,.48,2)
    for obj in gt_objects:
        poly=object_polygon(obj)
        if poly.intersects(win):
            draw_polygon(poly,'#8997a1','#667982',.21,.5,3)
    ax.add_patch(Circle((0,0),20,facecolor='none',edgecolor='#858d98',lw=1.0,ls=(0,(3,3)),zorder=3))
    ax.text(-7.5,18.5,'自车 20 m',color='#68737c',fontsize=8.4,rotation=25,ha='center',zorder=6,
            path_effects=[pe.withStroke(linewidth=2.5,foreground='white')])
    ax.add_patch(FancyArrowPatch((0,-.15),(0,1.35),arrowstyle='-|>',mutation_scale=14,lw=1.45,color=C['ego'],zorder=7))
    ax.scatter(0,0,s=26,marker='s',color=C['ego'],zorder=8)
    ax.annotate('自车后轴',(0,0),xytext=(-10,-8),textcoords='offset points',ha='right',fontsize=8.1,color=C['ego'],zorder=7)

    for label, trajectory in trajectories:
        states=[r['state'] for r in trajectory['predicted_rows']]
        path=transform([(r['x'],r['y']) for r in states],ego,forward)
        if label=='gt':
            ax.plot(*path.T,color=C[label],lw=4.5,alpha=.23,zorder=5)
            ax.plot(*path.T,color=C[label],lw=1.35,ls=(0,(2,2)),zorder=7)
        elif label=='with':
            ax.plot(*path.T,color=C[label],lw=2.7,zorder=6)
            ax.scatter(*path[-1],color='white',edgecolors=C[label],s=59,linewidths=1.4,zorder=10)
        else:
            ax.plot(*path.T,color=C[label],lw=1.7,ls=(0,(5,2)),zorder=8)
            ax.scatter(*path[-1],color=C[label],s=25,marker='x',linewidths=1.4,zorder=11)
    A=transform([ref['target_center'][:2]],ego,forward)[0]
    B=transform([ref['anchor_center'][:2]],ego,forward)[0]
    ax.plot([A[0],B[0]],[A[1],B[1]],color='#6e7178',ls=(0,(2,2)),lw=.85,zorder=5)
    for color,label,token in markers:
        obj=gt_ids[token]
        poly=object_polygon(obj)
        xy=transform([obj['translation'][:2]],ego,forward)[0]
        draw_polygon(poly,C[color],C[color],.6,.65,9)
        ax.scatter(*xy,s=16,color=C[color],edgecolor='white',linewidth=.4,zorder=10)
        offset={'A':(-12,10),'B':(17,2),'C':(32,-8)}[label]
        ax.annotate(label,xy,xytext=offset,textcoords='offset points',ha='center',va='center',
                   fontsize=9,weight='bold',color=C[color],zorder=11,
                   arrowprops=dict(arrowstyle='-',color=C[color],lw=.7,shrinkA=0,shrinkB=1),
                   path_effects=[pe.withStroke(linewidth=2,foreground='white')])
    ax.set_aspect('equal',adjustable='box')
    ax.set(xlim=(-9.5,8.2),ylim=(-1.7,21.8),xlabel='横向位置（m）',ylabel='沿自车前向位置（m）')
    ax.set_xticks([-8,-4,0,4,8]);ax.set_yticks([0,4,8,12,16,20])
    ax.tick_params(labelsize=8,length=2,color='#77838b')
    ax.grid(color='#8fa0aa',alpha=.15,ls=':',zorder=0)
    for spine in ax.spines.values():spine.set_color('#aeb9bf')
    ax.text(0,-.145,'(b) 同帧俯视  ·  轨迹在重叠处用线型区分',transform=ax.transAxes,fontsize=8.8,color='#394853')
    fig.legend(handles=[
        Line2D([0],[0],marker='o',color='none',label='A  正确目标',markerfacecolor=C['target'],markeredgecolor='none',markersize=6),
        Line2D([0],[0],marker='o',color='none',label='B / C  参照行人（无边组误选 B）',markerfacecolor=C['anchor'],markeredgecolor='none',markersize=6),
        Line2D([0],[0],color=C['gt'],ls=':',label='GT 参考轨迹'),
        Line2D([0],[0],color=C['with'],lw=2.4,label='有边组  14.15 m'),
        Line2D([0],[0],color=C['without'],ls='--',label='无边组  13.15 m'),
    ],loc='lower left',bbox_to_anchor=(.035,.085),ncol=5,frameon=False,labelspacing=.8,fontsize=8.2,handletextpad=.62,columnspacing=1.35)
    fig.text(.035,.053,'目标距自车 19.49 m。目标距参照 B、C 分别为 2.18 m、2.63 m。',fontsize=8.5,color='#394853')
    out=VALIDATION/'navigation_relation_route_ego20_camera_compare_20261211_v1'
    filename=out/'scene0047_frame12_relation_paths.png'
    fig.savefig(filename,dpi=260)
    plt.close(fig)
    (out/'scene0047_frame12_relation_paths.provenance.json').write_text(json.dumps(dict(
        task_id=TASK_ID,source_image=str(image_path),source_image_sha256=sha(image_path),printed_eligible_pairs=task['pairs'],
        source_route_files=dict(ground_truth=str(REFERENCE/'oracle_reference_by_target.jsonl.gz'),predictions=str(BATCH/'by_task.jsonl.gz')),
        path_summary={a:dict(path_m=c['path_length_m'],joint_correct=c['correct_clear_near_route']) for a,c in trajectories},
        painted_image_marker_pixels=pix),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(filename)


if __name__=='__main__':
    main()

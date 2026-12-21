"""Render verified candidate geometry and recorded poses of the ego and references."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
from shapely import affinity
from shapely.geometry import box

from conceptgraph.completion.navbench_stage1_20261124 import sha
from conceptgraph.completion.navsemantic_tasks_20261124 import META
from conceptgraph.completion.reference_regions import object_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from scripts.parking_candidate_batch_20261211 import SOURCE_DATA, load, map_model, request
from scripts.plot_follow_lane_case_20261211 import project_box
from scripts.plot_navigation_full_scene_nodes_20261211 import (
    BLUE, NAVY, ORANGE, limits, native_graph_ids, selected_styles, source_frames,
)


def evidence(case, frames):
    tokens={r['sample_token'] for r in frames}
    lidar={r['sample_token']:r for r in iter_records(META/'sample_data.json')
           if r['sample_token'] in tokens and '/LIDAR_TOP/' in r['filename'] and r['is_key_frame']
           and abs(r['timestamp']/1e6-case['issue_time_s'])<=3.05}
    ids={r['ego_pose_token'] for r in lidar.values()}
    poses={r['token']:r['translation'][:2] for r in iter_records(META/'ego_pose.json') if r['token'] in ids}
    ego=[]; objects={r['official_instance']:[] for r in case['references']}
    stamps={sample:r['timestamp']/1e6-case['issue_time_s'] for sample,r in lidar.items()}
    for sample,r in sorted(lidar.items(),key=lambda p:p[1]['timestamp']):
        ego.append([stamps[sample],*poses[r['ego_pose_token']]])
    for r in iter_records(META/'sample_annotation.json'):
        if r['instance_token'] in objects and r['sample_token'] in stamps:
            objects[r['instance_token']].append([stamps[r['sample_token']],*r['translation'][:2]])
    frame=next(r for r in frames if r['sample_token']==case['sample_token'])
    return frame,ego,{k:sorted(v) for k,v in objects.items()}


def write_json(path, value):
    part=path.with_suffix('.json.tmp')
    part.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    part.replace(path)


def current_nodes(frame):
    graph=frame['methods']['S2_6']
    raw_keys={r['key'] for r in graph['raw_observations']
              if r['scene']==frame['scene'] and r['frame_idx']==frame['frame_idx']
              and r['current_points']>0}
    measured={str(n['node_id']) for n in graph['nodes']
              if raw_keys.intersection(n['measurement']['observation_keys'])}
    return [n for n in native_graph_ids(graph) if n[0] in measured]


def camera_evidence(case, frame):
    manifest=next(row for row in load(SOURCE_DATA/'manifest.json')['scenes'] if row['scene']==case['scene'])
    req=request(manifest); raw=SOURCE_DATA.parents[1]/'raw/nuscenes_selected99_single8_local_v1'
    options=[]
    for name,view in frame['views'].items():
        width,height=view['width'],view['height']; boxes=[]
        for i,ref in enumerate(case['references']):
            try:
                lo,hi=project_box(ref['official_annotation'],view)
            except AssertionError:
                continue
            extent=np.maximum(np.minimum(hi,(width,height))-np.maximum(lo,(0,0)),0.)
            if np.min(extent)>7. and np.prod(extent)>.55*np.prod(hi-lo):
                boxes.append((i,np.maximum(lo,0.),extent))
        options.append(((len(boxes),name=='CAM_FRONT',sum(np.prod(w) for _,_,w in boxes)),name,view,boxes))
    _,name,view,boxes=max(options,key=lambda o:o[0]); token=view['camera_token']
    assert req['groups'][frame['frame_idx']]['views'][name]['camera']==token
    image=next(p for p in sorted(raw.glob(f'archive*/{req["sensors"][token]["filename"]}')) if sha(p)==view['rgb_sha256'])
    return name,image,boxes


def draw(case, path, figures_only=False):
    scene=case['scene']; origin=np.array([case['start']['x'],case['start']['y']]); yaw=case['start']['yaw_rad']; c,s=math.cos(yaw),math.sin(yaw)
    rotation=np.array([[s,c],[-c,s]])
    def local(points): return (np.asarray(points)-origin)@rotation
    src,frames=source_frames(scene)
    if figures_only:
        provenance=json.loads(path.with_suffix('.json').read_text())
        assert provenance['task_id']==case['task_id'] and provenance['curve']==case['segments']
        assert Path(provenance['source_frame']).resolve()==src.resolve()
        frame=next(r for r in frames if r['sample_token']==case['sample_token'])
        ego=provenance['recorded_rear_axle']
    else:
        frame,ego,objects=evidence(case,frames)
    channel,camera,camera_boxes=camera_evidence(case,frame)
    all_nodes=native_graph_ids(frame['methods']['S2_6'])
    if figures_only:
        assert [str(n[0]) for n in provenance['native_graph_nodes']]==[n[0] for n in all_nodes]
    nodes=current_nodes(frame); styles=selected_styles({cat for _,cat,_ in nodes})
    positions=np.array([n[2][:2] for n in nodes]).reshape(-1,2); nxy=local(positions)
    routes=[(seg['gear'],local(np.asarray(seg['poses'])[:,:2])) for seg in case['segments']]
    refs=case['references']; refxy=local([r['official_center'] for r in refs]); predxy=local([r['predicted_center'] for r in refs])
    ego_arr=np.asarray([row for row in ego if row[0]<=0.],dtype=float).reshape(-1,3)
    vehicle=VehicleState(**case['start']); end=VehicleState(*case['segments'][-1]['poses'][-1])
    outline0=local(footprint_polygon(vehicle).exterior.coords); outline1=local(footprint_polygon(end).exterior.coords)
    route_xy=np.concatenate([coords for _,coords in routes]); nears=np.vstack([route_xy,refxy,predxy,outline0,outline1])
    if len(ego_arr): nears=np.vstack((nears,local(ego_arr[:,1:])))
    model=map_model(case['map_location'])
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(12,8.6),facecolor='white')
    gs=fig.add_gridspec(2,2,height_ratios=(1.,1.5),left=.08,right=.965,top=.88,bottom=.18,hspace=.32,wspace=.25)
    image_ax=fig.add_subplot(gs[0,0]); note=fig.add_subplot(gs[0,1]); a=fig.add_subplot(gs[1,0]); b=fig.add_subplot(gs[1,1])
    fig.text(.08,.95,case['instruction'].removesuffix('。'),fontsize=18,color=NAVY,weight='bold')
    fig.text(.08,.915,f'nuScenes · {scene} · 第 {case["frame_idx"]} 帧',fontsize=10,color=NAVY)
    image_ax.imshow(Image.open(camera)); image_ax.axis('off'); image_ax.set_title(f'（a）实拍相机 · {channel}',loc='left',fontsize=10)
    for i,base,extent in camera_boxes:
        image_ax.add_patch(Rectangle(base,*extent,fill=False,ec='#ffb45e',lw=.85))
        image_ax.annotate(f'{i+1}',base,ha='left',va='top',color='white',fontsize=7,
                          bbox=dict(facecolor='#6d401e',edgecolor='none',alpha=.85,pad=1.2))
    note.axis('off')
    note.text(.04,.74,f'{case["length_m"]:.2f} m',fontsize=28,color=BLUE,weight='bold')
    note.text(.04,.49,'静态整车扫掠通过 · 停车位置待人工审核',fontsize=11,color=NAVY)
    note.text(.04,.29,f'{len(nodes)} 个当帧观测节点 · {len(styles)} 类',fontsize=10,color=NAVY)
    if not case.get('uses_current_s2_6',True):
        note.text(.04,.13,'官方车辆框辅助选点',fontsize=9,color='#516471')
    elif case.get('audit_selected_from_predicted_alternatives'):
        note.text(.04,.13,'预测图候选集 · 真值二次筛查',fontsize=9,color='#516471')
    bounds=[limits(np.vstack([nxy,nears]),6.),limits(nears,3.,minimum=(15.,20.))]
    ego_color='#486d63'; ref_color='#a45a27'; plan_rev='#6455a8'
    for ax,(lo,hi),title,zoom in zip((a,b),bounds,('（b）规划帧场景图','（c）终点和轨迹局部'),(False,True)):
        window=affinity.translate(affinity.rotate(box(*lo,*hi),yaw-math.pi/2,origin=(0,0),use_radians=True),*origin)
        for idx in model.lane_tree.query(window,predicate='intersects'):
            line=model.centerlines[idx]; ax.plot(*local(line.coords).T,color='#a9b8bf',lw=.78,zorder=1)
            for station in np.arange(5.,line.length-1.,11.):
                p=line.interpolate(station); q=line.interpolate(station+1.)
                if window.covers(p):
                    xy=local([p.coords[0],q.coords[0]]); ax.annotate('',xy=xy[1],xytext=xy[0],arrowprops=dict(arrowstyle='-|>',color='#9daeb5',lw=.6),zorder=1)
        for idx in model.walk_tree.query(window,predicate='intersects'):
            poly=model.walks[idx]
            parts=[poly] if poly.geom_type=='Polygon' else [p for p in poly.geoms if p.geom_type=='Polygon'] if hasattr(poly,'geoms') else []
            for px in parts:
                edge=local(px.exterior.coords); ax.plot(*edge.T,color='#ceb697',lw=.75,zorder=2)
        for cat,(marker,color,_) in styles.items():
            group=nxy[[n[1]==cat for n in nodes]]
            ax.scatter(*group.T,s=15 if zoom else 21,marker=marker,color=color,alpha=.56 if zoom else .8,zorder=3)
        for gear,coords in routes:
            ax.plot(*coords.T,lw=4.5,color='white',zorder=5)
            ax.plot(*coords.T,lw=2.5,color=BLUE if gear>0 else plan_rev,zorder=6)
            j=max(1,round(len(coords)*.5)); k=min(len(coords)-1,j+max(2,round(len(coords)/16)))
            ax.annotate('',xy=coords[k],xytext=coords[j],arrowprops={'arrowstyle':'-|>','color':BLUE if gear>0 else plan_rev,'mutation_scale':13},zorder=7)
        ax.plot(*outline0.T,color=NAVY,lw=2.,zorder=9)
        ax.plot(*outline1.T,color=ORANGE,lw=2.,zorder=9)
        ax.scatter(0.,0.,s=38,marker='o',color=NAVY,edgecolor='white',linewidth=.6,zorder=10)
        ax.scatter(*route_xy[-1],s=38,marker='D',color=ORANGE,edgecolor='white',linewidth=.6,zorder=10)
        if zoom:
            ax.annotate('自车 t=0',(0,0),xytext=(-10,-11),textcoords='offset points',ha='right',va='top',color=NAVY,fontsize=8,zorder=11)
            ax.annotate('停车终点',route_xy[-1],xytext=(8,-14),textcoords='offset points',color=ORANGE,fontsize=8,zorder=11,
                        arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.5))
            p=local(ego_arr[:,1:]); ax.plot(*p.T,color=ego_color,lw=1.6,ls=':',zorder=4)
            if len(p): ax.scatter(*p.T,s=12,marker='.',color=ego_color,zorder=5)
            for i,ref in enumerate(refs):
                outline=local(object_polygon(ref['official_annotation']).exterior.coords); ax.plot(*outline.T,color=ref_color,lw=1.25,zorder=8)
                ax.annotate(f'{i+1}',refxy[i],xytext=(-6 if i==0 else 6,8),textcoords='offset points',color='white',fontsize=7,zorder=11,
                            ha='center',bbox=dict(facecolor=ref_color,edgecolor='none',pad=1.8))
        if case.get('native_object_edge') and all(str(ref['node_id']) in {n[0] for n in nodes} for ref in refs):
            ax.plot(*predxy.T,ls='--',lw=1.1,color='#795775',zorder=5)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='横向位移 / m')
        if not zoom: ax.set_ylabel('纵向位移 / m')
        ax.set_title(title,loc='left',fontsize=10,color=NAVY)
        ax.tick_params(labelsize=8); ax.grid(alpha=.14,zorder=0)
        for spine in ax.spines.values(): spine.set_color('#aab9c1')
        trans=ax.get_xaxis_transform(); rx=hi[0]-5.5; level=1.12
        ax.plot([rx,rx+5],[level,level],transform=trans,clip_on=False,color=NAVY,lw=1.2)
        for v in [rx,rx+5]: ax.plot([v,v],[level-.009,level+.009],transform=trans,clip_on=False,color=NAVY,lw=1.2)
        ax.text(rx+2.5,level+.013,'5 m',transform=trans,ha='center',va='bottom',fontsize=7,color=NAVY,clip_on=False)
    handles=[Line2D([],[],lw=2,color=BLUE,label='规划前行'),Line2D([],[],lw=2,color=plan_rev,label='规划倒车')] if case['contains_reverse'] else [Line2D([],[],lw=2,color=BLUE,label='规划轨迹')]
    handles.extend([Line2D([],[],lw=.8,color='#a9b8bf',label='有向车道中心线'),Line2D([],[],lw=.8,color='#ceb697',label='人行区域边缘'),
        Line2D([],[],color=ego_color,ls=':',label='自车历史位置'),
        Line2D([],[],color=ref_color,lw=1.25,label='当帧参照物轮廓')])
    if case.get('native_object_edge') and all(str(ref['node_id']) in {n[0] for n in nodes} for ref in refs):
        handles.append(Line2D([],[],color='#795775',ls='--',label='当帧对象关系边'))
    handles.extend(Line2D([],[],lw=0,marker=m,color=c,label=label) for m,c,label in styles.values())
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.035),ncol=min(6,len(handles)),frameon=False,fontsize=8)
    # Stage both formats before replacing either existing render. Source and
    # provenance remain immutable on a presentation-only redraw.
    with tempfile.TemporaryDirectory(prefix='.parking_fig_',dir=path.parent) as stage:
        png=Path(stage)/path.name; pdf=png.with_suffix('.pdf')
        fig.savefig(png,dpi=205,facecolor='white'); fig.savefig(pdf,facecolor='white'); plt.close(fig)
        png.replace(path); pdf.replace(path.with_suffix('.pdf'))
    if not figures_only:
        write_json(path.with_suffix('.json'),dict(task_id=case['task_id'],source_frame=str(src),camera_path=str(camera),
        camera_channel=channel,image_camera_sha256=sha(camera),projected_reference_indices=[i+1 for i,_,_ in camera_boxes],
        native_graph_node_count=len(all_nodes),native_graph_nodes=all_nodes,
        reference_nodes=refs, recorded_rear_axle=ego, official_reference_history=objects,
        curve=case['segments'],audit=case['official_relation_audit'],input_source=case.get('input_source')))
    return len(all_nodes),len(nodes)


def render(job):
    case,path,figures_only=job
    total,shown=draw(case,path,figures_only)
    return {'task_id':case['task_id'],'image':str(path),'type':case['task_type']},total,shown


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path); cli.add_argument('--per-type',type=int,default=1); cli.add_argument('--workers',type=int,default=1)
    cli.add_argument('--task-id'); cli.add_argument('--figures-only',action='store_true')
    args=cli.parse_args(); by_kind=defaultdict(list)
    for line in (args.run/'pending_cases.jsonl').read_text().splitlines():
        case=json.loads(line)
        if args.task_id is None or case['task_id']==args.task_id:
            by_kind[case['task_type']].append(case)
    jobs=[]; previews=[]
    for kind,rows in by_kind.items():
        for case in sorted(rows,key=lambda c:(c.get('official_geometry_assisted',False),c['contains_reverse'],abs(c['length_m']-12),c['task_id']))[:args.per_type]:
            path=args.run/f'{kind}_{case["scene"]}_{case["frame_idx"]:02d}.png'
            jobs.append((case,path,args.figures_only))
    if not jobs:
        cli.error('no matching cases')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item,total,shown in pool.map(render,jobs):
            previews.append(item); print(item['image'],f'{total}->{shown} nodes',flush=True)
            if not args.figures_only:
                write_json(args.run/'previews.json',previews)


if __name__=='__main__':
    main()

"""Plot native S2_6 current-frame graph nodes beside the finalized navigation path."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from PIL import Image
import numpy as np
from shapely.geometry import LineString, box
from shapely import affinity

from conceptgraph.completion.navsemantic_tasks_20261124 import META, transform
from conceptgraph.completion.navbench_stage1_20261124 import rows
from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from conceptgraph.nuscenes.expansion_benchmark import iter_records
from scripts.plot_follow_lane_case_20261211 import project_box
from scripts.run_follow_graph_20261211 import SOURCE_RUN, SOURCE_DATA, compressed_rows, load, request


CLASSES = {
    'car':('o','#345c87','小汽车'), 'truck':('s','#814954','卡车'), 'bus':('D','#814954','公交车'),
    'motorcycle':('v','#625289','摩托车'), 'bicycle':('^','#625289','自行车'), 'pedestrian':('x','#8c603b','行人'),
    'traffic cone':('1','#88734d','交通锥'), 'barrier':('P','#5c6864','隔离设施'),
    'traffic light':('p','#416b60','信号灯'), 'traffic sign':('+','#416b60','交通标志'),
    'construction vehicle':('h','#814954','工程车'), 'trailer':('H','#814954','拖挂车'),
}
MISC = [('o','#5f6f77'),('X','#5f6f77'),('*','#5f6f77'),('2','#5f6f77'),('3','#5f6f77'),
        ('4','#5f6f77'),('d','#5f6f77'),('p','#5f6f77'),('<','#5f6f77'),('>','#5f6f77'),
        ('+','#5f6f77'),('|','#5f6f77')]
BLUE='#086eab'
ORANGE='#be601e'
TEAL='#367d67'
NAVY='#16334d'


def native_graph_ids(payload):
    entries = [(str(n['node_id']),n['category'],n['center_world_m']) for n in payload['nodes']]
    # The scene's registry also retains ids for earlier nodes no longer output.
    registry = set(map(str,payload['relation_node_registry'].values()))
    assert all(node_id in registry for node_id,_,_ in entries)
    return entries


def section(start_time, timestamps, xy, duration=3.):
    mask=np.abs(np.asarray(timestamps)-start_time)<=duration+1e-8
    return np.asarray(timestamps)[mask], np.asarray(xy)[mask]


def coords(states):
    return np.array([[r['x'],r['y']] for r in states],dtype=float)


def choose_follow(run):
    summaries=load(run/'summary.json')['metrics']
    arm=next(iter(summaries)) if len(summaries)==1 else 'baseline'
    successes=[r for r in rows(run/'success_cases.jsonl') if r['arm']==arm]
    indexed={r['task_id']:r for r in rows(run/arm/'predictions.jsonl')}
    selectable=[s for s in successes if s.get('kinematic_passed') is True]
    qualified = max(selectable, key=lambda r: length(coords(indexed[r['task_id']]['predicted_states'])))
    witness=load(Path(qualified['witness']))
    inputs = next(r for r in rows(run/arm/'audit_replay_inputs/method_inputs.jsonl')
                  if r['task_id']==qualified['task_id'])
    prediction = next(r for r in rows(run/arm/'predictions.jsonl') if r['task_id']==qualified['task_id'])
    linked=next(d for d in rows(run/'identity_diagnostics.jsonl') if d['task_id']==qualified['task_id'])
    assert linked['selected'][arm]['node']==prediction['selected_node_id']
    assert prediction['kinematic_audit']['passed']
    return dict(task=inputs, states=prediction['predicted_states'], lane_tokens=prediction['selected_lane_tokens'],
                prediction=prediction,witness=witness, source_result=str(run/'success_cases.jsonl'),
                audited=True, kind='follow', target=witness['initial_official_annotation'])


def choose_turn(run, task_id, mode='turn'):
    source = run if run.is_file() else run/'successful_trajectories.jsonl'
    records = [load(source)] if source.suffix=='.json' else rows(source)
    actions = ('keep_lane_forward',) if mode == 'forward' else ('turn_right','turn_left')
    candidates=[r for r in records if r['task_type'] in actions and r.get('final_audit',{}).get('passed')]
    if task_id: candidates=[r for r in candidates if r['task_id']==task_id]
    row = max(candidates, key=lambda r:length(coords(r.get('smooth_states') or r['states'])))
    states = row.get('smooth_states') or row['states']
    return dict(task=row, states=states, lane_tokens=row['goal']['lane_tokens'],
                witness=None, prediction=None, source_result=str(source),
                audited=bool(row['final_audit']['passed']),kind=mode,target=None)


def length(xy):
    return float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())


def source_frames(scene):
    directory=SOURCE_RUN/scene
    path=next(p for p in (directory/'frames.jsonl.xz',directory/'frames.jsonl.gz') if p.is_file())
    return path,list(compressed_rows(path))


def limits(coords, margin, minimum=(22.,18.)):
    middle=(coords.max(axis=0)+coords.min(axis=0))/2
    half_span=np.maximum(np.ptp(coords,axis=0)/2+margin,np.asarray(minimum)/2)
    return middle-half_span,middle+half_span


def view_image_data(scene, frame):
    manifest=next(row for row in load(SOURCE_DATA/'manifest.json')['scenes'] if row['scene']==scene)
    req=request(manifest)
    view=frame['views']['CAM_FRONT']
    token=view['camera_token']
    assert req['groups'][frame['frame_idx']]['views']['CAM_FRONT']['camera']==token
    sensor=req['sensors'][token]
    raw=SOURCE_DATA.parents[1]/'raw/nuscenes_selected99_single8_local_v1'
    image=next(p for p in sorted(raw.glob(f'archive*/{sensor["filename"]}'))
               if sha256(p.read_bytes()).hexdigest()==view['rgb_sha256'])
    return view,image


def recorded_forward_odometry(frames, issue_time):
    samples = {f['sample_token'] for f in frames}
    anchors = [r for r in iter_records(META/'sample_data.json')
               if r['sample_token'] in samples and r['is_key_frame'] and '/LIDAR_TOP/' in r['filename']
               and abs(r['timestamp']/1e6-issue_time) <= 3.+1e-8]
    tokens = {a['ego_pose_token'] for a in anchors}
    poses = {r['token']:r['translation'][:2] for r in iter_records(META/'ego_pose.json') if r['token'] in tokens}
    records = [{'relative_time_s':a['timestamp']/1e6-issue_time, 'rear_axle_xy':poses[a['ego_pose_token']]}
               for a in sorted(anchors,key=lambda row:row['timestamp'])]
    assert sum(abs(r['relative_time_s'])<1e-8 for r in records)==1
    return records


def selected_styles(categories):
    styles={}
    for category in sorted(categories):
        if category in CLASSES: styles[category]=CLASSES[category]
        else:
            idx=sum(k not in CLASSES for k in styles)
            styles[category]=(*MISC[idx%len(MISC)],category)
    return styles


def draw(case,out):
    task=case['task']
    scene=task['scene']
    index=task.get('frame_idx',task.get('issue_frame_idx'))
    states=case['states']
    render_source,frames=source_frames(scene)
    frame=next(r for r in frames if r['frame_idx']==index)
    assert frame['sample_token']==task['sample_token'] and frame['GT_in_method'] is False
    payload=frame['methods']['S2_6']
    nodes=native_graph_ids(payload)
    assert len(nodes)==len({n[0] for n in nodes}) and all(p is not None for _,_,p in nodes)
    expected_ids={str(n['node_id']) for n in payload['predictions']}
    assert set(n[0] for n in nodes)==expected_ids
    prior=load_reference_prior(task['map_location'])
    first=states[0]
    origin=np.array([first['x'],first['y']])
    yaw=first['yaw_rad']
    c,s=math.cos(yaw),math.sin(yaw)
    turn=np.array([[c,-s],[s,c]]) if case['kind']=='follow' else np.array([[s,c],[-c,s]])
    local=lambda a:(np.asarray(a)-origin)@turn
    xy=local(coords(states))
    node_xy=local(np.array([p[:2] for _,_,p in nodes])) if nodes else np.empty((0,2))
    view,camera_path=view_image_data(scene,frame)
    categories=Counter(category for _,category,_ in nodes)
    styles=selected_styles(categories)
    route=set(case['lane_tokens'])
    target=case['target']
    witnesses=case['witness']
    last_t=states[-1]['time_s']
    forward_odometry = []
    if target is not None:
        official_path=np.array([next(o['translation'][:2] for o in row['objects']
                if o['instance_token']==target['instance_token']) for row in witnesses['future_official_anchors']])
        stamp=np.array([r['time_s'] for r in witnesses['future_official_anchors']])
        official_path=local(np.r_[official_path[stamp<last_t],
                      [[np.interp(last_t,stamp,official_path[:,i]) for i in (0,1)]]])
        official_ego=local(coords(witnesses['reference_states']))
        pred=case['prediction']
        node_id=pred['selected_node_id']
        source_history={}
        for f in task['prediction_history']:
            for n in f['objects']:
                if n['node_id']==node_id:
                    source_history.setdefault(n['measurement_timestamp_s'],n['center'][:2])
        ts_hist=np.array(sorted(source_history))
        _, hist_positions=section(task['issue_time_s'],ts_hist,np.array([source_history[t] for t in ts_hist]).reshape(-1,2))
        history=local(hist_positions)
        odometry=task['past_rear_axle_odometry']
        _, ego_positions=section(task['issue_time_s'],[o['time_s'] for o in odometry],[o['xy'] for o in odometry])
        ego_hist=local(ego_positions)
        zoom_points=np.vstack([xy,official_path,official_ego,history,ego_hist])
    elif case['kind']=='forward':
        forward_odometry = recorded_forward_odometry(frames, task['issue_time_s'])
        event_xy = next(r['rear_axle_xy'] for r in forward_odometry if abs(r['relative_time_s'])<1e-8)
        assert np.allclose(event_xy,origin,atol=1e-6,rtol=0)
        past = local([r['rear_axle_xy'] for r in forward_odometry if r['relative_time_s']<=1e-8])
        future = local([r['rear_axle_xy'] for r in forward_odometry if r['relative_time_s']>=-1e-8])
        zoom_points=np.vstack([xy,past,future])
    else:
        zoom_points=xy
    graph_bounds=limits(np.vstack([xy,node_xy]),6.)
    route_bounds=limits(zoom_points,4.,minimum=(max(18.,.46*(np.ptp(zoom_points[:,1])+8.)),20.))
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(11,8.2),facecolor='white')
    gs=fig.add_gridspec(2,2,height_ratios=(.84,1.32),left=.07,right=.965,top=.89,bottom=.15,hspace=.35,wspace=.17)
    img=fig.add_subplot(gs[0,0]); note=fig.add_subplot(gs[0,1])
    ax1=fig.add_subplot(gs[1,0]); ax2=fig.add_subplot(gs[1,1])
    actions = dict(follow='同车道前车跟随', forward='沿当前车道直行' if task.get('goal', {}).get(
                   'terminal_policy') == 'current_lane_end_inset' else '沿当前车道前行')
    action = actions.get(case['kind'], '路口左转' if task['task_type']=='turn_left' else '路口右转')
    fig.text(.07,.962,action,
             fontsize=17,weight='bold',color=NAVY)
    fig.text(.07,.924,f'nuScenes · {scene} · 第 {index} 帧  |  {task["instruction"]}',
             fontsize=10.4,color=NAVY)
    img.imshow(Image.open(camera_path))
    img.set_title('（a）前视相机',fontsize=10,loc='left',color=NAVY)
    if target is not None:
        a,b=project_box(target,view)
        img.add_patch(Rectangle(a,*(b-a),fill=False,ec='#ffc073',lw=1.6))
    img.axis('off'); note.axis('off')
    audit_status='联合审计通过' if case['audited'] else '审计未通过'
    note.text(.03,.74,f'{length(xy):.2f} m',fontsize=26,color=BLUE,weight='bold')
    note.text(.03,.52,f'最终规划 · {last_t:.1f} s · {audit_status}',fontsize=10.5,color=NAVY)
    note.text(.03,.33,f'S2_6 场景图 · {len(nodes)} 个预测节点 · {len(categories)} 类',fontsize=10,color=NAVY)
    note.text(.03,.17,'两张俯视图均按实际比例绘制',fontsize=9.1,color='#516471')
    plotted = []
    for ax,(lo,hi),title in zip((ax1,ax2),(graph_bounds,route_bounds),
                                ('（b）同帧全场景图','（c）规划轨迹局部')):
        r=box(*lo,*hi)
        angle = yaw if case['kind']=='follow' else yaw-math.pi/2
        window=affinity.translate(affinity.rotate(r,angle,origin=(0,0),use_radians=True),*origin)
        for lane in prior['lanes']:
            line=LineString(np.asarray(lane['centerline'])[:,:2])
            if not line.intersects(window):continue
            selected=lane['token'] in route
            color='#638796' if selected else '#c0cbd2'
            ax.plot(*local(line.coords).T,color=color,ls='--' if selected else '-',
                    lw=1.05 if selected else .47,zorder=1)
            if selected:
                for arclen in np.arange(5.,line.length-1.,9.):
                    a=line.interpolate(arclen)
                    if not window.covers(a):continue
                    b=line.interpolate(arclen+min(1.6,line.length-arclen))
                    ax.annotate('',xy=local(b.coords[0]),xytext=local(a.coords[0]),
                               arrowprops=dict(arrowstyle='-|>',lw=.85,mutation_scale=8,color='#467486'),zorder=2)
        count=0
        for category,(marker,color,label) in styles.items():
            loc=np.array([p for p,entry in zip(node_xy,nodes,strict=True) if entry[1]==category
                               and np.all(p>=lo) and np.all(p<=hi)])
            if not len(loc): continue
            count+=len(loc)
            style = {'color':color} if marker in ('x','+','1','2','3','4','|') else {'facecolors':'none','edgecolors':color}
            ax.scatter(*loc.T,marker=marker,s=17 if ax is ax1 else 22,
                       **style,linewidths=.75,alpha=.85,zorder=3)
        plotted.append(count)
        ax.plot(*xy.T,c='white',lw=3.8,zorder=6)
        ax.plot(*xy.T,c=BLUE,lw=2.05,zorder=7)
        ego=footprint_polygon(VehicleState(**first))
        ego_xy=local(ego.exterior.coords)
        ax.fill(*ego_xy.T,color=BLUE,alpha=.20,zorder=7)
        ax.plot(*ego_xy.T,c=BLUE,lw=1.45,zorder=8)
        ax.scatter(*xy[[0,-1]].T,color=BLUE,edgecolors='white',linewidths=.7,s=34,zorder=9)
        ax.annotate('自车当前位置',xy=xy[0],xytext=(7,7),textcoords='offset points',
                    fontsize=7.8,color=BLUE,weight='bold',zorder=10,
                    bbox=dict(facecolor='white',edgecolor='none',pad=1.3,alpha=.92))
        if ax is ax2:
            ax.annotate('终点',xy=xy[-1],xytext=(7,4),textcoords='offset points',fontsize=7.7,color=BLUE)
            if target is not None:
                ax.plot(*official_ego.T,color=TEAL,ls='--',lw=1.2,zorder=9)
                ax.plot(*official_path.T,color=ORANGE,ls='-.',lw=1.15,zorder=8)
                ax.plot(*history.T,color='#805493',ls=':',lw=1.3,zorder=8)
                if len(history): ax.scatter(*history[[0,-1]].T,color='#805493',s=9,zorder=8)
                ax.plot(*ego_hist.T,color=TEAL,ls=':',lw=1.3,zorder=8)
                box0=object_polygon(target)
                ax.plot(*local(box0.exterior.coords).T,color=ORANGE,lw=1.05,zorder=9)
                ax.scatter(*official_path[[0,-1]].T,color=ORANGE,s=17,zorder=9)
                ax.annotate('前车 0 s',xy=official_path[0],xytext=(-9,-10),ha='right',textcoords='offset points',
                            fontsize=7.7,c=ORANGE)
                ax.annotate(f'前车 {last_t:.0f} s',xy=official_path[-1],xytext=(-2,-11),ha='right',textcoords='offset points',
                            fontsize=7.7,c=ORANGE)
            elif forward_odometry:
                ax.plot(*past.T,color='#805493',ls=':',lw=1.4,zorder=8)
                ax.plot(*future.T,color=TEAL,ls='--',lw=1.15,zorder=8)
                if len(past)>1 and np.linalg.norm(past[0]-xy[0])>1.:
                    ax.scatter(*past[0],color='#805493',s=14,zorder=9)
                    t_first=forward_odometry[0]['relative_time_s']
                    ax.annotate(f'自车 {t_first:.1f} s',xy=past[0],xytext=(6,-9),
                                textcoords='offset points',fontsize=7.8,c='#805493')
        axes=('前向距离（m）','横向距离（m）') if case['kind']=='follow' else ('横向距离（m）','前向距离（m）')
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel=axes[0],ylabel=axes[1])
        ax.set_title(title,fontsize=10,loc='left',color=NAVY,y=1.065)
        # Effective data scale even when panels use different zoom levels.
        bar_end=hi[0]-.025*(hi[0]-lo[0])
        bar_start=bar_end-5.
        bar_transform=blended_transform_factory(ax.transData,ax.transAxes)
        ax.plot([bar_start,bar_end],[1.018,1.018],color=NAVY,lw=1.15,
                transform=bar_transform,clip_on=False)
        ax.text((bar_start+bar_end)/2,1.031,'5 m',fontsize=7.4,ha='center',va='bottom',
                color=NAVY,transform=bar_transform,clip_on=False)
        ax.tick_params(labelsize=7.6,color='#687e8a')
        ax.xaxis.label.set_size(8.2); ax.yaxis.label.set_size(8.2)
        for spine in ax.spines.values(): spine.set_color('#a2b2bd')
    assert plotted[0]==len(nodes)
    handles=[Line2D([],[],ls='',marker=marker,c=color,markersize=4,markerfacecolor='none',
                     label=f'{label}（{categories[c]}）') for c,(marker,color,label) in styles.items()]
    handles.extend([Line2D([],[],c='#638796',ls='--',label='有向车道中心线'),
                    Line2D([],[],c=BLUE,lw=2,label='最终规划轨迹')])
    if target is not None:
        handles.extend([Line2D([],[],c=TEAL,ls='--',label='记录自车轨迹'),
                        Line2D([],[],c=ORANGE,ls='-.',label='标注前车轨迹'),
                        Line2D([],[],c='#805493',ls=':',label='预测前车历史'),
                        Line2D([],[],c=TEAL,ls=':',label='历史自车里程计')])
    if forward_odometry:
        handles.extend([Line2D([],[],c='#805493',ls=':',label='指令前记录自车'),
                        Line2D([],[],c=TEAL,ls='--',label='指令后记录自车')])
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=min(6,len(handles)),
               frameon=False,fontsize=8,columnspacing=1.25)
    fig.savefig(out.with_suffix('.png'),dpi=230)
    fig.savefig(out.with_suffix('.pdf'))
    out.with_suffix('.json').write_text(json.dumps(dict(
        task_id=task['task_id'],instruction=task['instruction'],scene=scene,frame_idx=index,
        sample_token=frame['sample_token'],graph_source=str(render_source),nodes=len(nodes),
        node_categories=categories,nodes_world=[dict(node_id=i,category=c,center=p) for i,c,p in nodes],
        graph_panel_nodes=plotted[0],route_window_nodes=plotted[1], camera=str(camera_path),
        camera_sha256=view['rgb_sha256'],final_states=states,planning_length_m=length(xy),duration_s=last_t,
        source_result=case['source_result'],witness_used_in_visualization=target is not None,
        independently_audited=case['audited'], **({'recorded_ego_odometry':forward_odometry} if forward_odometry else {})),ensure_ascii=False,indent=2)+'\n')
    print(out, len(nodes), length(xy), last_t)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--mode',choices=('follow','turn','forward'),required=True)
    cli.add_argument('--task-id')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    case=choose_follow(args.run) if args.mode=='follow' else choose_turn(args.run,args.task_id,args.mode)
    draw(case,args.out)


if __name__=='__main__': main()

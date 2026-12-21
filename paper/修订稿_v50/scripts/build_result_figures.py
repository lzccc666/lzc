"""Plot archived nuScenes results used in Chapters 3–5."""
from pathlib import Path
import gzip
import json
import lzma
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon as Patch
import numpy as np
from shapely.geometry import box

DRAFT = Path(__file__).resolve().parents[1]
PROJECT = DRAFT.parents[1]
sys.path.insert(0, str(PROJECT))
from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from conceptgraph.scenegraph.vehicle_center import world_points_xy

RUNS = PROJECT / 'outputs/results/nuscenes/validation/iterations'
RANGE = RUNS / 'selected69_range50_20261210_v1/summary.json'
NAV = RUNS / 'vehicle_center_planning_20261208_v1/planning_by_task.jsonl.gz'
TASKS = PROJECT / 'dataset/processed/navstage2_20261124_v2/method_inputs.jsonl'
INFERENCE = RUNS / 'nuscenes_selected99_single8_local_v1'
OFFSETS = RUNS / 'vehicle_center_selected99_20261208_v1/by_frame.jsonl.gz'
FONT = str(Path.home()/'.local/share/fonts/SimSun.ttf')
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family': font_manager.FontProperties(fname=FONT).get_name(), 'font.size': 9.7, 'pdf.fonttype':42,
                     'axes.unicode_minus': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelcolor': '#26343a'})
BLUE, AMBER, INK = '#285976', '#ba6b3a', '#26343a'


def read_rows(path):
    op = {'.gz': gzip.open, '.xz': lzma.open}.get(path.suffix, open)
    with op(path, 'rt') as f:
        yield from map(json.loads, f)


figures = json.loads((DRAFT/'sources/figures.json').read_text())


def save(key, filename, fig, sources, **details):
    path = DRAFT / 'figures' / filename
    v=figures[key]
    assert Path(v['path'])==path and v['source']==list(map(str,sources))
    for k,value in details.items():assert v[k]==value
    fig.savefig(path,dpi=400,facecolor='white')
    fig.savefig(path.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)


def mapping():
    tables = json.loads((DRAFT/'sources/tables.json').read_text())
    fig = plt.figure(figsize=(5.75,2.64))
    axes=[fig.add_axes([.154,.20,.311,.558]),fig.add_axes([.673,.20,.305,.558])]
    for ax, key, title, names in [
        (axes[0], 'nuscenes_front_methods', '（a）前视建图', ['单帧定位','跨帧融合','深度筛选\n跨帧融合']),
        (axes[1], 'nuscenes_multiview_main', '（b）六相机联合视域', ['单相机','三相机','六相机','六相机\n最终输出']),
    ]:
        y = np.arange(len(names))
        for d, shift, color in [('50m', -.18, BLUE), ('20m', .18, AMBER)]:
            vals = [float(r[5]) for r in tables[key]['rows'] if r[0] == d]
            bars = ax.barh(y + shift, vals, height=.31, color=color, label=d.replace('m',' m'))
            ax.bar_label(bars, fmt='%.2f', padding=1.6, fontsize=8.6, color=INK)
        ax.set(yticks=y, yticklabels=names, xlim=(0, 94), xticks=range(0,81,20), xlabel='F1 / %', title=title)
        ax.invert_yaxis()
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0,labelsize=9);ax.tick_params(axis='x',labelsize=8.8);ax.set_title(title,fontsize=10,pad=5)
        ax.grid(axis='x', color='#e9edef', linewidth=.7)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncols=2, frameon=False)

    save('mapping_results','图5.1_nuScenes建图F1对比.png',fig,[RANGE])


def navigation():
    task_id = 'reference:scene-0394-main-16'
    task = next(r for r in read_rows(TASKS) if r['task_id']==task_id)
    row = next(r for r in read_rows(NAV) if r['task_id']==task_id)['arms']['compensated']
    assert row['correct_clear_near_route']
    origin = np.array([row['predicted_rows'][0]['state'][k] for k in ('x','y')])
    track = np.array([[r['state'][k] for k in ('x','y')] for r in row['predicted_rows']])-origin
    target = np.array(row['selected']['center'][:2])-origin
    extent = np.vstack([track, target])
    low = extent.min(axis=0)-4
    high = extent.max(axis=0)+4
    window = box(*(np.r_[low+origin,high+origin]))
    data = load_reference_prior(task['map_location'])
    fig=plt.figure(figsize=(5.75,5.70));ax=fig.add_axes([.152,.102,.48,.87])

    def draw(geometry, color, edge='none', zorder=1):
        geometry = geometry.intersection(window)
        parts = geometry.geoms if hasattr(geometry,'geoms') else [geometry]
        for part in parts:
            if part.geom_type == 'Polygon' and not part.is_empty:
                ax.add_patch(Patch(np.array(part.exterior.coords)-origin,fc=color,ec=edge,lw=.8,zorder=zorder))
                for hole in part.interiors:
                    ax.add_patch(Patch(np.array(hole.coords)-origin,fc='white',ec=edge,lw=.6,zorder=zorder))

    draw(data['drivable'], '#edf0ed', '#bac5bf')
    from shapely.geometry import Polygon
    lanes = {lane['token']:lane for lane in data['lanes']}
    for token in row['selected_lane_tokens']:
        lane=lanes[token]
        draw(Polygon(lane['polygon']), '#dce8e9','#9eb2b5',2)
        center=np.asarray(lane['centerline'])[:,:2]-origin
        ax.plot(*center.T,':',color='#6f9297',linewidth=1.1,zorder=3)
    ax.plot(*track.T,color=BLUE,lw=2.8,label='规划轨迹',zorder=4)
    ax.scatter(*track[0],s=48,color=BLUE,edgecolor='white',label='自车起点',zorder=5)
    ax.scatter(*track[-1],s=54,marker='s',color='#348069',edgecolor='white',label='规划终点',zorder=5)
    evaluation=next(r for r in read_rows(INFERENCE/'evaluation/scene-0394.jsonl.gz') if r['frame_idx']==row['frame_idx'])
    object_row=next(x for x in evaluation['evaluation_only_official'] if x['instance_token']==row['assigned_identity'])
    draw(object_polygon(object_row),'#efd5bf',AMBER,3)
    ax.scatter(*target,s=85,marker='*',color=AMBER,label='识别出的目标车',zorder=6)
    ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),xlabel='相对自车起点的世界 X / m',ylabel='相对自车起点的世界 Y / m',aspect='equal')
    ax.legend(loc='center left',bbox_to_anchor=(1.02,.5),frameon=False,fontsize=10)
    ax.tick_params(labelsize=9)
    save('navigation_route','图4.3_nuScenes导航规划示例.png',fig,[NAV,TASKS,Path(data['path'])],
         scene=row['scene'],frame_idx=row['frame_idx'],task_id=task_id,path_length_m=row['path_length_m'])


def center_example():
    eligible=set(json.loads(RANGE.read_text())['kept_scenes'])
    offer=[]
    for row in read_rows(OFFSETS):
        if row['scene'] not in eligible or not row['offsets']:
            continue
        group=row['ranges']['union6_full']['metrics']['car']['paired']
        if group['corrected_baseline_matches']==1 and group['paired_better']==1:
            delta=group['paired_error_before_m']-group['paired_error_after_m']
            offer.append((delta,row))
    for _, row in sorted(offer,key=lambda item:item[0],reverse=True):
        scene, frame = row['scene'], row['frame']
        evaluation_path=INFERENCE/'evaluation'/f'{scene}.jsonl.gz'
        evaluation=next(x for x in read_rows(evaluation_path) if x['frame_idx']==frame)
        arm=evaluation['result']['union6']['S2_6']
        for match in arm['metrics']['matches']:
            node_id=arm['prediction_node_ids'][match['prediction_index']]
            if node_id in row['offsets']:
                break
        else:
            continue
        frame_path=INFERENCE/scene/'frames.jsonl.xz'
        if not frame_path.exists():
            frame_path=frame_path.with_suffix('.gz')
        inference=next(x for x in read_rows(frame_path) if x['frame_idx']==frame)
        payload=inference['methods']['S2_6']
        node=next(x for x in payload['nodes'] if x['node_id']==node_id)
        truth=evaluation['evaluation_only_official'][match['truth_index']]
        before=np.array(next(p['center'][:2] for p in payload['predictions'] if p['node_id']==node_id))
        gt=np.array(truth['center'][:2])
        after=before+row['offsets'][node_id]
        if not np.isclose(np.linalg.norm(before-gt),match['distance_m']) or np.linalg.norm(before-gt)<=np.linalg.norm(after-gt):
            continue
        obs=next(x for x in payload['raw_observations'] if x['key']==node['measurement']['observation_keys'][-1])
        points=world_points_xy(obs,inference['views'][obs['source_key'][0]])-gt
        vehicle=np.asarray(object_polygon(truth).exterior.coords)-gt
        fig=plt.figure(figsize=(5.75,4.54));ax=fig.add_axes([.128,.131,.409,.83])
        ax.add_patch(Patch(vehicle,fc='#f0f4f5',ec='#9daeb4',lw=1.1,label='标注车身'))
        ax.scatter(*points.T,s=16,color='#58777c',alpha=.75,label='激光雷达实测点')
        b,a=before-gt,after-gt
        ax.annotate('',a,b,arrowprops=dict(arrowstyle='->',lw=1.4,color=INK))
        ax.scatter(*b,color=AMBER,s=60,marker='o',fc='white',lw=1.5,label=f'补偿前中心（误差 {np.linalg.norm(b):.2f} m）',zorder=5)
        ax.scatter(*a,color=BLUE,s=54,marker='D',label=f'补偿后中心（误差 {np.linalg.norm(a):.2f} m）',zorder=5)
        ax.scatter(0,0,marker='+',s=110,color=INK,label='标注中心',zorder=6)
        ax.set_aspect('equal'); ax.autoscale(); ax.margins(.18); ax.tick_params(labelsize=9.2)
        ax.set(xlabel='相对标注中心的世界 X / m',ylabel='相对标注中心的世界 Y / m')
        ax.legend(loc='center left',bbox_to_anchor=(1.03,.5),frameon=False,fontsize=9.7)
        save('center_example','图3.2_可见面车辆中心补偿示例.png',fig,[OFFSETS,frame_path,evaluation_path],
             scene=scene,frame_idx=frame,node_id=node_id,before_m=float(np.linalg.norm(b)),after_m=float(np.linalg.norm(a)))
        return
    raise RuntimeError('没有找到能和配对记录核对的补偿样本')


mapping()
navigation()
center_example()
(DRAFT/'sources/figures.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2)+'\n')

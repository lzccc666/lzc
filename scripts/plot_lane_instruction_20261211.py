"""Plot audited navigation paths with genuine nuScenes lane geometry."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_polygon
from conceptgraph.project_paths import PROJECT_ROOT
from scripts.lane_instruction_batch_20261211 import read_prior
from scripts.vehicle_center_navigation_20261208 import jsonl

FONT = FontProperties(fname=PROJECT_ROOT/'SimSun.ttf')


def polygons(obj):
    if obj.geom_type == 'Polygon':
        yield obj
    elif hasattr(obj, 'geoms'):
        for g in obj.geoms:
            yield from polygons(g)


def plot_one(result, prior, out):
    start = result['states'][0]
    states = result['states']
    xy = np.array([[r['x'],r['y']] for r in states])
    yaw, origin = start['yaw_rad'], xy[0]
    theta = math.pi/2-yaw
    c,s = math.cos(theta), math.sin(theta)
    rot = np.array([[c,s],[-s,c]])

    def local(coords):
        return (np.asarray(coords)-origin) @ rot

    path = local(xy)
    goal = local(result['goal']['goal_xy'])
    x0,y0 = np.minimum(path.min(axis=0),goal)-[5.,5.]
    x1,y1 = np.maximum(path.max(axis=0),goal)+[5.,6.]
    if x1-x0 < 14.:
        d = (14.-(x1-x0))/2
        x0,x1 = x0-d,x1+d
    window = affinity.translate(affinity.rotate(box(x0,y0,x1,y1),-theta,origin=(0,0),use_radians=True),*origin)
    fig, ax = plt.subplots(figsize=(5.4,5.9),layout='constrained')
    fig.patch.set_facecolor('#fcfdfe')
    ax.set_facecolor('#f7fafc')

    def fill(poly, **kw):
        verts = local(poly.exterior.coords)
        ax.fill(*verts.T, **kw)
        for interior in poly.interiors:
            ax.fill(*local(interior.coords).T,'#f7fafc', zorder=kw.get('zorder',1)+.01)

    for road in polygons(prior.road.intersection(window)):
        fill(road, facecolor='#e7eaee',edgecolor='#cbd1d7', lw=.7,zorder=1)
    lane_tokens = result['goal']['lane_tokens']
    for i in prior.index.query(window, predicate='intersects'):
        token = prior.tokens[i]
        if token in lane_tokens:
            continue
        lane = prior.lanes[token]
        if lane['lane_type'] != 'lane':
            continue
        for part in polygons(Polygon(lane['polygon']).intersection(window)):
            fill(part,facecolor='#e9edf2',edgecolor='#c5cdd5',lw=.6,zorder=2)
    palette = [('#e5f1fa','#6087aa'),('#e3f5f2','#4d9892'),('#e6f3f0','#558f79')]
    labels = ['当前车道','右转连接段','驶入车道']
    patches = []
    for idx, token in enumerate(lane_tokens):
        linewidth = 1.
        light, color = palette[idx]
        lane = prior.lanes[token]
        for p in polygons(Polygon(lane['polygon']).intersection(window)):
            fill(p,facecolor=light,edgecolor=color,lw=linewidth,zorder=3+idx*.01)
        patches.append(Patch(facecolor=light,edgecolor=color,label=labels[idx]))
        obj = LineString(lane['centerline'][:,:2]).intersection(window)
        parts = [obj] if obj.geom_type=='LineString' else [g for g in getattr(obj,'geoms',[]) if g.geom_type=='LineString']
        for line in parts:
            if line.length < 2.:
                continue
            c0,c1 = line.interpolate(.45,normalized=True),line.interpolate(.6,normalized=True)
            a,b = local([c0.coords[0],c1.coords[0]])
            ax.plot(*local(line.coords).T,lw=.95,linestyle=(0,(3,3)),color=color,zorder=4)
            ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=.9,color=color,
                        mutation_scale=11),zorder=5)
    # Display a few nearby graph nodes as position markers so they cannot be mistaken for lanes.
    shown = []
    for obj in result['observed_graph_nodes']:
        p = local(obj['center'][:2])
        if x0+.6 < p[0] < x1-.6 and y0+.5 < p[1] < y1-.5:
            shown.append((p,obj['category']))
    for p, _ in shown:
        ax.scatter(*p,marker='s',s=14,facecolor='#fbfdfe',edgecolor='#798692',linewidth=.65,zorder=5.4)
    ax.plot(*path.T,color='white',lw=4.5,zorder=7,solid_capstyle='round')
    ax.plot(*path.T,color='#175785',lw=2.45,zorder=7.2,solid_capstyle='round')
    if len(path)>3:
        ia,ib = int(.72*len(path)),int(.82*len(path))
        ax.annotate('',xy=path[ib],xytext=path[ia],arrowprops=dict(arrowstyle='-|>', lw=1.6,color='#175785',
                    mutation_scale=12),zorder=8)
    fill(footprint_polygon(VehicleState(**start)),facecolor='#87b9dc',edgecolor='#175785',lw=1.,alpha=.8,zorder=6)
    ax.scatter(*path[0],s=30,c='#0c507e',edgecolor='white',lw=.7,zorder=9)
    ax.scatter(*path[-1],s=32,c='#a64d25',edgecolor='white',lw=.7,zorder=9)
    ax.scatter(*goal,s=56,facecolor='none',edgecolor='#a64d25',lw=1.1,zorder=8.5)
    ax.annotate('起点',xy=path[0],xytext=(-12,-16),textcoords='offset points',fontproperties=FONT,
                fontsize=10,zorder=9)
    ax.annotate('规划终点',xy=path[-1],xytext=(5,8),textcoords='offset points',fontproperties=FONT,
                fontsize=10,color='#713916',zorder=10)
    length=result['official_audit']['trajectory_length_m']
    duration=result['official_audit']['duration_s']
    ax.set_title(f"{result['scene']} 第 {result['frame_idx']} 帧｜轨迹 {length:.1f} m，{duration:.1f} s",
                 fontproperties=FONT,fontsize=11,color='#465969',loc='left',pad=8)
    fig.suptitle(result['instruction'].rstrip('。'),fontproperties=FONT,fontsize=15,
                 fontweight='bold',x=.11,ha='left',color='#12293a')
    ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect='equal')
    ax.set_xlabel('自车横向位移（m）',fontproperties=FONT)
    ax.set_ylabel('自车前向位移（m）',fontproperties=FONT)
    ax.tick_params(labelsize=8,color='#8d9ba5',labelcolor='#465969')
    for side in ax.spines.values():
        side.set_color('#c9d5df')
    handles=patches+[Line2D([],[],color='#175785',lw=2.4,label='规划轨迹')]
    if shown:
        handles.append(Line2D([],[],ls='',marker='s',markerfacecolor='white',markeredgecolor='#798692',label='预测对象中心'))
    ax.legend(handles=handles,prop=FONT,loc='upper left',bbox_to_anchor=(0.,-.1),
              ncol=2,frameon=False,borderaxespad=0.)
    fig.savefig(out,dpi=290,bbox_inches='tight',pad_inches=.16)
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    args=cli.parse_args()
    rows=list(jsonl(args.run/'successes.jsonl'))
    selected=[]
    for action in ('keep_lane_forward','turn_right'):
        candidates = [r for r in rows if r['task_type']==action]
        # Show a representative fixed-distance task, not an outlier of arc length.
        chosen = min(candidates, key=lambda r:abs(r['official_audit']['trajectory_length_m']-12.),
                     default=None) if action == 'keep_lane_forward' else max(
            candidates, key=lambda r:r['official_audit']['trajectory_length_m'], default=None)
        if chosen:
            plot_one(chosen,read_prior(chosen['map_location']),args.run/f'{action}.png')
            selected.append({k:chosen[k] for k in ('task_id','scene','frame_idx','instruction','official_audit','goal')})
    import json
    (args.run/'visualization_examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()

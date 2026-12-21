"""Draw one exact audited real follow replay without modifying trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from shapely.geometry import LineString, box
from shapely import affinity

from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from conceptgraph.completion.navbench_stage1_20261124 import rows
from conceptgraph.navigation.vehicle_geometry import VehicleSpec,VehicleState,footprint_polygon
from conceptgraph.project_paths import PROJECT_ROOT


def polys(geom):
    if geom.geom_type=='Polygon':
        yield geom
    elif hasattr(geom,'geoms'):
        for part in geom.geoms:
            yield from polys(part)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    args=cli.parse_args()
    success=rows(args.run/'success_cases.jsonl')
    if not success:
        raise SystemExit('尚无身份与时序几何联合通过的轨迹。')
    arms = {(r['arm'],r['task_id']) for r in success}
    chosen = min((r for r in success if r['arm']=='directed'),
        default=None, key=lambda r:(('baseline',r['task_id']) in arms,r['scene'],r['frame_idx']))
    if chosen is None:
        chosen=min(success,key=lambda r:(r['scene'],r['frame_idx']))
    key=chosen['task_id']; arm=chosen['arm']
    audit=args.run/arm/'audit_replay_inputs'
    inp=next(r for r in rows(audit/'method_inputs.jsonl') if r['task_id']==key)
    gt=json.loads(Path(chosen['witness']).read_text())
    pred=next(r for r in rows(args.run/arm/'predictions.jsonl') if r['task_id']==key)
    baseline=next(r for r in rows(args.run/'baseline/predictions.jsonl') if r['task_id']==key)
    target=gt['initial_official_annotation']
    first=pred['predicted_states'][0]
    ego=(first['x'],first['y'])
    held=target['instance_token']; future=[]
    for a in gt['future_official_anchors']:
        obj=next(o for o in a['objects'] if o['instance_token']==held)
        future.append(obj['translation'][:2])
    future=np.array(future); ref=np.array([[r['x'],r['y']] for r in gt['reference_states']])
    prediction=np.array([[r['x'],r['y']] for r in pred['predicted_states']])
    yaw=first['yaw_rad']
    # x and y have the same metric scale.
    rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    local=lambda a:(np.asarray(a)-ego)@rot
    xs=local(np.concatenate([prediction, ref, future]))[:,0]
    xlim=(min(-5.,xs.min()-4),xs.max()+6)
    ylim=(-9.,9.)
    prior=load_reference_prior(inp['map_location'])
    clip=affinity.translate(affinity.rotate(box(xlim[0],ylim[0],xlim[1],ylim[1]),yaw,origin=(0,0),use_radians=True),*ego)
    font=FontProperties(fname=PROJECT_ROOT/'SimSun.ttf')
    fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
    for road in polys(prior['drivable'].intersection(clip)):
        xy=local(np.asarray(road.exterior.coords)); ax.fill(*xy.T,color='#e4e7eb',zorder=0)
        for hole in road.interiors:
            xy=local(np.asarray(hole.coords)); ax.fill(*xy.T,color='white',zorder=0)
    route=set(pred.get('trajectory_lane_tokens',pred.get('selected_lane_tokens',[])))
    for lane in prior['lanes']:
        line=LineString(np.asarray(lane['centerline'])[:,:2])
        if not line.intersects(clip):continue
        xy=local(np.asarray(line.coords)); marked=lane['token'] in route
        ax.plot(*xy.T,color='#8395a5' if marked else '#bfc8cf',alpha=.8,lw=1.0 if marked else .55,zorder=1)
    for obj in gt['future_official_anchors'][0]['objects']:
        poly=object_polygon(obj)
        if not poly.intersects(clip):continue
        xy=local(np.asarray(poly.exterior.coords))
        ax.fill(*xy.T,facecolor='#f39951' if obj['instance_token']==held else '#bbc0c6',
                edgecolor='#9e5c26' if obj['instance_token']==held else '#9b9fa3',lw=.6,alpha=.65,zorder=2)
    xy=local(np.asarray(footprint_polygon(VehicleState(**first),VehicleSpec()).exterior.coords))
    ax.fill(*xy.T,facecolor='#81b7db',edgecolor='#245f85',lw=.8,alpha=.8,label='初始自车',zorder=3)
    ax.plot(*local(ref).T,color='#41696d',lw=1.2,ls='--',label='数据集自车轨迹',zorder=5)
    ax.plot(*local(future).T,color='#a35d23',lw=1.5,marker='.',label='标注前车轨迹',zorder=5)
    ax.plot(*local(prediction).T,color='#0c74b5',lw=2.,label='规划轨迹',zorder=6)
    if arm=='directed' and baseline['predicted_states'] and ('baseline',key) not in arms:
        other=np.array([[r['x'],r['y']] for r in baseline['predicted_states']])
        ax.plot(*local(other).T,color='#91508e',ls=':',lw=1.2,label='基线轨迹',zorder=7)
    center=local(pred['selected_center'][:2]); ax.scatter(*center,facecolors='white',edgecolors='#185d9c',s=34,label='选中前车中心',zorder=8)
    ax.set_aspect('equal')
    ax.set(xlim=xlim,ylim=ylim)
    ax.set_xlabel('纵向距离（m）',fontproperties=font)
    ax.set_ylabel('横向距离（m）',fontproperties=font)
    ax.set_title(f"{chosen['scene']}  第 {chosen['frame_idx']} 帧  {inp['instruction']}",fontproperties=font,loc='left')
    ax.legend(loc='upper right',prop=font,ncol=2)
    output=args.run/'real_follow_audited.png'
    fig.savefig(output,dpi=190)
    (args.run/'real_follow_audited.json').write_text(json.dumps(dict(task_id=key,arm=arm,scene=chosen['scene'],
        frame=chosen['frame_idx'],instruction=inp['instruction'],planning=pred['predicted_states'],
        reference=gt['reference_states'],target=target['instance_token'],all_units='m'),ensure_ascii=False,indent=2)+'\n')
    print(key,arm,output)


if __name__=='__main__':
    main()

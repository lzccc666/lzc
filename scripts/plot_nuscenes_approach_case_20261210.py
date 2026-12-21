#!/usr/bin/env python3
"""Draw an audited nuScenes approach replay from its archived inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from shapely import affinity
from shapely.geometry import Point, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / 'outputs/results/nuscenes/validation/iterations/vehicle_center_planning_20261208_v1/planning_by_task.jsonl.gz'
STAGE1 = ROOT / 'dataset/processed/navbench_stage1_20261124_v1/evaluation_only'
STAGE2 = ROOT / 'dataset/processed/navstage2_20261124_v2'
TASK_ID = 'reference:scene-0252-main-08'


def find_record(path, key, value):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return next(record for record in map(json.loads, stream) if record[key] == value)


def paint(ax, geometry, fill, edge, width=.8, zorder=1, linestyle='-'):
    if geometry.is_empty:
        return
    if geometry.geom_type != 'Polygon':
        for item in getattr(geometry, 'geoms', ()):
            paint(ax, item, fill, edge, width, zorder, linestyle)
        return
    polygon = orient(geometry)
    rings = [PlotPath(np.asarray(ring.coords), closed=True) for ring in (polygon.exterior, *polygon.interiors)]
    ax.add_patch(PathPatch(PlotPath.make_compound_path(*rings), facecolor=fill, edgecolor=edge,
                           linewidth=width, linestyle=linestyle, zorder=zorder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    replay = find_record(REPLAY, 'task_id', TASK_ID)
    evidence = replay['arms']['baseline']
    if not evidence['correct_clear_near_route']:
        raise ValueError(f'Replay failed the combined audit for {TASK_ID}')
    reference = find_record(STAGE1/'conditional_reference_labels.jsonl', 'task_id', TASK_ID)
    certificate = find_record(STAGE1/'certificates.jsonl', 'certificate_id', reference['certificate_ids'][0])
    context_ref = certificate['artifacts']['static_context']
    context_path = ROOT / context_ref['path'].split('/lizichong/', 1)[-1]
    if hashlib.sha256(context_path.read_bytes()).hexdigest() != context_ref['sha256']:
        raise ValueError(f'Unexpected geometry source at {context_path}')
    context = json.loads(context_path.read_text())
    vehicle = json.loads((STAGE2/'manifest.json').read_text())['vehicle']
    task = find_record(STAGE2/'method_inputs.jsonl', 'task_id', TASK_ID)
    states = [r['state'] for r in evidence['predicted_rows']]
    target = next(item for item in context['objects'] if item['instance_token'] == evidence['assigned_identity'])
    initial = states[0]
    x0, y0, yaw = (initial[key] for key in ('x', 'y', 'yaw_rad'))

    def local(geometry):
        return affinity.rotate(affinity.translate(geometry, -x0, -y0), -yaw, origin=(0, 0), use_radians=True)

    def xy(x, y):
        return np.asarray(local(Point(x, y)).coords[0])

    def vehicle_shape(state):
        halfwidth = vehicle['width_m'] / 2
        vehicle_local = box(-vehicle['rear_overhang_m'], -halfwidth, vehicle['front_from_rear_axle_m'], halfwidth)
        world = affinity.rotate(vehicle_local, state['yaw_rad'], origin=(0, 0), use_radians=True)
        return local(affinity.translate(world, state['x'], state['y']))

    points = np.asarray([xy(row['x'], row['y']) for row in states])
    target_zone = local(shape(target['polygon_geojson']))
    road = local(shape(context['drivable_geojson']))
    lanes = local(shape(context['lane_union_geojson']))
    bounds = np.asarray(target_zone.bounds).reshape(2, 2)
    min_xy = np.minimum(points.min(axis=0), bounds[0]) - [5.0, 4.5]
    max_xy = np.maximum(points.max(axis=0), bounds[1]) + [4.5, 4.0]
    clip = box(*min_xy, *max_xy)

    font_temp = TemporaryDirectory()
    cjk_font = Path(font_temp.name) / 'NotoSansCJKsc-Regular.otf'
    with TTFont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', fontNumber=2) as font:
        font.save(cjk_font)
    font_manager.fontManager.addfont(cjk_font)
    mpl.rcParams.update({'font.family': 'Noto Sans CJK SC', 'font.size': 11, 'axes.unicode_minus': False,
                         'pdf.fonttype': 3, 'figure.facecolor': 'white'})
    road_fill, lane_fill, obstacle_fill = '#f2f3f3', '#e1e9ec', '#cbd1d3'
    route, asset, ink = '#126581', '#a74c2a', '#23353d'
    fig, ax = plt.subplots(figsize=(7.8, 4.2), layout='constrained')
    fig.set_layout_engine('constrained', h_pad=.09, w_pad=.13)
    paint(ax, road.intersection(clip), road_fill, '#c9d0d1', .8, 1)
    paint(ax, lanes.intersection(clip), lane_fill, '#abb9bf', .65, 2)
    for lane in context['lanes']:
        paint(ax, local(shape(lane['polygon_geojson'])).intersection(clip), 'none', '#adbcc3', .6, 3)
    for obj in context['objects']:
        if obj['instance_token'] != target['instance_token']:
            paint(ax, local(shape(obj['polygon_geojson'])).intersection(clip), obstacle_fill, '#b1bbbe', .55, 4)
    paint(ax, target_zone, '#f2d2bf', asset, 1.5, 5)
    paint(ax, vehicle_shape(states[0]), '#eff8fa', route, 1.05, 6)
    paint(ax, vehicle_shape(states[-1]), '#eff8fa', route, 1.05, 6)
    ax.plot(*points.T, color='white', linewidth=4.4, solid_capstyle='round', zorder=7)
    ax.plot(*points.T, color=route, linewidth=2.65, solid_capstyle='round', zorder=8)
    moving = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > .02)
    for curve_position in (.3, .69):
        i = moving[int(len(moving) * curve_position)]
        j = min(i + 10, len(points) - 1)
        ax.annotate('', xy=points[j], xytext=points[i], arrowprops={'arrowstyle': '-|>', 'lw': 2.45,
                     'color': route, 'mutation_scale': 14, 'shrinkA': 0, 'shrinkB': 0}, zorder=9)
    ax.scatter(*points[0], s=66, facecolors='white', edgecolors=route, linewidths=1.75, zorder=10)
    ax.scatter(*points[-1], s=65, facecolors=route, edgecolors='white', linewidths=.8, zorder=10)
    destination = Point(points[-1])
    _, footprint_point = nearest_points(destination, target_zone)
    q = np.asarray(footprint_point.coords[0])
    clearance = destination.distance(target_zone)
    ax.plot(*np.stack([points[-1], q]).T, color=asset, linestyle=(0, (3, 2)), linewidth=1.2, zorder=8)
    gap_label = (points[-1] + q)/2
    ax.annotate(f'{clearance:.2f} m', gap_label, xytext=(0, 9), textcoords='offset points', ha='center',
                va='bottom', color=asset, fontsize=10, bbox=dict(facecolor='white', edgecolor='none', pad=1.5), zorder=11)
    ax.annotate('起点', points[0], xytext=(-3, 15), textcoords='offset points', ha='center', color=ink, zorder=11)
    ax.annotate('停车终点', points[-1], xytext=(0, 15), textcoords='offset points', ha='center', color=ink, zorder=11)
    ax.annotate('目标车辆', target_zone.centroid.coords[0], xytext=(0, 16), textcoords='offset points',
                ha='center', color=asset, zorder=11)
    ax.set(xlim=(min_xy[0], max_xy[0]), ylim=(min_xy[1], max_xy[1]), xlabel='沿起始车头方向 / m',
           ylabel='横向位置 / m', aspect='equal')
    ax.tick_params(direction='out', length=3, color='#8d999e', labelcolor=ink, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#acb6ba')
    legend_handles = [Patch(facecolor=road_fill, edgecolor='#c9d0d1', label='可行驶区域'),
                      Patch(facecolor=lane_fill, edgecolor='#abb9bf', label='车道区域'),
                      Patch(facecolor=obstacle_fill, edgecolor='#b1bbbe', label='其他标注物体'),
                      Line2D([], [], color=route, lw=2.65, label='预测后轴轨迹')]
    ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(.5, -.28),
              ncol=4, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.35)
    fig.set_size_inches(7.8, 4.2)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / 'nuScenes接近车辆轨迹_scene-0252'
    fig.savefig(stem.with_suffix('.png'), dpi=420)
    fig.savefig(stem.with_suffix('.pdf'))
    plt.close(fig)
    font_temp.cleanup()
    info = {'task_id': TASK_ID, 'scene': replay['scene'], 'frame_idx': context['frame_idx'],
            'sample_token': task['sample_token'], 'map_location': task['map_location'],
            'original_task_instruction': task['instruction'], 'target_instance_token': target['instance_token'],
            'target_node_id': evidence['selected_node_id'], 'planned_trajectory_duration_s': round(states[-1]['time_s'], 1),
            'planned_trajectory_length_m': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            'terminal_rear_axle_to_target_footprint_m': clearance,
            'audit': {key:evidence[key] for key in ('correct_target', 'body_clear', 'control_valid',
                                                    'terminal_2_to_8_m', 'actual_execution')},
            'source': [str(REPLAY), str(context_path), str(STAGE2/'method_inputs.jsonl')],
            'geometry': 'Equal-scale local XY; origin and x-axis follow the initial rear axle and heading; dashed line is to the nearest point of the target annotation footprint.'}
    stem.with_suffix('.json').write_text(json.dumps(info, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

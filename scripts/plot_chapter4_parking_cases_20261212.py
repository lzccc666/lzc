"""Plot two saved parking replays at the chapter 4 figure size."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Polygon as ShapePolygon

from conceptgraph.completion.reference_regions import object_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_vertices
from conceptgraph.project_paths import PROJECT_ROOT
from scripts.plot_chapter4_navigation_cases_20261212 import (
    ACTIVE, NODE, PAST, PLAN, TARGET, draw_lane, read_json, scale_above_axes, setup_fonts,
)
from scripts.parking_candidate_batch_20261211 import map_model
from scripts.plot_parking_candidate_review_20261211 import camera_evidence, current_nodes
from scripts.run_follow_graph_20261211 import compressed_rows


RELEASE = PROJECT_ROOT / 'outputs/results/nuscenes/validation/iterations/parking_candidate_review_20261211_release_v1'
OUTPUT = PROJECT_ROOT / 'outputs/reports/chapter4_parking_figures_20261212'
CASES = {
    'between_vehicles': ('scene-0128', 10, (-6., 19., -5.5, 13.7), None),
    'pedestrian_curb': ('scene-0102', 22, (-16., 22., -5., 24.2), (530, 265, 1530, 828)),
}
EDGE = '#95918b'
DIVIDER = '#999c9c'
END_DASH = (0, (3.0, 1.6))
HISTORY_DASH = (0, (2.0, 1.7))


def draw_edges(ax, model, window, local):
    map_data = read_json(model.base.path)
    nodes = {row['token']: (row['x'], row['y']) for row in map_data['node']}
    lines = {row['token']: row['node_tokens'] for row in map_data['line']}
    for divider in map_data['road_divider']:
        points = [nodes[token] for token in lines[divider['line_token']]]
        if len(points) >= 2 and window.intersects(LineString(points)):
            ax.plot(*local(points).T, color=DIVIDER, lw=.62, ls=(0, (1, 1)), zorder=2)
    for i in model.walk_tree.query(window, predicate='intersects'):
        walk = model.walks[i]
        parts = (walk,) if walk.geom_type == 'Polygon' else walk.geoms
        for part in parts:
            if part.geom_type == 'Polygon':
                ax.plot(*local(part.exterior.coords).T, color=EDGE, lw=.65, zorder=2)


def render(case, bounds, crop, output, roman, static_audit):
    action = case['task_type']
    evidence_path = RELEASE / f"{action}_{case['scene']}_{case['frame_idx']:02d}.json"
    evidence = read_json(evidence_path)
    assert evidence['task_id'] == case['task_id'] and evidence['curve'] == case['segments']
    assert evidence['reference_nodes'] == case['references'] and case['static_object_audit']
    assert static_audit['continuous_static_sweep_intervals'] == case['independent_static_sweep_intervals']
    frame = next(row for row in compressed_rows(Path(evidence['source_frame']))
                 if row['sample_token'] == case['sample_token'])
    camera, image_path, boxes = camera_evidence(case, frame)
    assert camera == evidence['camera_channel'] and image_path == Path(evidence['camera_path'])
    assert [i + 1 for i, _, _ in boxes] == evidence['projected_reference_indices']
    assert len(boxes) == len(case['references'])

    start = VehicleState(**case['start'])
    end = VehicleState(*case['segments'][-1]['poses'][-1])
    c, s = math.cos(start.yaw_rad), math.sin(start.yaw_rad)
    basis = np.array([[s, c], [-c, s]])
    origin = np.array([start.x, start.y])

    def local(xy):
        return (np.asarray(xy) - origin) @ basis

    xmin, xmax, ymin, ymax = bounds
    local_window = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    window = ShapePolygon(local_window @ basis.T + origin)
    nodes = current_nodes(frame)
    visible = [(node_id, xy) for node_id, _, xyz in nodes
               if (xy := local(xyz[:2]))[0] > xmin and xy[0] < xmax and ymin < xy[1] < ymax]
    assert set(r['node_id'] for r in case['references']) <= {r[0] for r in visible}
    path = local([state[:2] for segment in case['segments'] for state in segment['poses']])
    hist = [row for row in evidence['recorded_rear_axle'] if row[0] < 0]
    history = local([row[1:] for row in hist] + [origin])
    assert all(window.covers(ShapePolygon(footprint_vertices(state))) for state in (start, end))
    assert np.all((xmin < path[:, 0]) & (path[:, 0] < xmax) & (ymin < path[:, 1]) & (path[:, 1] < ymax))
    assert all(segment['gear'] == 1 for segment in case['segments'])

    fig = plt.figure(figsize=(14.6 / 2.54, 7.65 / 2.54), facecolor='white')
    photo_ax = fig.add_axes([0, .31, .498, .55])
    with Image.open(image_path) as photo:
        photo_ax.imshow(photo.crop(crop) if crop else photo)
    photo_ax.set_axis_off()
    ax = fig.add_axes([.602, .307, .389, .545])
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel='横向距离 (m)', ylabel='纵向距离 (m)')
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('#fafbfc')
    step = 5 if (xmax - xmin) < 30. else 10
    ax.set_xticks(np.arange(math.ceil(xmin / step) * step, xmax, step))
    ax.set_yticks(np.arange(math.ceil(ymin / step) * step, ymax, step))
    ax.tick_params(labelsize=8.2, length=2.2, width=.55, pad=1.8)
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2.5
    ax.set_axisbelow(True)
    ax.grid(color='#e4e6e8', lw=.35)
    model = map_model(case['map_location'])
    draw_edges(ax, model, window, local)
    for index in model.lane_tree.query(window, predicate='intersects'):
        draw_lane(ax, local(model.centerlines[index].coords), False)
    ax.scatter(*np.asarray([xy for _, xy in visible]).T, s=8, fc='white', ec=NODE, lw=.6, zorder=4)
    ax.plot(*history.T, color=PAST, lw=1.15, ls=HISTORY_DASH, zorder=5)
    ax.plot(*path.T, color=PLAN, lw=1.52, solid_capstyle='round', zorder=6)
    route = LineString(path)
    dl = route.length * .49
    ax.annotate('', route.interpolate(dl + .8).coords[0], route.interpolate(dl).coords[0],
                arrowprops=dict(arrowstyle='-|>', color=PLAN, linewidth=1.0,
                                mutation_scale=8.0, shrinkA=0, shrinkB=0), zorder=7)
    ax.add_patch(Polygon(local(footprint_vertices(start)), fc='#d8e8f7', ec=PLAN, lw=.95, zorder=7))
    ax.add_patch(Polygon(local(footprint_vertices(end)), fill=False, ec=PLAN, lw=1.02,
                         ls=END_DASH, zorder=8))
    ax.plot(*path[-1], marker='o', ms=3.4, mfc='white', mec=PLAN, mew=.9, zorder=9)
    ax.plot(0., 0., marker='o', ms=2.2, mfc=PLAN, mec=PLAN, zorder=9)
    scale_above_axes(ax, 5)

    crop_origin = np.asarray((0., 0.) if crop is None else crop[:2])
    for i, pos, size in boxes:
        anchor = pos - crop_origin
        for line_color, width in [('white', 1.9), (TARGET, 1.03)]:
            photo_ax.add_patch(Rectangle(anchor, *size, fc='none', ec=line_color, lw=width))
        reference = case['references'][i]
        outline = object_polygon(reference['official_annotation'])
        outline_xy = local(outline.exterior.coords)
        ax.add_patch(Polygon(outline_xy, fill=False, ec=TARGET, lw=1.1, zorder=8))
        if len(boxes) > 1:
            photo_ax.annotate(str(i + 1), anchor, xytext=(0, 1.5), textcoords='offset points',
                              color='white', va='bottom', ha='left', fontsize=8,
                              bbox=dict(fc=TARGET, ec='none', pad=1.0))
            label_position = (max(outline_xy[:, 0]), local(reference['official_center'])[1])
            ax.annotate(str(i + 1), label_position, xytext=(3, 0), textcoords='offset points',
                        color=TARGET, ha='left', va='center', zorder=9)
        else:
            ax.plot(*local(reference['official_center']), marker='D', ms=3.7, mfc='white',
                    mec=TARGET, mew=.95, zorder=9)

    keys = [
        Line2D([], [], color=ACTIVE, lw=.75, marker='>', ms=3.5, label='车道行驶方向'),
        Line2D([], [], color=DIVIDER, lw=.7, ls=(0, (1, 1)), label='道路分隔线'),
        Line2D([], [], color=EDGE, lw=.7, label='人行区域边缘'),
        Line2D([], [], color=NODE, lw=0, marker='o', ms=3, mfc='white', mew=.65, label='当帧节点'),
        Rectangle((0, 0), 1, 1, ec=PLAN, fc='#d8e8f7', lw=.9, label='自车'),
        Line2D([], [], color=PAST, lw=1.1, ls=HISTORY_DASH, label='自车历史'),
        Line2D([], [], color=PLAN, lw=1.45, label='规划轨迹'),
        Rectangle((0, 0), 1, 1, ec=PLAN, fc='none', ls=END_DASH, lw=1., label='终点车身'),
        Rectangle((0, 0), 1, 1, ec=TARGET, fc='none', lw=1., label='参照车辆' if len(boxes) > 1 else '参照行人'),
    ]
    title = '右前相机图像' if camera == 'CAM_FRONT_RIGHT' else '前视相机图像（局部）'
    fig.text(.249, .168, f'(a) {title}', ha='center', va='center')
    fig.text(.7965, .168, '(b) 车道及规划轨迹', ha='center', va='center')
    fig.legend(handles=keys, loc='lower center', bbox_to_anchor=(.5, .006), ncol=5,
               frameon=False, fontsize=8.05, handlelength=1.75, handletextpad=.43, columnspacing=1.2)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'{action}.{ext}', dpi=600)
    plt.close(fig)
    return {
        'task_id': case['task_id'], 'scene': case['scene'], 'frame_idx': case['frame_idx'],
        'sample_token': case['sample_token'], 'source_task_instruction': case['instruction'],
        'language_parse': case['language_parse'], 'input_source': case['input_source'],
        'source_evidence': str(evidence_path), 'evidence_sha256': sha256(evidence_path.read_bytes()).hexdigest(),
        'frozen_case_manifest': str(RELEASE / 'pending_cases.jsonl'), 'raw_frame_path': evidence['source_frame'],
        'camera_file': str(image_path), 'camera_sha256': evidence['image_camera_sha256'],
        'camera_channel': camera, 'camera_crop_xyxy_px': crop,
        'photo_boxes': 'current-frame official annotations matched to the selected prediction IDs',
        'map_file': str(model.base.path), 'map_sha256': model.base.digest,
        'map_scope_m': {'x_right': [xmin, xmax], 'y_forward': [ymin, ymax]},
        'plotted_node_ids': [node_id for node_id, _ in visible],
        'frame_observed_nodes': len(nodes), 'ego_history_s': [row[0] for row in hist],
        'reference_nodes': [ref['node_id'] for ref in case['references']], 'path_pose_count': len(path),
        'length_m': case['length_m'], 'repeat_static_audit': static_audit,
        'official_relation_audit': case['official_relation_audit'], 'scope': 'frozen-frame parking replay',
        'font_zh': 'SimSun', 'font_latin': roman, 'figure_size_cm': [14.6, 7.65], 'png_dpi': 600,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=OUTPUT, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in (RELEASE / 'pending_cases.jsonl').read_text().splitlines()]
    audit = read_json(RELEASE / 'static_recheck.json')
    assert audit['all_passed']
    by_task = {record['task_id']: record for record in audit['cases']}
    roman = setup_fonts()
    evidence = {}
    for name, (scene, idx, bounds, crop) in CASES.items():
        case = next(record for record in cases if record['scene'] == scene and record['frame_idx'] == idx
                    and record['task_type'] == name)
        evidence[name] = render(case, bounds, crop, args.out, roman, by_task[case['task_id']])
    (args.out / 'figure_sources.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n',
                                                  encoding='utf-8')


if __name__ == '__main__':
    main()

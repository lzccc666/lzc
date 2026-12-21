"""Render thesis-sized figures from the frozen nuScenes navigation replays."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
from PIL import Image
from shapely.geometry import LineString

from conceptgraph.navigation.vehicle_geometry import VehicleState, footprint_vertices
from conceptgraph.project_paths import PROJECT_ROOT
from scripts.plot_follow_lane_case_20261211 import project_box
from scripts.plot_navigation_full_scene_nodes_20261211 import view_image_data
from scripts.run_follow_graph_20261211 import compressed_rows


PORTAL = PROJECT_ROOT / 'outputs/results/nuscenes/validation/iterations/navigation_review_portal_20261211_v2'
OUTPUT = PROJECT_ROOT / 'outputs/reports/chapter4_navigation_figures_20261212'

# x points to the ego's right; y points forward. The plotted windows are in metres.
CASES = {
    'straight': ('scene-0009:f25:straight-natural::graph', (-24., 24., -10., 34.)),
    'turn_right': ('scene-0394:f30:turn_right::graph', (-14., 29., -9., 30.)),
    'follow': ('scene-0253:f29:follow-nearest-same-route-v2::graph', (-16., 16., -8., 21.33333333)),
    'turn_left': ('scene-0019:f24:turn_left::graph', (-25., 19., -10., 30.33333333)),
}
INK = '#20282e'
LANE = '#929da3'
ACTIVE = '#6f7d86'
NODE = '#666b70'
PAST = '#4c555d'
PLAN = '#145d96'
TARGET = '#9b4414'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def setup_fonts():
    font_manager.fontManager.addfont(str(PROJECT_ROOT / 'SimSun.ttf'))
    available = {font.name for font in font_manager.fontManager.ttflist}
    roman = 'Times New Roman' if 'Times New Roman' in available else 'Liberation Serif'
    plt.rcParams.update({
        'font.family': [roman, 'SimSun'], 'font.size': 8.5, 'axes.unicode_minus': False,
        'axes.edgecolor': '#9aa1a4', 'axes.linewidth': .5, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42,
    })
    return roman


def draw_lane(ax, coords, in_route):
    line = LineString(coords)
    color = ACTIVE if in_route else LANE
    ax.plot(*np.asarray(coords).T, color=color, lw=.65 if in_route else .5,
            ls=(0, (4, 2)) if in_route else '-', alpha=.92 if in_route else .72, zorder=2)
    # Put an arrow along the directed line, spaced by distance rather than vertex count.
    if line.length <= 4:
        return
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    step = 12.
    count = math.ceil(line.length / step)
    for distance in (np.arange(count) + .5) * line.length / count:
        x, y = line.interpolate(distance).coords[0]
        if xlo + 1 < x < xhi - 1 and ylo + 1 < y < yhi - 1:
            begin = line.interpolate(max(0., distance - .75)).coords[0]
            ax.annotate('', (x, y), begin, arrowprops=dict(arrowstyle='-|>', color=color,
                        linewidth=.6, mutation_scale=6.5 if in_route else 5.5,
                        shrinkA=0, shrinkB=0), zorder=3)


def scale_above_axes(ax, span_m):
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    right = ax.get_xlim()[1] - 1.0
    left = right - span_m
    ax.plot([left, right], [1.085, 1.085], color=INK, lw=.9, clip_on=False, transform=transform)
    for x in (left, right):
        ax.plot([x, x], [1.062, 1.108], color=INK, lw=.7, clip_on=False, transform=transform)
    ax.text((right + left) / 2, 1.115, f'{span_m} m', ha='center', va='bottom', transform=transform)


def render(action, case, bounds, out, roman):
    evidence_path = PORTAL / case['evidence_path']
    evidence = read_json(evidence_path)
    result = evidence['result_record']
    view = evidence['visualization']
    assert view['current_observation_only'] and evidence['case_id'] == case['review_id']
    assert result['sample_token'] == case['sample_token']
    states = result.get('final_states') or result['states']
    initial = VehicleState(**states[0])
    c, s = math.cos(initial.yaw_rad), math.sin(initial.yaw_rad)
    basis = np.array([[s, c], [-c, s]])
    origin = np.array([initial.x, initial.y])

    def local(xy):
        return (np.asarray(xy) - origin) @ basis

    path = local([[pos['x'], pos['y']] for pos in states])
    assert np.allclose(path, view['path'][0][1], atol=.00051, rtol=0)
    history = np.array([item[1:] for item in view['recorded_ego'] if item[0] < 0.])
    xmin, xmax, ymin, ymax = bounds
    visible = [item for item in view['nodes'] if xmin < item[2] < xmax and ymin < item[3] < ymax]
    assert np.all((xmin < path[:, 0]) & (path[:, 0] < xmax) & (ymin < path[:, 1]) & (path[:, 1] < ymax))

    raw = next(f for f in compressed_rows(Path(evidence['raw_frame_path']))
               if f['sample_token'] == case['sample_token'])
    camera, image_path = view_image_data(case['scene'], raw)
    photo = np.asarray(Image.open(image_path).convert('RGB'))
    assert not raw['GT_in_method'] and photo.shape[:2] == (camera['height'], camera['width'])

    fig = plt.figure(figsize=(14.6 / 2.54, 7.65 / 2.54), facecolor='white')
    camera_ax = fig.add_axes([.000, .306, .498, .555])
    camera_ax.imshow(photo)
    camera_ax.set_axis_off()
    ax = fig.add_axes([.602, .282, .389, .570])
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel='横向距离 (m)', ylabel='纵向距离 (m)')
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('#fafbfc')
    ax.set_xticks(np.arange(math.ceil(xmin / 10) * 10, xmax, 10))
    ax.set_yticks(np.arange(math.ceil(ymin / 10) * 10, ymax, 10))
    ax.tick_params(labelsize=8.2, length=2.2, width=.55, pad=1.8)
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2.5
    ax.set_axisbelow(True)
    ax.grid(color='#e4e6e8', lw=.35)

    for in_route, xy in view['lanes']:
        draw_lane(ax, xy, in_route)
    node_positions = np.asarray([row[2:4] for row in visible])
    ax.scatter(*node_positions.T, s=8, fc='#fdfdfe', ec=NODE, lw=.60, zorder=4)
    assert len(history)
    ax.plot(*np.vstack([history, [0., 0.]]).T, color=PAST, lw=1.15, ls=(0, (2.0, 1.7)), zorder=5)
    ego = local(footprint_vertices(initial))
    ax.add_patch(Polygon(ego, facecolor='#d8e8f7', edgecolor=PLAN, linewidth=.95, zorder=7))
    ax.annotate('', (0., 2.95), (0., .7), arrowprops=dict(arrowstyle='-|>', color=PLAN,
                linewidth=.65, mutation_scale=6.0, shrinkA=0, shrinkB=0), zorder=9)
    ax.plot(*path.T, color=PLAN, lw=1.52, solid_capstyle='round', zorder=6)
    ax.plot(*path[-1], marker='o', ms=3.7, mfc='white', mec=PLAN, mew=.95, zorder=9)
    ax.plot(0., 0., marker='o', ms=2.2, mfc=PLAN, mec=PLAN, zorder=9)
    scale_above_axes(ax, 5)

    keys = [
        Line2D([], [], color=ACTIVE, lw=.75, marker='>', ms=3.5, label='车道行驶方向'),
        Line2D([], [], color=NODE, lw=0, marker='o', ms=3, mfc='white', mew=.65, label='当帧节点'),
        Rectangle((0, 0), 1, 1, ec=PLAN, fc='#d8e8f7', lw=.9, label='自车'),
        Line2D([], [], color=PAST, lw=1.1, ls=(0, (2.0, 1.7)), label='自车历史'),
        Line2D([], [], color=PLAN, lw=1.45, label='规划轨迹'),
    ]
    if action == 'follow':
        references = view['references']
        assert len(references) == 1 and references[0]['node_id'] == result['selected_node_id']
        ref = references[0]
        ax.plot(*ref['center'], marker='D', ms=4.0, mfc='white', mec=TARGET, mew=1.05, zorder=8)
        target = read_json(Path(result['witness']))['initial_official_annotation']
        assert target['sample_token'] == case['sample_token'] and target['instance_token'] == result['target_instance']
        lo, hi = project_box(target, camera)
        assert np.all(lo > 0) and np.all(hi < (camera['width'], camera['height']))
        camera_ax.add_patch(Rectangle(lo, *(hi - lo), fc='none', ec='white', lw=1.9))
        camera_ax.add_patch(Rectangle(lo, *(hi - lo), fc='none', ec=TARGET, lw=1.0))
        keys.append(Line2D([], [], color=TARGET, lw=0, marker='D', ms=3.8, mfc='white',
                           mew=.95, label='所选前车'))

    fig.text(.249, .144, '(a) 前视相机图像', ha='center', va='center')
    fig.text(.7965, .144, '(b) 车道及规划轨迹', ha='center', va='center')
    fig.legend(handles=keys, loc='lower center', bbox_to_anchor=(.5, .022), ncol=len(keys),
               frameon=False, fontsize=8.05, handlelength=1.75, handletextpad=.43, columnspacing=1.02)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{action}.{ext}', dpi=600)
    plt.close(fig)

    return {
        'task_id': case['task_id'], 'scene': case['scene'], 'frame_idx': case['frame_idx'],
        'original_instruction': case['instruction'], 'sample_token': case['sample_token'],
        'source_evidence': str(evidence_path), 'evidence_sha256': sha256(evidence_path.read_bytes()).hexdigest(),
        'camera_file': str(image_path), 'camera_sha256': camera['rgb_sha256'],
        'camera_overlay': 'identity-matched official current-frame annotation' if action == 'follow' else None,
        'map_scope_m': {'x_right': [xmin, xmax], 'y_forward': [ymin, ymax]},
        'map_plot_points': len(path), 'nodes_in_view': len(visible), 'frame_observed_nodes': len(view['nodes']),
        'plotted_node_ids': [row[0] for row in visible], 'vehicle_only_history': True,
        'plotted_history_s': [r[0] for r in view['recorded_ego']], 'length_m': case['length_m'],
        'duration_s': case['duration_s'], 'lane_directions': 'official directed lane centerline geometry',
        'figure_width_cm': 14.6, 'figure_height_cm': 7.65, 'png_dpi': 600,
        'font_zh': 'SimSun', 'font_latin': roman,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=OUTPUT, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {case['review_id']: case for case in read_json(PORTAL / 'cases.json')}
    roman = setup_fonts()
    sources = {name: render(name, manifest[review_id], bounds, args.out, roman)
               for name, (review_id, bounds) in CASES.items()}
    (args.out / 'figure_sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2) + '\n',
                                                  encoding='utf-8')


if __name__ == '__main__':
    main()

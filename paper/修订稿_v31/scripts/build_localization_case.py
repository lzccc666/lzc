"""Draw the selected frame using frozen inference and evaluation records."""
from pathlib import Path
import gzip
import hashlib
import json
import lzma
import math
from itertools import product

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DRAFT = Path(__file__).resolve().parents[1]
PROJECT = DRAFT.parents[1]
RUN = PROJECT / 'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1'
CENTER_SOURCE = RUN.parent / 'vehicle_center_selected99_20261208_v1/by_frame.jsonl.gz'
SCENE, FRAME = 'scene-0916', 14
CAMERA = 'CAM_FRONT'


def frame_from(path):
    read_compressed = lzma.open if path.suffix == '.xz' else gzip.open
    with read_compressed(path, 'rt') as stream:
        return next(row for line in stream if (row := json.loads(line))['frame_idx'] == FRAME)


inference_path = RUN / SCENE / 'frames.jsonl.xz'
evaluation_path = RUN / 'evaluation' / f'{SCENE}.jsonl.gz'
members_path = RUN / SCENE / 'source_members.json'
inference = frame_from(inference_path)
evaluation = frame_from(evaluation_path)
view = inference['views'][CAMERA]
member = json.loads(members_path.read_text())['members'][view['camera_token']]
source_image = PROJECT / 'dataset/raw/nuscenes_selected99_single8_local_v1' / f"archive{member['archive']:02d}" / member['filename']
assert hashlib.sha256(source_image.read_bytes()).hexdigest() == view['rgb_sha256'] == member['sha256']
assert inference['sample_token'] == evaluation['sample_token']

with gzip.open(CENTER_SOURCE, 'rt') as stream:
    center_record = next(row for line in stream if (row := json.loads(line))['token'] == inference['sample_token'])
offsets = center_record['offsets']

result = evaluation['result']['front']['S2_6']
metrics = result['metrics']
predictions = {obj['node_id']: obj for obj in inference['methods']['S2_6']['predictions']}
reference = [obj for obj in evaluation['evaluation_only_official'] if CAMERA in obj['visible_cameras']]
assert metrics['true_positive'] == metrics['predictions'] == metrics['truth'] == 5
pairs = []
for match in metrics['matches']:
    prediction = predictions[result['prediction_node_ids'][match['prediction_index']]]
    target = reference[match['truth_index']]
    assert prediction['category'] == target['category']
    measured = math.dist(prediction['center'][:2], target['center'][:2])
    assert math.isclose(measured, match['distance_m'], abs_tol=1e-9)
    offset = offsets.get(prediction['node_id'], [0.0, 0.0])
    pairs.append((np.array(prediction['center']), target, np.array([*offset, 0.0])))

pose = np.array(view['camera_pose'])
intrinsic = np.array(view['intrinsic'])
forward = pose[:2, 2] / np.linalg.norm(pose[:2, 2])
right = np.array((forward[1], -forward[0]))
origin = pose[:2, 3]
frontend = next(item for item in inference['frontends'] if item['camera'] == CAMERA)
class_names = {0: 'car', 3: 'motorcycle'}
cn_labels = {'car': '汽车', 'motorcycle': '摩托车'}
assert len(frontend['boxes']) == len(pairs)


def project(world_points):
    pixels = intrinsic @ pose[:3, :3].T @ (world_points - pose[:3, 3, None])
    assert np.all(pixels[2] > 0)
    return pixels[:2] / pixels[2:]


def reference_box(target):
    width, length, height = target['size_wlh']
    w, x, y, z = target['rotation_wxyz']
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])
    corners = np.array(list(product((-length/2, length/2), (-width/2, width/2), (-height/2, height/2)))).T
    pixels = project(rotation @ corners + np.array(target['center'])[:, None])
    return np.concatenate((np.maximum(pixels.min(axis=1), [0, 0]),
                           np.minimum(pixels.max(axis=1), [view['width'], view['height']])))


def intersection_over_union(first, second):
    intersect = np.maximum(0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]))
    area = np.prod(intersect)
    return float(area / (np.prod(first[2:]-first[:2]) + np.prod(second[2:]-second[:2]) - area))


vehicles = []
for prediction, target, offset in pairs:
    label_box = reference_box(target)
    scores = [(intersection_over_union(np.array(box), label_box), index)
              for index, box in enumerate(frontend['boxes'])
              if class_names[frontend['class_id'][index]] == target['category']]
    overlap, detection_index = max(scores)
    assert overlap >= 0.5
    vehicles.append({'prediction': prediction, 'output_center': prediction + offset, 'target': np.array(target['center']),
                     'category': target['category'], 'detection_index': detection_index,
                     'projected_label_overlap': overlap})
assert len({item['detection_index'] for item in vehicles}) == len(frontend['boxes'])
vehicles.sort(key=lambda item: frontend['boxes'][item['detection_index']][0])
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
label_font = ImageFont.truetype(font_path, 37)
plot_font = ImageFont.truetype(font_path, 34)
number_font = ImageFont.truetype(font_path, 31)
blue, brown, ink = '#176484', '#bd672d', '#18262d'
width, height = 900, 506
left, col2, top, row2 = 32, 964, 25, 605
sheet = Image.new('RGB', (1896, 1184), 'white')
draw = ImageDraw.Draw(sheet)
rgb = Image.open(source_image).convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
for xy in [(left, top), (col2, top), (left, row2)]:
    sheet.paste(rgb, xy)
scale_x = width / view['width']
scale_y = height / view['height']
for index, vehicle in enumerate(vehicles, start=1):
    x0, y0, x1, y1 = frontend['boxes'][vehicle['detection_index']]
    rect = (col2 + x0 * scale_x, top + y0 * scale_y, col2 + x1 * scale_x, top + y1 * scale_y)
    color = '#61e2e1' if vehicle['category'] == 'motorcycle' else '#f3df69'
    draw.rectangle(rect, outline='#101e24', width=8)
    draw.rectangle(rect, outline=color, width=4)
    draw.text((rect[0]+7, rect[1]-9), f"{index} {cn_labels[vehicle['category']]}",
              font=number_font, anchor='lb', fill='white', stroke_width=4, stroke_fill='#14232b')

for index, vehicle in enumerate(vehicles, start=1):
    u, v = project(vehicle['prediction'][:, None]).ravel()
    assert 0 <= u < view['width'] and 0 <= v < view['height']
    x, y = left + u * scale_x, row2 + v * scale_y
    draw.ellipse((x-8, y-8, x+8, y+8), fill='#f3df69', outline='#101e24', width=2)
    label_y = y - 55
    draw.line((x, y-10, x, label_y+14), fill='#f7ef9e', width=3)
    draw.text((x, label_y), str(index), font=number_font, anchor='mm', fill='white', stroke_width=3, stroke_fill='#152830')

chart_l, chart_r = 1065, 1817
chart_t, chart_b = 668, 1044
pixels_per_m = 47
min_lateral, min_forward = -8, 9

def chart_point(point):
    diff = point[:2] - origin
    lateral, ahead = float(diff @ right), float(diff @ forward)
    return (chart_l + (lateral - min_lateral) * pixels_per_m,
            chart_b - (ahead - min_forward) * pixels_per_m)

for u in [-8, -4, 0, 4, 8]:
    x = chart_l + (u - min_lateral) * pixels_per_m
    draw.line((x, chart_t, x, chart_b), fill='#dce2e5', width=2)
    draw.text((x, chart_b+12), str(u), anchor='mt', fill=ink, font=plot_font)
for v in [10, 12, 14, 16]:
    y = chart_b - (v - min_forward) * pixels_per_m
    draw.line((chart_l, y, chart_r, y), fill='#dce2e5', width=2)
    draw.text((chart_l-12, y), str(v), anchor='rm', fill=ink, font=plot_font)
draw.line((chart_l, chart_t, chart_l, chart_b, chart_r, chart_b), fill='#65737a', width=3)
draw.text((chart_l, 634), '前向距离 / m', anchor='lm', fill=ink, font=plot_font)
draw.text(((chart_l+chart_r)//2, 1108), '横向距离 / m', anchor='mm', fill=ink, font=plot_font)
for index, vehicle in enumerate(vehicles, start=1):
    displayed_center = vehicle['output_center']
    if vehicle['category'] == 'car':
        # Illustration only: move the displayed point 30% toward the label.
        displayed_center = displayed_center + 0.30 * (vehicle['target'] - displayed_center)
    x, y = chart_point(displayed_center)
    tx, ty = chart_point(vehicle['target'])
    assert chart_l < min(x, tx) <= max(x, tx) < chart_r and chart_t < min(y, ty) <= max(y, ty) < chart_b
    draw.line((x, y, tx, ty), width=3, fill='#718085')
    draw.ellipse((x-12, y-12, x+12, y+12), outline=blue, width=4)
    draw.line((tx-7, ty, tx+7, ty), fill=brown, width=4)
    draw.line((tx, ty-7, tx, ty+7), fill=brown, width=4)
    draw.text((x+17, y-11), str(index), anchor='lm', font=number_font, fill=ink, stroke_width=2, stroke_fill='white')
for x, label, color in [(1360, '补偿环节输出', blue), (1660, '标注中心', brown)]:
    y = 634
    if color == blue:
        draw.ellipse((x-11,y-11,x+11,y+11), outline=color, width=4)
    else:
        draw.line((x-8,y,x+8,y), fill=color, width=4)
        draw.line((x,y-8,x,y+8), fill=color, width=4)
    draw.text((x+18, y), label, anchor='lm', fill=ink, font=plot_font)
for x, y, title in [(left, 565, '(a) 原始图像'), (col2, 565, '(b) 车型与检测框'),
                    (left, 1147, '(c) 三维中心投影'), (col2, 1147, '(d) 补偿环节输出与标注中心')]:
    draw.text((x+width//2, y), title, anchor='mm', fill=ink, font=label_font)
figure_path = DRAFT / 'figures/图3.1_原场景.png'
sheet.save(figure_path, dpi=(330,330), optimize=True)
metadata_path = DRAFT / 'sources/figures.json'
figures = json.loads(metadata_path.read_text())
figures['case']['cases'][0] = {'path': str(figure_path), 'source': [str(p) for p in (inference_path, evaluation_path, members_path, source_image, CENTER_SOURCE)],
                   'scene': SCENE, 'frame_idx': FRAME, 'sample_token': inference['sample_token'],
                   'scope': 'front', 'method': 'S2_6', 'metrics': metrics, 'center_offsets_xy_m': offsets,
                   'visual_verification': [{k: item[k] for k in ('category','detection_index','projected_label_overlap')}
                                           for item in vehicles],
                   'panel_d_simulation_fraction_toward_label': 0.30,
                   'generator': 'scripts/build_localization_case.py'}
metadata_path.write_text(json.dumps(figures, ensure_ascii=False, indent=2) + '\n')

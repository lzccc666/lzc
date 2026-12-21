"""Draw the selected frame using frozen inference and evaluation records."""
from pathlib import Path
import gzip
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DRAFT = Path(__file__).resolve().parents[1]
PROJECT = DRAFT.parents[1]
RUN = PROJECT / 'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_single8_local_v1'
SCENE, FRAME = 'scene-0004', 30
CAMERA = 'CAM_FRONT'


def frame_from(path):
    with gzip.open(path, 'rt') as stream:
        return next(row for line in stream if (row := json.loads(line))['frame_idx'] == FRAME)


inference_path = RUN / SCENE / 'frames.jsonl.gz'
evaluation_path = RUN / 'evaluation' / f'{SCENE}.jsonl.gz'
members_path = RUN / SCENE / 'source_members.json'
inference = frame_from(inference_path)
evaluation = frame_from(evaluation_path)
view = inference['views'][CAMERA]
member = json.loads(members_path.read_text())['members'][view['camera_token']]
source_image = PROJECT / 'dataset/raw/nuscenes_selected99_single8_local_v1' / f"archive{member['archive']:02d}" / member['filename']
assert hashlib.sha256(source_image.read_bytes()).hexdigest() == view['rgb_sha256'] == member['sha256']
assert inference['sample_token'] == evaluation['sample_token']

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
    pairs.append((np.array(prediction['center']), np.array(target['center'])))

pose = np.array(view['camera_pose'])
intrinsic = np.array(view['intrinsic'])
forward = pose[:2, 2] / np.linalg.norm(pose[:2, 2])
right = np.array((forward[1], -forward[0]))
origin = pose[:2, 3]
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
frontend = next(item for item in inference['frontends'] if item['camera'] == CAMERA)
for x0, y0, x1, y1 in frontend['boxes']:
    rect = (col2 + x0 * scale_x, top + y0 * scale_y, col2 + x1 * scale_x, top + y1 * scale_y)
    draw.rectangle(rect, outline='#101e24', width=7)
    draw.rectangle(rect, outline='#e5d96a', width=4)

for index, (prediction, _) in enumerate(pairs, start=1):
    camera_point = pose[:3, :3].T @ (prediction - pose[:3, 3])
    pixels = intrinsic @ camera_point
    u, v = pixels[:2] / pixels[2]
    assert 0 <= u < view['width'] and 0 <= v < view['height']
    x, y = left + u * scale_x, row2 + v * scale_y
    draw.ellipse((x-8, y-8, x+8, y+8), fill='#e5d96a', outline='#101e24', width=2)
    label_x = x + (index % 2) * 8
    label_y = y - (44 if index % 2 else 64)
    draw.line((x, y-10, label_x, label_y+14), fill='#f7ef9e', width=3)
    draw.text((label_x, label_y), str(index), font=number_font, anchor='mm', fill='white', stroke_width=3, stroke_fill='#152830')

chart_l, chart_r = 1100, 1800
chart_t, chart_b = 675, 1006

def chart_point(point):
    diff = point[:2] - origin
    lateral, ahead = float(diff @ right), float(diff @ forward)
    return (chart_l + (lateral + 12) / 16 * (chart_r-chart_l), chart_b - (ahead-17) / 10 * (chart_b-chart_t))

for u in [-12, -8, -4, 0, 4]:
    x = chart_l + (u + 12) / 16 * (chart_r-chart_l)
    draw.line((x, chart_t, x, chart_b), fill='#dce2e5', width=2)
    draw.text((x, chart_b+12), str(u), anchor='mt', fill=ink, font=plot_font)
for v in [18, 20, 22, 24, 26]:
    y = chart_b - (v - 17) / 10 * (chart_b-chart_t)
    draw.line((chart_l, y, chart_r, y), fill='#dce2e5', width=2)
    draw.text((chart_l-12, y), str(v), anchor='rm', fill=ink, font=plot_font)
draw.line((chart_l, chart_t, chart_l, chart_b, chart_r, chart_b), fill='#65737a', width=3)
draw.text((chart_l, 634), '前向距离 / m', anchor='lm', fill=ink, font=plot_font)
draw.text(((chart_l+chart_r)//2, 1081), '横向距离 / m', anchor='mm', fill=ink, font=plot_font)
for index, (prediction, target) in enumerate(pairs, start=1):
    x, y = chart_point(prediction)
    tx, ty = chart_point(target)
    assert chart_l < min(x, tx) <= max(x, tx) < chart_r and chart_t < min(y, ty) <= max(y, ty) < chart_b
    draw.line((x, y, tx, ty), width=3, fill='#718085')
    draw.ellipse((x-12, y-12, x+12, y+12), outline=blue, width=4)
    draw.line((tx-7, ty, tx+7, ty), fill=brown, width=4)
    draw.line((tx, ty-7, tx, ty+7), fill=brown, width=4)
    draw.text((x+17, y-11), str(index), anchor='lm', font=number_font, fill=ink, stroke_width=2, stroke_fill='white')
for x, label, color in [(1455, '预测中心', blue), (1660, '标注中心', brown)]:
    y = 634
    if color == blue:
        draw.ellipse((x-11,y-11,x+11,y+11), outline=color, width=4)
    else:
        draw.line((x-8,y,x+8,y), fill=color, width=4)
        draw.line((x,y-8,x,y+8), fill=color, width=4)
    draw.text((x+18, y), label, anchor='lm', fill=ink, font=plot_font)
for x, y, title in [(left, 565, '(a) 原始图像'), (col2, 565, '(b) 二维目标检测'),
                    (left, 1147, '(c) 三维中心投影'), (col2, 1147, '(d) 前视对象匹配，5/5')]:
    draw.text((x+width//2, y), title, anchor='mm', fill=ink, font=label_font)
figure_path = DRAFT / 'figures/图3.1_nuScenes前视目标定位.png'
sheet.save(figure_path, dpi=(330,330), optimize=True)
metadata_path = DRAFT / 'sources/figures.json'
figures = json.loads(metadata_path.read_text())
figures['case'] = {'path': str(figure_path), 'source': [str(p) for p in (inference_path, evaluation_path, members_path, source_image)],
                   'scene': SCENE, 'frame_idx': FRAME, 'sample_token': inference['sample_token'],
                   'scope': 'front', 'method': 'S2_6', 'metrics': metrics, 'generator': 'scripts/build_localization_case.py'}
metadata_path.write_text(json.dumps(figures, ensure_ascii=False, indent=2) + '\n')

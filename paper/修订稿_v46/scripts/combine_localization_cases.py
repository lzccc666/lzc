"""Assemble the two recorded nuScenes frames into Figure 3.1."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

draft = Path(__file__).resolve().parents[1]
figures = draft / 'figures'
metadata = draft / 'sources/figures.json'
original = Image.open(figures / '图3.1_原场景.png').convert('RGB')
compensated = Image.open(figures / '图3.1_中心补偿场景.png').convert('RGB')
font_path = '/home/lzc/.local/share/fonts/SimSun.ttf'
font = ImageFont.truetype(font_path, 37)
header_font = ImageFont.truetype(font_path, 44)
ink = '#18262d'
sheet = Image.new('RGB', (1896, 2512), 'white')
draw = ImageDraw.Draw(sheet)
panels = [(32, 565, '原始图像'), (964, 565, '车型与检测框'),
          (32, 1147, '三维中心投影'), (964, 1147, '地面中心对照')]
for top, frame, title, letters in [
    (0, original, '场景一  scene-0916，第14帧', 'abcd'),
    (1256, compensated, '场景二  scene-0035，第26帧', 'abcd'),
]:
    labels = ImageDraw.Draw(frame)
    for (x, y, label), letter in zip(panels, letters):
        labels.rectangle((x, y - 28, x + 900, y + 30), fill='white')
        labels.text((x + 450, y), f'({letter}) {label}', anchor='mm', fill=ink, font=font)
    labels.rectangle((1010, 606, 1864, 662), fill='white')
    axis_text, prediction_text, annotation_text = '纵向距离（m）', '预测中心', '标注中心'
    axis_width, prediction_width, annotation_width = (
        font.getlength(label) for label in (axis_text, prediction_text, annotation_text)
    )
    marker_width, marker_gap = 22, 9
    marker_space = marker_width + marker_gap
    left, right = 1065, 1817
    gap = (right - left - axis_width - prediction_width - annotation_width - 2 * marker_space) / 2
    prediction_x = left + axis_width + gap
    annotation_x = prediction_x + marker_space + prediction_width + gap
    labels.text((left, 634), axis_text, anchor='lm', fill=ink, font=font)
    labels.ellipse((prediction_x, 623, prediction_x + marker_width, 645), outline='#176484', width=4)
    labels.text((prediction_x + marker_space, 634), prediction_text, anchor='lm', fill=ink, font=font)
    cross_x = annotation_x + marker_width / 2
    labels.line((cross_x - 8, 634, cross_x + 8, 634), fill='#bd672d', width=4)
    labels.line((cross_x, 626, cross_x, 642), fill='#bd672d', width=4)
    labels.text((annotation_x + marker_space, 634), annotation_text, anchor='lm', fill=ink, font=font)
    labels.rectangle((1270, 1081, 1610, 1119), fill='white')
    labels.text((1441, 1101), '横向距离（m）', anchor='mm', fill=ink, font=font)
    draw.text((948, top + 34), title, anchor='mm', fill=ink, font=header_font)
    sheet.paste(frame, (0, top + 68))
output = figures / '图3.1_nuScenes前视定位与中心补偿.png'
sheet.save(output, optimize=True, dpi=(330, 330))

data = json.loads(metadata.read_text())
first = data['case']['cases'][0]
first['path'] = str(figures / '图3.1_原场景.png')
second = data['case']['cases'][1]
second['path'] = str(figures / '图3.1_中心补偿场景.png')
data['case'] = {'path': str(output), 'cases': [first, second], 'generator': 'scripts/combine_localization_cases.py'}
metadata.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

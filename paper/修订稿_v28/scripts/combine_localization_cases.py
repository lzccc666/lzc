"""Assemble the two recorded nuScenes frames into Figure 3.1."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

draft = Path(__file__).resolve().parents[1]
figures = draft / 'figures'
metadata = draft / 'sources/figures.json'
original = Image.open(figures / '图3.1_原场景.png').convert('RGB')
compensated = Image.open(figures / '图3.1_中心补偿场景.png').convert('RGB')
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font = ImageFont.truetype(font_path, 37)
header_font = ImageFont.truetype(font_path, 44)
ink = '#18262d'
draw = ImageDraw.Draw(compensated)
for x, y, title in [
    (32, 565, '(e) 原始图像'), (964, 565, '(f) 车型与检测框'),
    (32, 1147, '(g) 三维中心投影'), (964, 1147, '(h) 补偿后中心与标注中心'),
]:
    draw.rectangle((x, y - 28, x + 900, y + 30), fill='white')
    draw.text((x + 450, y), title, anchor='mm', fill=ink, font=font)

sheet = Image.new('RGB', (1896, 2512), 'white')
draw = ImageDraw.Draw(sheet)
for top, frame, title in [
    (0, original, '场景一  scene-0916，第14帧（未触发补偿）'),
    (1256, compensated, '场景二  scene-0035，第26帧（2号小汽车触发补偿）'),
]:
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

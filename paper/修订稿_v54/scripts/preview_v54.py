import pymupdf as pdf
from PIL import Image,ImageDraw
from pathlib import Path
W=Path(__file__).resolve().parents[1]
doc=pdf.open(W/'硕士论文初稿.pdf')
for start in range(0,len(doc),24):
 sheet=Image.new("RGB",(6*222,4*326),"#dce1e4");d=ImageDraw.Draw(sheet)
 for i in range(start,min(len(doc),start+24)):
  r=doc[i].get_pixmap(matrix=pdf.Matrix(.36,.36))
  pic=Image.frombytes('RGB',(r.width,r.height),r.samples)
  x=(i%6)*222+3;y=(i%24//6)*326+3;sheet.paste(pic,(x,y));d.text((x+100,y+303),str(i+1),fill='black')
 sheet.save(W/'qa'/('全稿预览_%02d.jpg'%(start+1)),quality=92)
for p in doc:
 s=''.join(p.get_text().split())
 if p.number in [1,2,6,7,11,12,13] or '5.1实验数据与设置' in s:
  print(p.number+1)
  p.get_pixmap(matrix=pdf.Matrix(1.16,1.16)).save('/tmp/v54p%d.png'%(p.number+1))

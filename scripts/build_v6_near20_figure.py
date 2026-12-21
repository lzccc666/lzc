from pathlib import Path
import json,csv,hashlib,collections,zipfile,re
from lxml import etree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parents[1];O=R/'outputs/reports/thesis_v6_figures_20261127';O.mkdir(exist_ok=True)
S=R/'outputs/results/nuscenes/validation/iterations/nuscenes_selected99_near20_cpu_20261127_v1';d=json.loads((S/'summary.json').read_text());assert d['complete'] and d['frames']==3943
rows=list(csv.DictReader((S/'all_ranges.csv').open()));rows=[x for x in rows if x['scope']=='front' and x['method']!='S2_6_sharedscan'];assert len(rows)==6
for x in rows:
 tp,gt,pred=map(float,[x['TP'],x['GT'],x['predictions']]);assert gt==3537
 for k,v in [('precision',tp/pred),('recall',tp/gt),('F1',2*tp/(gt+pred))]:assert abs(float(x[k])-v)<1e-12
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font);plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':10,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(6.3,3.6));labels=['单帧','原融合','R1','S2单相机','S2三相机','S2六相机']
for k,label,style,marker,color in [('precision','精确率','-','s','0.15'),('recall','召回率','--','o','0.4'),('F1','F1','-.','^','0.65')]:ax.plot(range(6),[100*float(x[k]) for x in rows],label=label,linestyle=style,marker=marker,color=color,lw=1.3,markersize=5)
ax.set_xticks(range(6),labels);ax.set_ylabel('分数 / %');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=3,loc='upper left');ax.grid(axis='y',color='.9',lw=.6);ax.set_title('车前相机 XY 半径≤20 m：同一可见范围内的方法配对',fontsize=10)
fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(O/('近20m建图对照.'+ext),dpi=600)
plt.close(fig)
with (O/'绘图数据.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
index={str(p):sha(p) for p in [S/'all_ranges.csv',S/'summary.json',R/'scripts/evaluate_selected99_near20_cpu.py',Path(__file__)]}
(O/'源数据索引.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
# Reference measurements: font spans, page labels, headings and caption samples.
import fitz
refs=Path('/home/lzc/参考毕业论文');report=[]
for p in refs.glob('*.pdf'):
 doc=fitz.open(p);sizes=collections.Counter();samples=[];heads=[]
 for i,page in enumerate(doc):
  for block in page.get_text('dict')['blocks']:
   for line in block.get('lines',[]):
    spans=line['spans'];text=''.join(s['text'] for s in spans).strip()
    for s in spans:sizes[(s['font'],round(s['size'],1))]+=len(s['text'])
    if re.match(r'^[图表]\s*\d',text) and len(samples)<7:samples.append(dict(pdf_page=i+1,text=text,size=round(spans[0]['size'],1),bbox=line['bbox']))
    if re.match(r'^第[一二三四五六七八九十0-9]+章',text) and len(heads)<10:heads.append(dict(pdf_page=i+1,text=text,size=round(spans[0]['size'],1)))
 report.append(dict(file=p.name,sha256=sha(p),pages=len(doc),page_size_pt=list(doc[0].rect),page_labels=doc.get_page_labels(),dominant_fonts=[dict(font=k[0],size_pt=k[1],characters=v) for k,v in sizes.most_common(6)],captions=samples,chapters=heads))
p=refs/'毕业论文-王保雲.docx';ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
with zipfile.ZipFile(p) as z:
 root=ET.fromstring(z.read('word/document.xml'));styles=ET.fromstring(z.read('word/styles.xml'));items=[]
 for para in root.findall('.//w:body/w:p',ns):
  text=''.join(para.itertext()) if False else ''.join(para.xpath('.//w:t/text()',namespaces=ns))
  if re.match(r'^(第.{1,3}章|[图表]\s*\d)',text) and len(items)<25:items.append(dict(text=text,properties=ET.tostring(para.find('w:pPr',ns),encoding='unicode') if para.find('w:pPr',ns) is not None else '',runs=[ET.tostring(x,encoding='unicode') for x in para.findall('w:r/w:rPr',ns)][:2]))
 report.append(dict(file=p.name,sha256=sha(p),sections=[ET.tostring(x,encoding='unicode') for x in root.findall('.//w:sectPr',ns)],samples=items,styles=ET.tostring(styles,encoding='unicode')[:16000]))
(O/'样文实测.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for x in report[:3]:print(x['file'],x['pages'],x['dominant_fonts'][:3],x['captions'][:2])

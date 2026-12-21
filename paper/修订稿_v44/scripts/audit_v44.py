from pathlib import Path
import re,hashlib,json,zipfile,collections
import pymupdf as pdf
from lxml import etree as et
D=Path(__file__).resolve().parents[1];old=D.parent/'修订稿_v43';source=D/'sources';read=lambda p:json.loads(p.read_text());s=(source/'论文正文.md').read_text();fig=read(source/'figures.json');pages=read(D/'qa/figure_pages.json');data=read(source/'绘图数据_v39.json');tables=read(source/'tables.json');normal=lambda t:re.sub(r'\s+','',t);sha=lambda b:hashlib.sha256(b).hexdigest()
def package(where):
 with zipfile.ZipFile(where/'硕士论文初稿.docx') as z:
  assert not z.testzip();return {sha(z.read(n)) for n in z.namelist() if n.startswith('word/media/')},et.fromstring(z.read('word/document.xml'))
old_img,_=package(old);images,xml=package(D)
redrawn=['depth','assignment','expiry','relations_case']
assert len(images & old_img)==23 and len(images)==27
assert len(xml.findall('.//{*}tbl'))==len(tables)==19
assert len([x for x in xml.findall('.//{*}docPr') if x.get('descr')])==27
for file,value in read(source/'绘图依据指纹.json').items():assert sha(Path(file).read_bytes())==value,file
prev=pdf.open(old/'硕士论文初稿.pdf');doc=pdf.open(D/'硕士论文初稿.pdf');section=next(p.number for p in doc if '第1章绪论' in [normal(x) for x in p.get_text().splitlines()]);assert section==6
links=sorted(doc[section-1].get_links(),key=lambda v:v['from'].y0);assert len(links)==27;assert all(links[i]['page']==section+pages[k]-1 for i,k in enumerate(fig))
counts=collections.Counter(); result=[];body=re.sub(r'\{\{figure:.*?\}\}','',s)
for key,cap in re.findall(r'\{\{figure:(.*?)\|(.*?)\}\}',s):
 v=fig[key];assert cap==v['caption'] and sha(Path(v['path']).read_bytes()) in images
 num=cap.split()[0];c,n=map(int,num[1:].split('.'));counts[c]+=1;assert counts[c]==n and re.search(num.replace('.',r'\.')+r'(?!\d)',body),num
 p=doc[section+pages[key]-1]; blocks=[x for x in p.get_text('blocks') if normal(cap) in normal(x[4])];assert len(blocks)==1,num
 bottom=blocks[0][1];assert any(-2<bottom-im['bbox'][3]<35 for im in p.get_image_info()),(num,bottom,p.get_image_info())
 if key in data:assert Path(v['pdf']).is_file()
 result.append({'caption':cap,'pdf_page':p.number+1,'body_page':pages[key],'new':False})
for i in range(section,len(doc)):
 p=doc[i];assert str(i-section+1) in [x.strip() for x in p.get_text().splitlines()];assert '\ufffd' not in p.get_text()
assert len(doc)==95 and len(prev)==95
pixels=lambda file:[image['digest'] for page in file for image in page.get_image_info(hashes=True)]
assert [k for k,new,img in zip(fig,pixels(doc),pixels(prev)) if new!=img]==redrawn and len(pixels(doc))==27
assert s.split('# 第5章',1)[1]==(old/'sources/论文正文.md').read_text().split('# 第5章',1)[1]
for c,last in [(2,8),(3,14),(4,8)]:
 sectiontext=s.split('# 第'+str(c)+'章',1)[1].split('# 第',1)[0]
 assert [int(i) for i in re.findall(r'^\$\$.*?（'+str(c)+r'\.(\d+)）\$\$$',sectiontext,re.M)]==list(range(1,last+1))
for k,tab in tables.items():
 num=tab['title'].split()[0];assert num in s,num
 locations=[page.number+1 for page in doc if normal(tab['title']) in normal(page.get_text())];assert len(locations)==1,(num,locations)
assert next(t for t in s.splitlines() if t.startswith('图3.1展示')) in (old/'sources/论文正文.md').read_text()
for k in ['build_localization_case','combine_localization_cases']:assert (old/f'scripts/{k}.py').read_bytes()==(D/f'scripts/{k}.py').read_bytes()
for k,v in read(old/'sources/tables.json').items():assert k in ("vehicle_center_method","motion_trace") or normal(str(v['rows']).replace('\\n',''))==normal(str(tables[k]['rows']).replace('\\n','')),k
out=dict(pages=len(doc),tables=len(tables),headings=len(read(D/'qa/page_map.json')),figures=len(fig),new=0,chapter_counts=counts,original_images_identical=len(old_img & images),redrawn=redrawn,fig31_docx_sha256=sha(Path(fig['case']['path']).read_bytes()),figure_links=len(links),details=result);(D/'qa/核对结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print({k:v for k,v in out.items() if k!='details'})
# 版面和计算均对照实际输出检查。
import sys
P=D.parents[1];sys.path.insert(0,str(P))
from conceptgraph.completion.association import gated_assignment
from math import inf
manifest=P/'dataset/processed/nuscenes_full_20261125_single8_local_v1/method_manifest.json';cfg=read(manifest);weights=P/'checkpoint/yolov8l-world.pt'
assert sha(weights.read_bytes())==cfg['weights_sha256'][str(weights)]
paths=[P/'conceptgraph'/key for key in ('completion/vehicle_frontend.py','utils/model_utils.py','completion/association.py')]
for path in paths:assert sha(path.read_bytes())==cfg['method_dependencies'][str(path)]['local_sha256']
assert gated_assignment([[.6,.9,-inf],[-inf,.7,-inf],[-inf,-inf,-inf]])=={0:0,1:1}
assert gated_assignment([[.6,.9,-inf],[.8,.7,-inf],[-inf,-inf,-inf]])=={0:1,1:0}
ref=P/'outputs/results/nuscenes/validation/iterations'/tables['vehicle_center_method']['source'];metrics=read(ref)['center']['complete']['union6_full'];cases={}
for row,key in zip(tables['vehicle_center_method']['rows'],['car','dynamic']):
 m=metrics[key]['paired'];v=m['counts'];x,y=[v['paired_error_'+time+'_m']/v['common'] for time in ('before','after')];rel=100*(x-y)/x
 assert row[1:]==[f'{x:.3f}',f'{y:.3f}',f'{rel:.2f}%'];cases[key]=dict(before_m=x,after_m=y,percent=rel)
proof=read(source/'第三章逐帧核验_v44.json')
for row,key in zip(tables['vehicle_center_method']['rows'][2:],['car','dynamic']):
 m=proof['metrics'][key];assert m['n']==metrics[key]['paired']['counts']['corrected_baseline_matches']
 assert row[1:]==[f"{m['before']:.3f}",f"{m['after']:.3f}",f"{m['reduction']:.2f}%"];cases['adjusted_'+key]=m
assert all('nuScenes'  not in a['caption'] for a in result if a['caption'].startswith('图3.'))
assert len(xml.findall('.//{*}oMath'))==30
for node in xml.findall('.//{*}oMath'):
 assert len(node.getparent().findall('./{*}r/{*}tab'))==2 and re.fullmatch(r'\([234]\.\d+\)',node.getparent().findall('./{*}r/{*}t')[-1].text)
lines=[]
for page in doc:
 for block in page.get_text('rawdict',flags=0)['blocks']:
  for line in block.get('lines',[]):
   chars=[ch for sp in line['spans'] for ch in sp['chars']];txt=''.join(ch['c']for ch in chars);m=re.search(r'·{2,}\(([234]\.\d+)\)$',txt)
   if not m:continue
   right=line['bbox'][2];left=line['bbox'][0];end=chars[m.start()]['bbox'][0];center=(left+end)/2
   lines.append(dict(number=m[1],pdf_page=page.number+1,center_pt=round(center,2),right_pt=round(right,2)))
   assert abs(right-505.2)<.5 and abs(center-page.rect.width/2)<3,(lines[-1],txt)
assert [l['number'] for l in lines]==[f'{c}.{i}' for c,n in [(2,8),(3,14),(4,8)] for i in range(1,n+1)]
report={'原始清单':str(manifest),'YOLO权重':str(weights),'已核对实验版本的源码':list(map(str,paths)),'表3.1参考':str(ref),'未舍入均值与降幅':cases,'公式位置':lines}
(D/'qa/公式与第三章核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('30 个公式位置、检测权重、前端与分配源码、图3.4匹配示例、表3.1原始均值及降幅核验通过。')

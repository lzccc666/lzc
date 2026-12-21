from pathlib import Path
import re,hashlib,json,zipfile,collections
import pymupdf as pdf
from lxml import etree as et
D=Path(__file__).resolve().parents[1];old=D.parent/'修订稿_v40';source=D/'sources';read=lambda p:json.loads(p.read_text());s=(source/'论文正文.md').read_text();fig=read(source/'figures.json');pages=read(D/'qa/figure_pages.json');data=read(source/'绘图数据_v39.json');tables=read(source/'tables.json');normal=lambda t:re.sub(r'\s+','',t);sha=lambda b:hashlib.sha256(b).hexdigest()
def package(where):
 with zipfile.ZipFile(where/'硕士论文初稿.docx') as z:
  assert not z.testzip();return {sha(z.read(n)) for n in z.namelist() if n.startswith('word/media/')},et.fromstring(z.read('word/document.xml'))
old_img,_=package(old);images,xml=package(D)
assert images==old_img and len(images)==27
assert len(xml.findall('.//{*}tbl'))==len(tables)==22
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
assert len(doc)==95 and len(prev)==90
pixels=lambda file:[image['digest'] for page in file for image in page.get_image_info(hashes=True)]
assert pixels(doc)==pixels(prev) and len(pixels(doc))==27
for c,last in [(3,14),(4,8)]:
 sectiontext=s.split('# 第'+str(c)+'章',1)[1].split('# 第',1)[0]
 assert [int(i) for i in re.findall(r'^\$\$.*?（'+str(c)+r'\.(\d+)）\$\$$',sectiontext,re.M)]==list(range(1,last+1))
for k,tab in tables.items():
 num=tab['title'].split()[0];assert num in s,num
 locations=[page.number+1 for page in doc if normal(tab['title']) in normal(page.get_text())];assert len(locations)==1,(num,locations)
assert next(t for t in s.splitlines() if t.startswith('图3.1展示')) in (old/'sources/论文正文.md').read_text()
for k in ['build_localization_case','combine_localization_cases']:assert (old/f'scripts/{k}.py').read_bytes()==(D/f'scripts/{k}.py').read_bytes()
for k,v in read(old/'sources/tables.json').items():assert normal(str(v['rows']).replace('\\n',''))==normal(str(tables[k]['rows']).replace('\\n','')),k
out=dict(pages=len(doc),tables=len(tables),headings=len(read(D/'qa/page_map.json')),figures=len(fig),new=0,chapter_counts=counts,original_images_identical=len(old_img & images),redrawn=[],fig31_docx_sha256=sha(Path(fig['case']['path']).read_bytes()),figure_links=len(links),details=result);(D/'qa/核对结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print({k:v for k,v in out.items() if k!='details'})
# 核对增页位置，正文只改第五章末尾，后续章节除页码外保持原样。
old_s=(old/'sources/论文正文.md').read_text();assert old_s.split('## 5.5 ')[0]==s.split('## 5.5 ')[0] and old_s.split('# 第6章')[1]==s.split('# 第6章')[1]
assert all(doc[i].get_pixmap().samples==prev[i].get_pixmap().samples for i in range(6,78))
rect=pdf.Rect(0,0,595,778);assert all(prev[i].get_pixmap(clip=rect).samples==doc[i+5].get_pixmap(clip=rect).samples for i in range(79,90))
assert all(len(page.get_text().strip())>10 for page in doc)
assert read(D/'qa/figure_pages.json')==read(old/'qa/figure_pages.json')
print('第1章至第5.4节页面一致，第6章和参考文献仅页码顺延5页，无空白页。')

from pathlib import Path
import re,hashlib,json,zipfile,collections
import pymupdf as pdf
from lxml import etree as et
D=Path(__file__).resolve().parents[1];old=D.parent/'修订稿_v49';source=D/'sources';read=lambda p:json.loads(p.read_text());s=(source/'论文正文.md').read_text();fig=read(source/'figures.json');pages=read(D/'qa/figure_pages.json');data=read(source/'绘图数据_v39.json');tables=read(source/'tables.json');normal=lambda t:re.sub(r'\s+','',t);sha=lambda b:hashlib.sha256(b).hexdigest()
def package(where):
 with zipfile.ZipFile(where/'硕士论文初稿.docx') as z:
  assert not z.testzip();return {sha(z.read(n)) for n in z.namelist() if n.startswith('word/media/')},et.fromstring(z.read('word/document.xml'))
old_img,_=package(old);images,xml=package(D)
redrawn=['navigation_route','scenes','retrieval','maps','qwen']
assert len(images & old_img)==23 and len(images)==28
assert len(xml.findall('.//{*}tbl'))==len(tables)==19
assert len([x for x in xml.findall('.//{*}docPr') if x.get('descr')])==28
for file,value in read(source/'绘图依据指纹.json').items():assert sha(Path(file).read_bytes())==value,file
prev=pdf.open(old/'硕士论文初稿.pdf');doc=pdf.open(D/'硕士论文初稿.pdf');section=next(p.number for p in doc if '第1章绪论' in [normal(x) for x in p.get_text().splitlines()]);assert section==6
links=sorted(doc[section-1].get_links(),key=lambda v:v['from'].y0);assert len(links)==28;assert all(links[i]['page']==section+pages[k]-1 for i,k in enumerate(fig))
counts=collections.Counter(); result=[];body=re.sub(r'\{\{figure:.*?\}\}','',s)
for key,cap in re.findall(r'\{\{figure:(.*?)\|(.*?)\}\}',s):
 v=fig[key];assert cap==v['caption'] and sha(Path(v['path']).read_bytes()) in images
 num=cap.split()[0];c,n=map(int,num[1:].split('.'));counts[c]+=1;assert counts[c]==n and re.search(num.replace('.',r'\.')+r'(?!\d)',body),num
 p=doc[section+pages[key]-1]; blocks=[x for x in p.get_text('blocks') if normal(cap) in normal(x[4])];assert len(blocks)==1,num
 bottom=blocks[0][1];assert any(-2<bottom-im['bbox'][3]<35 for im in p.get_image_info()),(num,bottom,p.get_image_info())
 if key in data:assert Path(v['pdf']).is_file()
 result.append({'caption':cap,'pdf_page':p.number+1,'body_page':pages[key],'redrawn':key in redrawn})
for i in range(section,len(doc)):
 p=doc[i];assert str(i-section+1) in [x.strip() for x in p.get_text().splitlines()];assert '\ufffd' not in p.get_text()
assert len(doc)>=94 and len(prev)==95
pixels=lambda file:[image['digest'] for page in file for image in page.get_image_info(hashes=True)]
assert [img for k,img in zip(fig,pixels(doc)) if k not in redrawn]==[img for k,img in zip(fig,pixels(prev)) if k not in redrawn] and len(pixels(doc))==28
before=(old/'sources/论文正文.md').read_text()
assert s.split('# 第3章')[1].split('# 第4章')[0]==before.split('# 第3章')[1].split('# 第4章')[0]
assert '净空' not in s and '4080' not in s and 'Qwen3' not in s.split('# 第4章')[1].split('# 第5章')[0]
for c,last in [(2,8),(3,13),(4,8)]:
 sectiontext=s.split('# 第'+str(c)+'章',1)[1].split('# 第',1)[0]
 assert [int(i) for i in re.findall(r'^\$\$.*?（'+str(c)+r'\.(\d+)）\$\$$',sectiontext,re.M)]==list(range(1,last+1))
for k,tab in tables.items():
 num=tab['title'].split()[0];assert num in s,num
 locations=[page.number+1 for page in doc if normal(tab['title']) in normal(page.get_text())];assert len(locations)==1,(num,locations)
assert next(t for t in s.splitlines() if t.startswith('图3.1展示')) in (old/'sources/论文正文.md').read_text()
for k in ['build_localization_case','combine_localization_cases']:assert (old/f'scripts/{k}.py').read_bytes()==(D/f'scripts/{k}.py').read_bytes()
for k,v in read(old/'sources/tables.json').items():
 r=tables[k]['rows']
 if k not in ('qwen_examples','qwen_data','selection_pairs','route_proposals','navigation_v5','planning_map_constraints','qwen_candidate_choice','object_maintenance','current_observation','kitti_tracking_main'):assert r==v['rows'],k
out=dict(pages=len(doc),tables=len(tables),headings=len(read(D/'qa/page_map.json')),figures=len(fig),new=0,chapter_counts=counts,original_images_identical=len(old_img & images),redrawn=redrawn,fig31_docx_sha256=sha(Path(fig['case']['path']).read_bytes()),figure_links=len(links),details=result);(D/'qa/核对结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print({k:v for k,v in out.items() if k!='details'})
# 版面和计算均对照实际输出检查。
import sys
P=D.parents[1];sys.path.insert(0,str(P))
from conceptgraph.completion.association import gated_assignment
from math import inf
manifest=P/'dataset/processed/nuscenes_full_20261125_single8_local_v1/method_manifest.json';cfg=read(manifest);weights=P/'checkpoint/yolov8l-world.pt'
assert sha(weights.read_bytes())==cfg['weights_sha256'][str(weights)]
paths=[P/'conceptgraph'/key for key in ('completion/vehicle_frontend.py','utils/model_utils.py','completion/association.py','slam/streamlined_mapping.py')]
for path in paths:assert sha(path.read_bytes())==cfg['method_dependencies'][str(path)]['local_sha256']
assert gated_assignment([[.6,.9,-inf],[-inf,.7,-inf],[-inf,-inf,-inf]])=={0:0,1:1}
assert gated_assignment([[.6,.9,-inf],[.8,.7,-inf],[-inf,-inf,-inf]])=={0:1,1:0}
ref=P/'outputs/results/nuscenes/validation/iterations'/tables['vehicle_center_method']['source'];metrics=read(ref)['center']['complete']['union6_full'];cases={}
rows=tables['vehicle_center_method']['rows']
assert [r[0] for r in rows]==['小汽车','小汽车（行驶中）']
assert '仅统计实际调整中心位置的记录' in tables['vehicle_center_method']['note']
assert '未再匹配' in pdf.open(fig['expiry']['pdf'])[0].get_text()
proof=read(source/'第三章逐帧核验_v44.json')
for row,key in zip(rows,['car','dynamic']):
 m=proof['metrics'][key];assert m['n']==metrics[key]['paired']['counts']['corrected_baseline_matches']
 subset=[a for a in proof['adjusted'] if key=='car' or a[4]=='dynamic']
 assert len(subset)==m['n']
 x,y=[sum(a[j] for a in subset)/len(subset) for j in [5,6]]
 assert row[1:]==[f'{x:.3f}',f'{y:.3f}',f'{100*(x-y)/x:.2f}%']
 assert row[1:]==[f"{m['before']:.3f}",f"{m['after']:.3f}",f"{m['reduction']:.2f}%"];cases['adjusted_'+key]=m
assert all('nuScenes'  not in a['caption'] for a in result if a['caption'].startswith('图3.'))
assert len(xml.findall('.//{*}oMath'))==29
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
assert [l['number'] for l in lines]==[f'{c}.{i}' for c,n in [(2,8),(3,13),(4,8)] for i in range(1,n+1)]
report={'原始清单':str(manifest),'YOLO权重':str(weights),'已核对实验版本的源码':list(map(str,paths)),'表3.1参考':str(ref),'未舍入均值与降幅':cases,'公式位置':lines}
(D/'qa/公式与第三章核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('29 个公式位置、检测权重、前端与分配源码、图3.4匹配示例、表3.1原始均值及降幅核验通过。')
# 图3.1左至右的排序与图3.7逐车核对。仅读取定位脚本中绘图前的步骤。
import numpy as np
script=D/'scripts/build_localization_case.py';scope={'__file__':str(script)};exec(compile(script.read_text().split('font_path =')[0],str(script),'exec'),scope)
case=data['relations_matrix'];labels=fig['relations_matrix']['labels'];assert labels==['摩托车1','小汽车1','小汽车2','小汽车3','小汽车4']
for car,node in zip(scope['vehicles'],case['node_ids']):assert np.allclose(car['prediction'],scope['predictions'][node]['center'])
xy=np.array(case['right_forward_m']);dist=np.linalg.norm(xy,axis=1);gaps=np.linalg.norm(xy-xy[0],axis=1)
assert np.round(dist,2).tolist()==[12.94,13.66,13.05,14.49,15.39] and np.round(gaps,2).tolist()==[0,5.69,7.90,10.39,12.14]
assert cfg['configs']['S2']['dynamic_ttl_s']==2 and 'frame.timestamp_s - obj["timestamp_s"] > ttl' in paths[-1].read_text()
assert '图3.7为例' in s and '故选中小汽车2' in s and '内只有小汽车1' in s
assert '3.4.4' not in s and '式(3.14)' not in s and '端点配对与关系评价' not in ''.join(p.get_text()for p in doc)
assert len(read(D/'qa/page_map.json'))==75
fonts=[];preview=[]
for k,item in fig.items():
    page=doc[section+pages[k]-1];pic,=page.get_image_info();width=pic['bbox'][2]-pic['bbox'][0];cap=item['caption']
    line,=[l for b in page.get_text('dict',flags=0)['blocks']for l in b.get('lines',[]) if normal(''.join(v['text'] for v in l['spans']))==normal(cap)]
    assert all(abs(v['size']-12)<.05 for v in line['spans'])
    r={'图题':cap,'PDF页':page.number+1,'Word图题':'黑体，12磅','PDF题注字体':sorted(set(v['font'] for v in line['spans'])),'图宽cm':round(width/72*2.54,2)}
    if k=='case':
        r.update(中文='沿用图3.1的原始检测标记，场景名、分图标题及轴名使用宋体',核验方式='绘图脚本与原图哈希，位图内字号按像素折算',中文磅数=[round(31*width/1896,1),round(44*width/1896,1)])
    else:
        f=pdf.open(item['pdf']);sheet=f[0];spans=[v for b in sheet.get_text('dict',flags=0)['blocks']for l in b.get('lines',[])for v in l['spans']]
        chinese=[v for v in spans if re.search('[一-龥]',v['text'])];assert {v['font'] for v in chinese}=={'SimSun'},k
        assert not any('�' in v['text'] or '□' in v['text'] for v in spans),k
        size=[round(v['size']*width/sheet.rect.width,1)for v in chinese];r.update(中文='宋体',中文磅数=[min(size),max(size)],全部字体=sorted({v['font']for v in spans}),核验方式='按原始矢量图字体与成稿图宽折算')
        assert min(size)>=8.0 and max(size)<=10.6,(k,r)
        if k=='relations_matrix':assert all(normal(sheet.get_text()).count(t)==2 for t in labels)
    fonts.append(r)
(D/'qa/全篇插图字体核验.json').write_text(json.dumps(fonts,ensure_ascii=False,indent=2)+'\n');print('28幅插图字体与实际尺寸、过期阈值和车型编号核验通过。')
checks=[dict(原图编号=i+1,图中名称=label,节点编号=node,距相机米=d,距摩托车米=g)for i,(label,node,d,g)in enumerate(zip(labels,case['node_ids'],dist,gaps))]
(D/'qa/图3.7车辆编号核对.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
changes={};oldfig=read(old/'sources/figures.json')
for k,v in oldfig.items():
    changes[v['caption']]=sha(Path(fig[k]['path']).read_bytes())==sha(Path(v['path']).read_bytes())
assert [k for k in oldfig if not changes[oldfig[k]['caption']]]==redrawn
assert all(doc[i].get_pixmap().digest==prev[i].get_pixmap().digest for i in [0,2,*range(24,46)])
(D/'qa/页面比对.json').write_text(json.dumps({'v49页数':len(prev),'v50页数':len(doc),'与v49原图文件一致':changes,'重绘':['图4.3','图5.2','图5.3','图5.4','图5.7'],'第三章和封面渲染一致':True},ensure_ascii=False,indent=2)+'\n')

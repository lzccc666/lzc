from pathlib import Path
import re,json
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_TAB_ALIGNMENT,WD_TAB_LEADER
from docx.enum.section import WD_SECTION_START
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
O=Path(__file__).resolve().parents[1];source=(O/'sources/论文正文.md').read_text();T=json.loads((O/'sources/tables.json').read_text());F=json.loads((O/'sources/figures.json').read_text());refs=json.loads((O/'references/verified_references.json').read_text());refmap={r['id']:r for r in refs};pages=json.loads((O/'qa/page_map.json').read_text()) if (O/'qa/page_map.json').exists() else {}
D=Document();sec=D.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.top_margin=Cm(2.54);sec.bottom_margin=Cm(2.54);sec.left_margin=Cm(3.18);sec.right_margin=Cm(3.18);sec.header_distance=Cm(1.5);sec.footer_distance=Cm(1.75)
styles=D.styles
def set_typeface(properties, east_asia):
 fonts=properties.get_or_add_rFonts()
 for name in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
  fonts.attrib.pop(qn('w:'+name),None)
 for name in ('ascii','hAnsi','cs'):
  fonts.set(qn('w:'+name),'Times New Roman')
 fonts.set(qn('w:eastAsia'),east_asia)
 fonts.set(qn('w:hint'),'eastAsia')

default_properties=styles.element.find(qn('w:docDefaults')).find(qn('w:rPrDefault')).find(qn('w:rPr'))
set_typeface(default_properties,'宋体')
default_properties.find(qn('w:lang')).set(qn('w:eastAsia'),'zh-CN')
for style in styles:
 # 清除默认模板的标题装饰线，保持学位论文黑色标题样式。
 if style.name in ('Title','Subtitle'):
  for border in list(style._element.iter(qn('w:pBdr'))):border.getparent().remove(border)
for name in ['Normal','Body Text']:
 s=styles[name];set_typeface(s._element.get_or_add_rPr(),'宋体');s.font.size=Pt(12);s.paragraph_format.line_spacing=1.5;s.paragraph_format.first_line_indent=Pt(21);s.paragraph_format.space_after=Pt(0)
for name,size in [('Title',24),('Heading 1',16),('Heading 2',14),('Heading 3',12)]:
 s=styles[name];set_typeface(s._element.get_or_add_rPr(),'黑体');s.font.size=Pt(size);s.font.bold=True;s.font.color.rgb=RGBColor(0,0,0);s.paragraph_format.first_line_indent=Pt(0);s.paragraph_format.space_before=Pt(12);s.paragraph_format.space_after=Pt(12);s.paragraph_format.keep_with_next=True
styles['Heading 1'].paragraph_format.page_break_before=True;styles['Heading 1'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
for name in ['Caption','TOC Heading']:
 s=styles[name];set_typeface(s._element.get_or_add_rPr(),'宋体');s.font.size=Pt(12);s.font.color.rgb=RGBColor(0,0,0);s.font.italic=False;s.paragraph_format.first_line_indent=Pt(0);s.paragraph_format.line_spacing=1.15
# Match the reference Word document's chapter, section, and caption typefaces.
for name,size,spacing in [('Heading 1',16,5),('Heading 2',14,12),('Heading 3',12,6)]:
 s=styles[name];s.font.bold=False
 s.paragraph_format.space_before=Pt(spacing);s.paragraph_format.space_after=Pt(spacing)
 if name in ('Heading 1','Heading 3'):
  fonts=s.element.get_or_add_rPr().get_or_add_rFonts()
  for attr in ('ascii','hAnsi'): fonts.set(qn('w:'+attr),'黑体')
caption=styles.add_style('图摘',WD_STYLE_TYPE.PARAGRAPH)
caption.base_style=styles['Normal']
set_typeface(caption.element.get_or_add_rPr(),'黑体')
caption.font.size=Pt(12);caption.font.bold=False
caption.paragraph_format.first_line_indent=Pt(0)
caption.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
settings=D.settings.element;upd=OxmlElement('w:updateFields');upd.set(qn('w:val'),'false');settings.insert_element_before(upd,'w:compat','w:docVars','w:rsids','m:mathPr','w:themeFontLang','w:clrSchemeMapping');zoom=settings.find(qn('w:zoom'));zoom.set(qn('w:percent'),'100') if zoom is not None else None
settings.find(qn('w:themeFontLang')).set(qn('w:eastAsia'),'zh-CN')
D.core_properties.title='面向智能车辆的三维语义场景图构建与导航方法研究';D.core_properties.subject='三维语义场景图硕士论文修订稿';D.core_properties.author='';D.core_properties.keywords='nuScenes;KITTI;场景图;导航规划'
def font(run,size=12,bold=False):
 set_typeface(run._element.get_or_add_rPr(),'宋体');run.font.size=Pt(size);run.font.bold=bold
def textresolve(t):
 def repl(m):return '['+','.join(str(refmap[k]['number']) for k in m.group(1).split(';'))+']'
 return re.sub(r'\[@([^\]]+)\]',repl,t)
def para(t='',style=None):
 p=D.add_paragraph(style=style);p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY if style is None else p.alignment
 text=textresolve(t)
 if globals().get('chapter_number') in (3,4) and style is None:
  for i,part in enumerate(re.split(r'([A-Za-zφρ]+_[A-Za-z0-9]+)',text)):
   if i%2:
    base,index=part.split('_');p.add_run(base).italic=True;p.add_run(index).font.subscript=True
   elif part:p.add_run(part)
 else:p.add_run(text)
 if globals().get('front_mode',False) and style is None:
  p.paragraph_format.line_spacing=1.15
  for r in p.runs:font(r,10.5)
 return p
def field(p,code):
 r=p.add_run();a=OxmlElement('w:fldChar');a.set(qn('w:fldCharType'),'begin');b=OxmlElement('w:instrText');b.set(qn('xml:space'),'preserve');b.text=' '+code+' ';c=OxmlElement('w:fldChar');c.set(qn('w:fldCharType'),'end');r._r.extend([a,b,c])
def section(fmt=None,start=None):
 s=D.add_section(WD_SECTION_START.NEW_PAGE);s.header.is_linked_to_previous=False;s.footer.is_linked_to_previous=False
 if fmt:
  
  for oldpg in list(s._sectPr.findall(qn('w:pgNumType'))):s._sectPr.remove(oldpg)
  pg=OxmlElement('w:pgNumType');pg.set(qn('w:fmt'),fmt);pg.set(qn('w:start'),str(start or 1));s._sectPr.insert_element_before(pg,'w:cols','w:docGrid');p=s.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER;field(p,'PAGE')
 return s
# 封面不写作者身份与虚构学校声明。
for _ in range(3):para()
p=para('硕 士 学 位 论 文','Title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
for _ in range(2):para()
p=para('面向智能车辆的三维语义场景图\n构建与导航方法研究','Title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p=para('硕士论文初稿');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
for _ in range(3):para()
for t in ['分类号：____________    密级：____________','学号：____________','研究生姓名：____________','指导教师：____________','学科专业：____________','2026年12月']:
 p=para(t);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
section('lowerRoman',1)
bookmark_id=0
heading_names=[]
def heading(t,level):
 global bookmark_id
 p=para(t,'Heading '+str(level));bookmark_id+=1;a=OxmlElement('w:bookmarkStart');a.set(qn('w:id'),str(bookmark_id));a.set(qn('w:name'),'heading_'+str(bookmark_id));b=OxmlElement('w:bookmarkEnd');b.set(qn('w:id'),str(bookmark_id));p._p.insert(1 if p._p.pPr is not None else 0,a);p._p.append(b);heading_names.append((t,level,bookmark_id));return p
# 图表标题和表格均可编辑；不把表格嵌入为图片。
def table(key):
 v=T[key];p=para(v['title'],'图摘');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
 if key=='current_observation':p.paragraph_format.page_break_before=True
 tb=D.add_table(rows=1,cols=len(v['headers']));tb.autofit=False;tb.alignment=WD_ALIGN_PARAGRAPH.CENTER;width=14.64/len(v['headers'])
 widths=[width]*len(v['headers'])
 if key=='near20':widths[0]+=0.35;widths[1]-=0.35
 if key=='current_observation':widths[2]+=0.75;widths[0]-=0.25;widths[1]-=0.25;widths[3]-=0.25
 split_view_tables = {'interfaces', 'nuscenes_front_methods', 'nuscenes_multiview_main',
                      'vehicle_center_method', 'planning_map_constraints'}
 if key == 'depth_terms':widths=[2.4,2.46,2.46,2.46,2.46,2.4]
 elif key == 'motion_trace':widths=[1.55,2.05,2.25,3.35,3.35,2.09]
 elif key == 'qwen_examples':widths=[8.10, 3.03, 3.51]
 elif key == 'qwen_data':widths=[2.7, 2.28, 2.28, 3.42, 3.96]
 elif key == 'selection_pairs':widths=[4.52, 2.58, 2.58, 3.06, 1.9]
 elif key == 'route_proposals':widths=[1.55, 3.01, 3.96, 3.96, 2.16]
 elif key == 'interfaces':
  widths = [2.75, 3.90, 4.0, 3.99]
 elif key == 'nuscenes_front_methods':
  widths = [1.55, 3.55, 2.25, 1.55, 1.55, 1.12, 1.22, 1.85]
 elif key == 'nuscenes_multiview_main':
  widths = [1.55, 3.55, 2.35, 1.55, 1.55, 1.12, 1.22, 1.75]
 elif key == 'vehicle_center_method':
  widths = [3.85, 4.00, 4.00, 2.79]
 elif key=='kitti_tracking_main':widths=[3.55,1.56,2.12,1.48,1.48,1.29,1.58,1.58]
 elif key=='kitti_object_main':widths=[3.08,1.61,2.24,1.52,1.52,1.37,1.65,1.65]
 elif key=='current_observation':widths=[1.95,3.05,2.2,1.4,1.52,1.52,1.32,1.68]
 elif key=='qwen_candidate_choice':widths=[3.30,1.78,1.78,2.08,1.78,1.99,1.93]
 elif key=='appendix_qwen':widths=[3.15,2.04,1.79,2.04,1.79,2.04,1.79]
 elif key=='object_maintenance':widths=[6.1,2.04,2.04,1.66,2.8]
 elif key=='planning_map_constraints':widths=[4.04,2.6,2.55,2.8,2.65]
 elif key=='navigation_v5':widths=[2.20,2.40,2.18,3.04,2.56,2.26]
 elif key=='experiment_data':widths=[3.0,5.8,5.84]
 pr=tb._tbl.tblPr
 margins=OxmlElement('w:tblCellMar')
 for side in ['left','right']:
  item=OxmlElement('w:'+side);item.set(qn('w:w'),'44');item.set(qn('w:type'),'dxa');margins.append(item)
 pr.insert_element_before(margins,'w:tblLook')
 for c,w in zip(tb.columns,widths):c.width=Cm(w)
 for i,h in enumerate(v['headers']):tb.rows[0].cells[i].text=str(h);tb.rows[0].cells[i].width=Cm(widths[i])
 for row in v['rows']:
  for i,(c,t) in enumerate(zip(tb.add_row().cells,row)):c.text=str(t);c.width=Cm(widths[i])
 for ri,row in enumerate(tb.rows):
  pr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');pr.append(cant)
  if ri==0:
   rep=OxmlElement('w:tblHeader');pr.append(rep)
  for ci,cell in enumerate(row.cells):
   tcPr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
   for edge in ['top','left','bottom','right']:
    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single' if (edge=='top' and ri==0) or (edge=='bottom' and ri in [0,len(tb.rows)-1]) else 'nil');e.set(qn('w:sz'),'6' if ri==0 and edge=='bottom' else '12');borders.append(e)
   tcPr.append(borders)
   cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for p in cell.paragraphs:
    p.paragraph_format.keep_with_next=bool(ri+1<len(tb.rows) or v['note']);p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.line_spacing=1.15;p.paragraph_format.space_after=Pt(2.5);p.paragraph_format.space_before=Pt(2.5);p.alignment=WD_ALIGN_PARAGRAPH.CENTER if len(v["headers"])>3 or key=="qwen_examples" else WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:font(r,8.5 if len(v['headers'])>=8 else 9.5,ri==0 or [ri-1,ci] in v.get("bold_cells",[]))
 if key=='current_observation':
  for first in (1,5,9,13):
   c=tb.cell(first,0)
   for i in (first+1,first+2,first+3):tb.cell(i,0).text=''
   c=c.merge(tb.cell(first+3,0));c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for p in list(c.paragraphs)[1:]:p._p.getparent().remove(p._p)
 note_text = '注：'+v['note'] if v['note'] else ''
 if not note_text:return
 note=para(note_text,'Caption');note.paragraph_format.space_after=Pt(8)
 if note_text:
  note.paragraph_format.keep_together=True
  for r in note.runs:font(r,9.5)
 # 长路径允许在斜杠处换行。
 for r in note.runs:r.text=r.text.replace('/','/\u200b')
def figure(key,caption):
 metadata=F[key]
 p=para();p.paragraph_format.first_line_indent=Pt(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
 picture=p.add_run().add_picture(str(O/'figures'/Path(metadata['path']).name),width=Cm(14.6))
 if 'alt_text' in metadata:
  picture._inline.docPr.set('descr',metadata['alt_text'])
 p=para(caption,'图摘');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_together=True;p.paragraph_format.space_after=Pt(8)
 idx=list(F).index(key)+1
 a=OxmlElement('w:bookmarkStart');a.set(qn('w:id'),str(500+idx));a.set(qn('w:name'),'fig_'+str(idx));p._p.insert(1,a)
 b=OxmlElement('w:bookmarkEnd');b.set(qn('w:id'),str(500+idx));p._p.append(b)
equation_style=styles.add_style('公式',WD_STYLE_TYPE.PARAGRAPH)
equation_style.base_style=styles['Normal']
set_typeface(equation_style.element.get_or_add_rPr(),'宋体')
equation_style.font.size=Pt(12)
eq_fmt=equation_style.paragraph_format
eq_fmt.first_line_indent=Pt(0);eq_fmt.alignment=WD_ALIGN_PARAGRAPH.LEFT
eq_fmt.space_before=Pt(6);eq_fmt.space_after=Pt(6);eq_fmt.line_spacing=1.5
eq_fmt.keep_together=True
# 与参考文档“公式”样式一致，制表位随版心宽度设置。
eq_fmt.tab_stops.add_tab_stop(Cm(7.32),WD_TAB_ALIGNMENT.CENTER)
eq_fmt.tab_stops.add_tab_stop(Cm(14.64),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.MIDDLE_DOT)

def equation(line):
 expr,num=re.fullmatch(r'(.+?)　（([234]\.\d+)）',line[2:-2]).groups()
 p=D.add_paragraph(style='公式');p.add_run('\t');p._p.append(math_expression(expr));p.add_run('\t');font(p.add_run('('+num+')'))

def math_run(text):
 r=OxmlElement('m:r');t=OxmlElement('m:t');t.text=text;r.append(t);return r

def math_expression(text):
 root=OxmlElement('m:oMath');cursor=0
 pattern=r'([A-Za-z]+|Σ|Π|ρ|φ)_(\{[^}]+\}|\([^)]*\)|[A-Za-z0-9ℓ]+)'
 for match in re.finditer(pattern,text):
  if match.start()>cursor:root.append(math_run(text[cursor:match.start()]))
  sub=OxmlElement('m:sSub');base=OxmlElement('m:e');base.append(math_run(match.group(1)));idx=OxmlElement('m:sub');val=match.group(2)
  if val.startswith(('{','(')):val=val[1:-1]
  nested=math_expression(val)
  for child in list(nested):idx.append(child)
  sub.extend([base,idx]);root.append(sub);cursor=match.end()
 if cursor<len(text):root.append(math_run(text[cursor:]))
 return root

def render(lines):
 global chapter_number
 for line in lines:
  if not line.strip():continue
  if line.startswith('# 第'):chapter_number=int(line[3])
  if line.startswith('#'):
   lev=len(line)-len(line.lstrip('#'));h=heading(line[lev:].strip(),lev)
   if line.startswith('## 5.5 本章小结'):h.paragraph_format.page_break_before=True
  elif line.startswith('{{table:'):table(line[8:-2])
  elif line.startswith('{{figure:'):
   key,cap=line[9:-2].split('|',1);figure(key,cap)
  elif line.startswith('【图表预留｜'):
   p=para(line,'Caption')
   p.paragraph_format.space_before=Pt(6)
   p.paragraph_format.space_after=Pt(6)
   p.paragraph_format.left_indent=Pt(18)
   for r in p.runs:r.font.color.rgb=RGBColor.from_string('365B70')
  elif line=='{{references}}':
   for r in refs:
    p=para(f"[{r['number']}] {r['formatted']}");p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.first_line_indent=Pt(-18);p.paragraph_format.left_indent=Pt(18);p.paragraph_format.line_spacing=1.2;p.paragraph_format.space_after=Pt(6)
    for run in p.runs:font(run,10.5)
  elif line.startswith('$$'):
   equation(line)
  else:
   p=para(line)
   if line.startswith(('图3.1场景一中，20个','图3.4中','图3.7选取','图4.1给出','图5.2以','图5.4给出','图5.5按')):p.paragraph_format.keep_together=True
   if line.startswith(('图3.7按车型','图3.1场景一中，20个')):
    p.paragraph_format.keep_together=True;p.paragraph_format.keep_with_next=True
   if line.startswith(('图4.5对应','图4.6对应','图4.7对应','图4.8对应')):p.paragraph_format.keep_together=True
front,body=source.split('# 第1章',1);front_mode=True;render(front.splitlines());front_mode=False
# 目录页码来自转换后的PDF；重复构建直到稳定。
p=para('目 录','Heading 1')
entries=[]
for line in source.splitlines():
 match=re.match(r'^(#{1,3}) (.+)$',line)
 if match:
  entries.append((match.group(2).strip(),len(match.group(1))))
toc_start=D.add_paragraph();rr=toc_start.add_run();fc=OxmlElement('w:fldChar');fc.set(qn('w:fldCharType'),'begin');rr._r.append(fc);ins=OxmlElement('w:instrText');ins.text=' TOC \\o \"1-3\" \\h \\z \\u ';rr._r.append(ins);sep=OxmlElement('w:fldChar');sep.set(qn('w:fldCharType'),'separate');rr._r.append(sep)
for index,(title,level) in enumerate(entries):
 p=para()
 fmt=p.paragraph_format
 fmt.first_line_indent=Pt(0)
 fmt.left_indent=Pt((level-1)*14)
 fmt.line_spacing=Pt(16)
 fmt.space_after=Pt(1)
 fmt.keep_with_next=index+1<len(entries) and entries[index+1][1]>level
 fmt.tab_stops.add_tab_stop(Cm(14.64),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
 font(p.add_run(title+'\t'+str(pages.get(title,'—'))),10.5)
toc_end=D.add_paragraph();fc=OxmlElement('w:fldChar');fc.set(qn('w:fldCharType'),'end');toc_end.add_run()._r.append(fc)
p=para('图 目 录','Heading 1')
figpages=json.loads((O/'qa/figure_pages.json').read_text()) if (O/'qa/figure_pages.json').exists() else {}
for idx,(key,cap) in enumerate(re.findall(r'{{figure:(.*?)\|(.*?)}}',source),1):
 p=D.add_paragraph();fmt=p.paragraph_format;fmt.first_line_indent=Pt(0);fmt.line_spacing=Pt(21);fmt.space_after=Pt(0);fmt.tab_stops.add_tab_stop(Cm(14.6),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
 link=OxmlElement('w:hyperlink');link.set(qn('w:anchor'),'fig_'+str(idx));r=p.add_run(cap);font(r,10.5);link.append(r._r);p._p.append(link);font(p.add_run('\t'+str(figpages.get(key,1))),10.5)
section('decimal',1);s=D.sections[-1];h=s.header.paragraphs[0];h.alignment=WD_ALIGN_PARAGRAPH.CENTER;font(h.add_run('面向智能车辆的三维语义场景图构建与导航方法研究'),9)
render(('# 第1章'+body).splitlines())
D.save(O/'硕士论文初稿.docx');(O/'qa/headings.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2));print('docx generated',len(D.paragraphs),'paragraphs',len(D.tables),'editable tables',len(D.inline_shapes),'images')

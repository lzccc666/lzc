"""Render thesis Markdown + tables + figures + references to an A4 preview PDF via headless Chrome."""
from pathlib import Path
import html
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'sources/论文正文.md').read_text(encoding='utf-8')
tables = json.loads((ROOT / 'sources/tables.json').read_text(encoding='utf-8'))
figures = json.loads((ROOT / 'sources/figures.json').read_text(encoding='utf-8'))
refs = json.loads((ROOT / 'references/verified_references.json').read_text(encoding='utf-8'))
refmap = {r['id']: r for r in refs}


def resolve_refs(text: str) -> str:
    def repl(m):
        nums = ','.join(str(refmap[k]['number']) for k in m.group(1).split(';'))
        return f'[{nums}]'
    return re.sub(r'\[@([^\]]+)\]', repl, text)


def format_math_html(expr: str) -> str:
    escaped = html.escape(expr)
    pattern = r'([A-Za-z]+|Σ|Π)_(\{[^}]+\}|\([^)]*\)|[A-Za-z0-9]+)'
    def repl(m):
        val = m.group(2)
        if val.startswith(('{', '(')):
            val = val[1:-1]
        return f'{m.group(1)}<sub>{val}</sub>'
    return re.sub(pattern, repl, escaped)


def render_table(key: str) -> str:
    v = tables[key]
    ths = ''.join(f'<th>{html.escape(str(h))}</th>' for h in v['headers'])
    body_rows = []
    for row in v['rows']:
        tds = ''.join(f'<td>{html.escape(str(cell))}</td>' for cell in row)
        body_rows.append(f'<tr>{tds}</tr>')
    note_parts = []
    if v.get('note'):
        note_parts.append(str(v['note']))
    if v.get('source'):
        note_parts.append('数据来源：' + str(v['source']))
    note_html = f'<div class="table-note">注：{html.escape(" ".join(note_parts))}</div>' if note_parts else ''
    return (
        '<div class="table-block">'
        f'<div class="caption">{html.escape(v["title"])}</div>'
        f'<table><thead><tr>{ths}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'
        f'{note_html}'
        '</div>'
    )


def render_figure(key: str, caption: str) -> str:
    img_path = ROOT / 'figures' / Path(figures[key]['path']).name
    return (
        '<div class="figure-block">'
        f'<img src="{img_path.as_uri()}" alt="{html.escape(caption)}" />'
        f'<div class="caption">{html.escape(caption)}</div>'
        '</div>'
    )


def build_html() -> str:
    chunks = []
    # Cover
    chunks.append('''
    <div class="cover">
      <div class="cover-top">硕 士 学 位 论 文</div>
      <div class="cover-title">面向智能车辆的三维语义场景图<br/>构建与导航方法研究</div>
      <div class="cover-sub">硕士论文修订稿（预览版）</div>
      <div class="cover-meta">
        <div>分类号：____________ &nbsp;&nbsp; 密级：____________</div>
        <div>学号：____________</div>
        <div>研究生姓名：____________</div>
        <div>指导教师：____________</div>
        <div>学科专业：____________</div>
        <div>2026年12月</div>
      </div>
    </div>
    ''')

    # TOC from headings
    toc_items = []
    for line in source.splitlines():
        m = re.match(r'^(#{1,3}) (.+)$', line)
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip()
            toc_items.append(f'<div class="toc-item toc-l{lvl}">{html.escape(title)}</div>')

    front, body = source.split('# 第1章', 1)

    def render_section_lines(lines):
        out = []
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('#'):
                lev = len(line) - len(line.lstrip('#'))
                title = html.escape(resolve_refs(line[lev:].strip()))
                out.append(f'<h{lev}>{title}</h{lev}>')
            elif line.startswith('{{table:'):
                out.append(render_table(line[8:-2]))
            elif line.startswith('{{figure:'):
                key, cap = line[9:-2].split('|', 1)
                out.append(render_figure(key, cap))
            elif line.startswith('【图表预留｜'):
                out.append(f'<div class="placeholder">{html.escape(resolve_refs(line))}</div>')
            elif line == '{{references}}':
                out.append('<div class="references">')
                for r in refs:
                    out.append(f'<div class="ref-item">[{r["number"]}] {html.escape(r["formatted"])}</div>')
                out.append('</div>')
            elif line.startswith('$$') and line.endswith('$$'):
                out.append(f'<div class="equation">{format_math_html(line[2:-2])}</div>')
            else:
                out.append(f'<p>{html.escape(resolve_refs(line))}</p>')
        return '\n'.join(out)

    chunks.append('<div class="front-matter">' + render_section_lines(front.splitlines()) + '</div>')
    chunks.append('<div class="toc-page"><h1>目 录</h1>' + '\n'.join(toc_items) + '</div>')
    chunks.append('<div class="main-body">' + render_section_lines(('# 第1章' + body).splitlines()) + '</div>')

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>面向智能车辆的三维语义场景图构建与导航方法研究</title>
<style>
  @page {{
    size: A4;
    margin: 25.4mm 31.8mm;
  }}
  body {{
    font-family: "Noto Serif CJK SC", "SimSun", "Songti SC", "Times New Roman", serif;
    font-size: 12pt;
    line-height: 1.55;
    color: #111;
    margin: 0;
  }}
  .cover {{
    page-break-after: always;
    text-align: center;
    padding-top: 30mm;
  }}
  .cover-top {{
    font-family: "Noto Sans CJK SC", "SimHei", sans-serif;
    font-size: 24pt;
    font-weight: 700;
    margin-bottom: 24mm;
  }}
  .cover-title {{
    font-family: "Noto Sans CJK SC", "SimHei", sans-serif;
    font-size: 22pt;
    font-weight: 700;
    line-height: 1.45;
    margin-bottom: 10mm;
  }}
  .cover-sub {{
    font-size: 13pt;
    margin-bottom: 35mm;
  }}
  .cover-meta {{
    line-height: 2.2;
    font-size: 12pt;
  }}
  h1, h2, h3 {{
    font-family: "Noto Sans CJK SC", "SimHei", "Heiti SC", sans-serif;
    font-weight: 700;
    color: #000;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h1 {{
    font-size: 16pt;
    text-align: center;
    page-break-before: always;
    break-before: page;
    margin: 0 0 12pt 0;
  }}
  h2 {{
    font-size: 14pt;
    margin: 14pt 0 8pt 0;
  }}
  h3 {{
    font-size: 12pt;
    margin: 10pt 0 6pt 0;
  }}
  p {{
    text-indent: 2em;
    text-align: justify;
    margin: 0 0 4pt 0;
  }}
  .equation {{
    text-align: center;
    margin: 8pt 0;
    font-family: "Times New Roman", "Noto Serif CJK SC", serif;
    font-size: 11.5pt;
  }}
  .table-block {{
    margin: 10pt 0 12pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .caption {{
    text-align: center;
    font-size: 10.5pt;
    font-weight: 600;
    margin: 4pt 0 6pt 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9pt;
    line-height: 1.25;
    border-top: 1.5pt solid #000;
    border-bottom: 1.5pt solid #000;
  }}
  thead tr {{
    border-bottom: 0.75pt solid #000;
  }}
  th, td {{
    padding: 4pt 4pt;
    text-align: center;
    vertical-align: middle;
  }}
  th {{
    font-weight: 700;
  }}
  .table-note {{
    font-size: 8.5pt;
    line-height: 1.3;
    color: #222;
    margin-top: 4pt;
    word-break: break-all;
  }}
  .figure-block {{
    text-align: center;
    margin: 10pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .figure-block img {{
    max-width: 100%;
    height: auto;
  }}
  .placeholder {{
    font-size: 10pt;
    color: #365B70;
    background: #f4f8fa;
    border-left: 3pt solid #365B70;
    padding: 6pt 10pt;
    margin: 8pt 0;
  }}
  .toc-item {{
    font-size: 10.5pt;
    line-height: 1.5;
  }}
  .toc-l1 {{ font-weight: 700; margin-top: 4pt; }}
  .toc-l2 {{ padding-left: 14pt; }}
  .toc-l3 {{ padding-left: 28pt; }}
  .ref-item {{
    font-size: 10pt;
    line-height: 1.35;
    padding-left: 22pt;
    text-indent: -22pt;
    margin-bottom: 4pt;
    text-align: left;
  }}
</style>
</head>
<body>
{"".join(chunks)}
</body>
</html>'''


def main():
    out_pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / '硕士论文初稿_预览.pdf')
    html_path = ROOT / 'qa/preview.html'
    html_path.write_text(build_html(), encoding='utf-8')
    cmd = [
        '/usr/bin/google-chrome',
        '--headless=new',
        '--disable-gpu',
        '--no-sandbox',
        '--allow-file-access-from-files',
        f'--print-to-pdf={out_pdf}',
        '--print-to-pdf-no-header',
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print('PDF generated:', out_pdf, out_pdf.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()

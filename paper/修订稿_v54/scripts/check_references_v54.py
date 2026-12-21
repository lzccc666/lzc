"""检查已查证的题录、首次引文顺序及两种排版成品。"""
import csv,json,re,zipfile,unicodedata,collections
from pathlib import Path
from lxml import etree
import pymupdf as pdf
W=Path(__file__).resolve().parents[1]
refs=W/'references'
items=json.loads((refs/'verified_references.json').read_text())
old=json.loads((W.with_name('修订稿_v53')/'references/verified_references.json').read_text())
assert len(items)==len(old)+3==117
assert {z['id'] for z in old} == {z['id'] for z in items if z['previous']!='新增'}
with (refs/'逐条核验.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
assert len(items)==len(rows)==len({z['id'] for z in items})
for i,(r,z) in enumerate(zip(rows,items),1):
 assert int(r['v54序号'])==i==z['number'] and r['题名']==z['title'] and z['verified']
 assert z['title'] in z['formatted'] and str(z['year']) in z['formatted'] and re.fullmatch('[0-9a-f]{64}',z['sha'])
 assert r['来源链接']==z['evidence_url'] and r['来源链接'].startswith('https://')
def norm(x):
 return re.sub('[^a-z0-9一-龥]','',unicodedata.normalize('NFKC',x).lower())
assert len({(norm(z['title']),norm(z['authors'][0])) for z in items})==len(items)
source=(W/'sources/论文正文.md').read_text()
numbers={z['id']:z['number'] for z in items}
groups=[[numbers[k] for k in t.split(';')] for t in re.findall(r'\[@([^\]]+)\]',source)]
assert all(g==sorted(set(g)) for g in groups)
assert list(dict.fromkeys(n for g in groups for n in g))==list(range(1,len(items)+1))
with zipfile.ZipFile(W/'硕士论文初稿.docx') as archive:
 root=etree.fromstring(archive.read('word/document.xml'))
pars=[''.join(p.itertext()) for p in root.findall('./{*}body/{*}p')]
boundary=pars.index('参考文献')
bib=[p for p in pars[boundary+1:] if p.strip()]
assert bib==[f"[{z['number']}] {z['formatted']}" for z in items]
def citations(text):
 return [[int(i) for i in g.split(',')] for g in re.findall(r'\[(\d+(?:,\d+)*)\]',text)]
assert citations(''.join(pars[:boundary]))==groups
doc=pdf.open(W/'硕士论文初稿.pdf')
idx=next(p.number for p in doc if '参考文献' in p.get_text().splitlines() and p.number>70)
pdfbib=''.join(p.get_text() for p in doc[idx:])
assert citations(pdfbib)==[[i] for i in range(1,len(items)+1)]
assert citations(re.sub(r'\s+','',''.join(p.get_text() for p in doc[6:idx])))==groups
for z in items:assert norm(z['title']) in norm(pdfbib),z['number']
summary=dict(原有=len(old),新增=len(items)-len(old),保留总数=len(items),中文=sum(z['language']=='zh' for z in items),引文组数=len(groups),引用篇次=sum(map(len,groups)),未引用=0,无对应条目=0,正文与两种成稿编号一致=True,参考文献起始PDF页=idx+1,核验方式=dict(collections.Counter(z['method'] for z in items)))
(W/'qa/引文回查.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(summary)

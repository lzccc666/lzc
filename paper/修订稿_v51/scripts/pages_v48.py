import json,re,subprocess,sys
from pathlib import Path
pdf=Path('硕士论文初稿.pdf');norm=lambda t:re.sub(r'\s+','',t);pages=[p.splitlines() for p in subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True).split('\f') if p.strip()]; lines=[set(map(norm,p)) for p in pages];head=json.loads(Path('qa/headings.json').read_text()); figs=re.findall(r'{{figure:(.*?)\|(.*?)}}',Path('sources/论文正文.md').read_text());
def lookup(t):
 matches=[i for i,li in enumerate(lines) if norm(t) in li];assert len(matches)==1,(t,matches);return matches[0]
start=lookup('第1章 绪论');h={t:{'中文摘要':'i','ABSTRACT':'ii'}.get(t,lookup(t)-start+1) for t,l in head};f={k:lookup(t)-start+1 for k,t in figs};print('pages',len(pages),'chapter 1',start+1,'figures',list(f.values()));changed=False
for fname,val in [('page_map',h),('figure_pages',f)]:
 p=Path('qa/'+fname+'.json');changed |= not p.exists() or json.loads(p.read_text())!=val;p.write_text(json.dumps(val,indent=2,ensure_ascii=False)+'\n')
if changed:sys.exit(1)
for t,n in [*h.items(),*((t,f[k]) for k,t in figs)]:
 assert any(re.fullmatch(re.escape(norm(t))+r'\.{2,}'+str(n),line) for li in lines[3:start] for line in li),(t,n)
print(len(h),'headings and',len(figs),'figure pages verified')

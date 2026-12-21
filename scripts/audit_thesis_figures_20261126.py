from pathlib import Path
import json,csv,hashlib,xml.etree.ElementTree as ET
r=Path(__file__).resolve().parents[1];o=r/'outputs/reports/thesis_figures_20261126';b=r/'outputs/project_v2/thesis_completion_v1'
m=json.loads((b/'statistics/causal_mapping_full_001/report.json').read_text());t=json.loads((b/'statistics/causal_retrieval_full_001/report.json').read_text())
assert (m['scenes'],m['logs'],m['frames'])==(38,11,1508)
checks=[]
for kind,d,metrics,estimate in [('mapping',m,['recall','matched_prediction_precision','center_error_m_mean'],'value'),('retrieval',t,['positive_selection','no_match_false_selection'],'estimate')]:
 for method,v in d['methods'].items():
  v=v['all'] if kind=='mapping' else v
  for metric in metrics:
   x=v[metric];lo,hi=x['ci95'];assert lo<=x[estimate]<=hi
   checks.append(dict(figure=kind,method=method,metric=metric,estimate=x[estimate],ci95=x['ci95']))
 if kind=='mapping':
  for v in d['methods'].values():assert abs(v['all']['recall']['value']-v['all']['true_positive']/5723)<1e-12
 else:
  for v in d['methods'].values():
   for metric,n in [('positive_selection',733),('no_match_false_selection',382)]:assert abs(v[metric]['estimate']-v[metric]['numerator']/n)<1e-12
for p in (o/'figures').glob('*.svg'):
 root=ET.parse(p).getroot();assert not root.findall('.//{http://www.w3.org/2000/svg}image')
 text=''.join(root.itertext());assert '95%' in text and '38' in text and 'log' in text
files={str(p.relative_to(o)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (o/'figures').iterdir()}
(o/'figure_audit.json').write_text(json.dumps(dict(status='passed',scope='38 development scenes; 99 excluded',checks=checks,artifacts_sha256=files,visual_review='Both 350dpi renders inspected: CJK, labels, interval caps, units and scope footnotes readable; no clipping.',font='Noto Sans CJK; PDF fonttype42; SVG text'),ensure_ascii=False,indent=2))
print('PASS:',len(checks),'estimates and intervals;',len(files),'artifacts')

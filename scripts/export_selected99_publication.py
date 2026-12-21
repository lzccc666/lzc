"""Read-only publication gate; never invokes experiments or changes frozen protocols."""
import argparse,csv,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[1]
m=json.loads((r/'dataset/processed/nuscenes_selected99_single8_local_v1/manifest.json').read_text())
s=json.loads(a.evaluation.read_text())
assert s['complete'] is True, '评价未完成'
assert len(m['scenes'])==99
rows=s['bylog']; fields=['true_positive','truth','predictions','IDTP','GT_observations','prediction_observations','duplicate_nodes','error_sum_m']; seen=set()
for row in rows:
 key=(row['log'],row['method'],row['scope']);assert key not in seen;seen.add(key)
 for f in fields: assert isinstance(row['counts'][f],(int,float)) and row['counts'][f]>=0,(key,f)
 assert row['counts']['true_positive']<=min(row['counts']['truth'],row['counts']['predictions'])
methods={x['method'] for x in rows};scopes={x['scope'] for x in rows};logs={x['log'] for x in rows}
assert len(methods)>=6
assert len(rows)==len(methods)*len(scopes)*len(logs),'缺失配对log/方法/范围'
a.output.mkdir(parents=True,exist_ok=True)
with (a.output/'paired_log_counts.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['log','method','scope']+fields)
 for row in rows:w.writerow([row[k] for k in ['log','method','scope']]+[row['counts'][k] for k in fields])
(a.output/'validation.json').write_text(json.dumps(dict(source=str(a.evaluation),sha256=hashlib.sha256(a.evaluation.read_bytes()).hexdigest(),rows=len(rows),methods=sorted(methods),scopes=sorted(scopes),status='counts_validated; full-frame and sharedscan certification still required'),indent=2))

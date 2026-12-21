"""核验第五章来源、指令回放和成品中的指标字体。"""
from pathlib import Path
import json, math, gzip, lzma, hashlib
from collections import Counter
D=Path(__file__).resolve().parents[1]; P=D.parents[1]; S=D/'sources'
N=P/'outputs/results/nuscenes/validation/iterations'; Q=P/'outputs/results/qwen/validation/iterations'
read=lambda p:json.loads(p.read_text()); tables=read(S/'tables.json'); figures=read(S/'figures.json'); files=set()
def use(path):
    p=Path(path);files.add(p);return p
def match(key,rows):
    expected=tables[key]['rows']; assert expected==rows,(key,expected,rows)
raw=read(use(N/'structure_subset_development_navigation_20261209_v1/summary.json'))
summary=next(v for v in raw['selected99_relations']['retained']['conditions'] if v['method']=='S2_6' and v['scope']=='union6' and v['kind']=='geometry')
c=summary['counts']; t=c['TP']; scores=[round(f*100,2) for f in [2*t/(c['all_pred']+c['all_truth']),2*t/(c['resolved_pred']+c['conditional_truth']),t/c['corresponding_endpoint_pairs']]]
assert scores==[20.73,80.12,83.83] and c['corresponding_endpoint_pairs']-t==5825 and c['conditional_truth']-c['corresponding_endpoint_pairs']==1249
rel=raw['selected99_relations']['retained']
assert (rel['scenes'],rel['frames'],raw['selected99_relations']['retained_rows'])==(69,2750,2750)
assert (c['TP'],c['resolved_pred'],c['conditional_truth'])==(30195,38109,37269)
for points in read(S/'绘图数据_v52.json')['scenes'].values():
 assert set(points)==set(rel['scene_ids']) and all(y>x for x,y in points.values())
from zipfile import ZipFile
from lxml import etree
import pymupdf as fitz
from collections import defaultdict
report={'八方向F1':{'整图':scores[0],'两端配对':scores[1],'计数':c,'场景数':rel['scenes'],'帧数':rel['frames']}};nav=N/'thesis_unified_20261215_v2';lang=Q/'thesis_route_intents_20261215_v1';cons=Q/'thesis_category_consistency_20261215_v1';protocol=read(use(lang/'protocol.json'));answers=read(use(lang/'replay.json'))['items'];summary=read(use(nav/'summary.json'));assert Path(protocol['model']).name==summary['model']=='Qwen2-VL-2B-Instruct';assert all(summary['matched_original_trajectories'].values()) and len(summary['matched_original_trajectories'])==6
for i in range(3,9):
 tag='4.'+str(i);v=next(x for x in figures.values() if x['caption'].startswith('图'+tag+' '));assert v['model_input']==answers[tag] and Path(v['replay'])==use(nav/(tag+'.json'))
with gzip.open(use(nav/'approach.jsonl.gz'),'rt')as fp:tasks=list(map(json.loads,fp))
assert len(tasks)==67 and all(z['qwen_used'] and z['model_input']==answers[z['task_id']] for z in tasks)
counts={k:sum(bool(z[k]) for z in tasks) for k in summary['counts']};assert counts==summary['counts'] and list(counts.values())==[15,15,15,14,9];report['接近任务']=counts
route=read(nav/'4.3.json');r=route['result'];assert r['correct_clear_near_route']and r['task_id']=='reference:scene-0386-main-06'and len(r['predicted_rows'])==113
for row,seq in zip(tables['route_proposals']['rows'],route['attempt_states']):
 t=r['selected'];dist=math.hypot(*[max(0,abs(seq[-1][k]-t['center'][i])-t['extent'][i]/2)for i,k in enumerate('xy')]);assert row[3]==f'{dist:.3f}'
graph=read(use(Q/'thesis_graph_replay_20261215_v1/summary.json'));assert [(z['all']['correct'],z['all']['negative_selected'])for z in [graph[k]for k in ('rule_retrieval','model_retrieval','rule_confirmation','model_confirmation')]]==[(221,221),(204,168),(61,16),(60,18)]
sc=read(use(N/'selected69_range50_20261210_v1/by_scene.json'));maintenance=raw['object_maintenance'];subset=maintenance['retained'];assert [len(sc),maintenance['all']['scenes'],subset['scenes'],subset['frames'],subset['logs']]==[69,38,25,994,9];assert set(subset['scene_ids'])==set(sc)&set(maintenance['all']['scene_ids']);report['表5.10场景']=subset['scene_ids'];
for row,k in zip(tables['object_maintenance']['rows'],['without_dynamic_maintenance','without_short_term_expiry','full']):
 z=subset['conditions'][k];assert row[1:]==[f"{100*z[key]:.2f}"for key in ['precision','recall','F1']]+[f"{z['center_error_m_mean']:.3f}"]
rows=defaultdict(list);bad=[];cases=use(P/'outputs/project_v2/thesis_completion_v1/ablations/map_constraints_dev_full_001/cases.jsonl')
for x in map(json.loads,cases.open()):
 if x['scene'] in raw['excluded_scene_ids']:continue
 e=x['evaluation'];rows[x['condition']].append(x)
 if x['condition']=='lane_direction_connection' and e['path_generated'] and not e['full_lane_legal']:
  a=e['independent_lane_audit'];assert len(a['illegal_transitions'])==1 and not a['direction_violation_count']and not a['reverse_count'];bad.append([x['scene'],x['frame_idx'],x['query_index'],a['illegal_transitions']])
keys=set();new=N/'thesis_lane_transitions_20261215_v1';audit=N/'thesis_continuous_audit_20261215_v1';camera=N/'thesis_compensated_cameras_20261215_v1';ids=lambda v:(v['scene'],v['frame_idx'],v['query_index'],v['condition']);updated={ids(z):z for z in map(json.loads,gzip.open(use(new/'cases.jsonl.gz'),'rt'))};independent={ids(z):z for z in map(json.loads,gzip.open(use(audit/'audit.jsonl.gz'),'rt'))};assert len(updated)==286 and len(independent)==139
for key,row in zip(['drivable_area','lane_area','lane_direction','lane_connection','lane_direction_connection'],tables['planning_map_constraints']['rows']):
 z=rows[key];assert len(z)==143;keys.add(tuple(sorted((v['scene'],v['frame_idx'],v['query_index'],v['target_instance'])for v in z)));gen=sum(bool(v['evaluation']['path_generated'])for v in z);ok=sum(bool(v['evaluation']['full_lane_legal'])for v in z)
 if key.endswith('connection'):
  for v in z:
   item=updated[ids(v)];assert all(item[k]==v[k]for k in ['target_instance','common_start','common_goal','context']);old=v['planner'];assert item['replanned']==bool(old['path']and len(old['path'])!=len(old['planner_lane_trace']));assert item['generated']==bool(old['path']);assert item['generated']==(ids(v)in independent)
   if item['generated']:assert item['legal']==independent[ids(v)]['audit']['valid']
  ok=sum(t['audit']['valid'] for t in independent.values()if t['condition']==key)
 assert row[1:]==[gen,f'{gen/143*100:.2f}',ok,f'{ok/gen*100:.2f}']
assert len(keys)==1 and len(bad)==3;report['原版未通过衔接复核']=bad;report['二次搜索']=read(use(new/'summary.json'))['counts'];report['独立复核']=read(use(audit/'summary.json'))['results'];assert report['独立复核']['lane_direction_connection']=={'generated':60,'passed':60}
by_scene=read(use(camera/'by_scene.json'));assert set(by_scene)==set(sc);data=read(use(camera/'summary.json'));assert len(read(use(camera/'by_log.json')))==35;report['各相机配置调整次数']=data['adjusted'];assert sum(1 for x in gzip.open(use(camera/'frames.jsonl.gz')))==2750
for line,(dist,k) in zip(tables['nuscenes_multiview_main']['rows'],[(d,m)for d in [50,20]for m in ['S2_1','S2_3','S2_6','current']]):
 key=f'{dist}_{k}';v=sum((Counter(z[key])for z in by_scene.values()),Counter());n=v['true_positive'];g=v['truth'];m=v['predictions'];idf=2*v['IDTP']/(v['GT_observations']+v['prediction_observations']);assert v['frames']==2750 and line[2:]==[f'{n}/{g}',*[f'{100*x:.2f}' for x in (n/m,n/g,2*n/(g+m),idf)],f"{v['error_sum_m']/n:.3f}"]
for a,b in [(6,6),(7,7)]:
 r=tables['nuscenes_multiview_main']['rows'][b];v=tables['current_observation']['rows'][a];assert r[2:6]==[v[2],*v[4:7]]and r[-1]==v[-1]
assert tables['qwen_examples']['headers']==['驾驶指令','行驶动作','查询对象'];assert all(len(row)==3 for row in tables['qwen_examples']['rows'])
baseline=read(use(Q/'qwen_navigation_scope_20261209_v1/summary.json'))['real_graph']['variants'];tab=tables['qwen_candidate_choice']['rows']
for key,row in zip(['base','old_adapter','new_adapter','input_only_rule_v2','qwen_choice_with_evidence_gate','qwen_intent_graph_v3'],tab):
 z=baseline[key]['retained']['ranking'];n=z['ordinary_covered_target_correct'];assert row[1:]==[z['target_correct'],n,f'{100*n/18:.2f}',z['true_no_match_selected'],z['controlled_fault_selected'],z['valid']]
check=read(use(cons/'summary.json'));pairs=list(map(json.loads,use(cons/'paired.jsonl').open()));assert len(pairs)==99;assert len({x['sample_id']for x in pairs})==99
for k,m,n in [('base',13,12),('checked',15,15)]:
 z=[x[k]for x in pairs];assert sum(bool(v['target_correct'])for v in z)==m and sum(bool(v['selected_nonnull']) for v in z if v['stratum']=='ordinary_missing')==n
assert tab[-1][1:]==[15,15,'83.33',3,0,99];report['类别核对']=check['groups']
with ZipFile(D/'硕士论文初稿.docx')as z: root=etree.fromstring(z.read('word/document.xml'))
report['加粗单元格']={};pdf=fitz.open(D/'硕士论文初稿.pdf');compact=lambda s:''.join(s.split());txt=compact(''.join(p.get_text()for p in pdf));assert not any(w in txt for w in ['只输出当前帧','六组均没有','Qwen3-1.7B','338号小汽车','自由空间组']);assert '输出当前帧获得测量的节点' in txt
for t,xml in zip(tables.values(),root.findall('.//{*}tbl'),strict=True):
 if not t.get('bold_cells'):continue
 expected=t['bold_cells'];got=[];title=t['title'];pages=[i for i,p in enumerate(pdf)if compact(title)in compact(p.get_text())];assert len(pages)==1 and compact(t['note'])in compact(pdf[pages[0]].get_text()),title
 for i,row in enumerate(xml.findall('./{*}tr')[1:]):
  for j,cell in enumerate(row.findall('./{*}tc')):
   if any(x.get('{'+x.nsmap['w']+'}val','1') not in ('0','false') for x in cell.findall('.//{*}rPr/{*}b')):got.append([i,j])
 assert sorted(got)==sorted(expected),title;report['加粗单元格'][title]=len(got)
report['输入指纹']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(files)};(D/'qa/实验及表格核验_v52.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');print('轨迹、F1、地图约束、场景交集、目标选择复算、各表同页与Word加粗核验通过',sum(report['加粗单元格'].values()))

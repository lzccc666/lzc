"""逐项核对三任务原答、场景图检索及道路回放，按原比例排入三个真实裁剪。"""
import sys,json,gzip,hashlib,tarfile
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parents[1];S=D/'sources';P=D.parents[1];sys.path.insert(0,str(P));C=P/'conceptgraph';Q=P/'outputs/results/qwen/validation/iterations';N=P/'outputs/results/nuscenes/validation/iterations';T=P/'dataset/qwen/structured_supervision_history';F=P/'outputs/project_v2/thesis_completion_v1/main_experiments/fair_three_task_full_validation_001';scope=Q/'qwen_navigation_scope_20261209_v1'
from conceptgraph.completion.semantic_contract import build_completion_prompt,validate
sha=lambda buf:hashlib.sha256(buf).hexdigest();read=lambda p:json.loads(p.read_text()); rows=lambda p:map(json.loads,p.open());sources={}
def record(p):sources[str(p)]=sha(p.read_bytes());return p
release=read(record(F/'release.json')); data=read(record(scope/'summary.json')); tag=release['prompt_profile'];assert tag=='completion_v3'
with tarfile.open(record(F/'source_snapshot.tar.gz')) as arc:
 for filename in ['completion/semantic_contract.py','completion/semantic_evaluation.py','vlm/qwen_semantic_delegate.py']:
  assert arc.extractfile('conceptgraph/'+filename).read()==record(C/filename).read_bytes()
keep={r['sample_id'] for r in rows(record(scope/'sample_scope.jsonl')) if not r['removed'] and r['cohort']=='three_task_603'}
items={r['sample_id']:r for r in rows(record(T/'structured_supervision_002/validation.jsonl')) if r['sample_id'] in keep};assert len(items)==500
fields='target_categories target_colors anchor_categories anchor_colors relation prefer_nearest prefer_front excluded_categories excluded_colors requires_static'.split()
imgs={};dist=Counter();details={}
for k,r in items.items():
 assert sha(build_completion_prompt(r['task'],r,tag).encode())==release['input_prompt_hashes'][k]
 if r['task']=='object_attributes':
  path=T/'structured_supervision_001/crops'/(k+'.png');assert sha(path.read_bytes())==r['crop_sha256'];imgs[k]=path
  dist[r['response']['object_tag']]+=1;details[k]=dict(detector=r['metadata']['detection_label'],reference=r['response']['object_tag'],file=str(path),sha256=r['crop_sha256'],output={})
assert len(imgs)==140 and dist=={'car':97,'truck':21,'pedestrian':21,'bus':1};stats={}
for config in release['variants']:
 name=config['name'];answers={v['sample_id']:v['envelope'] for v in rows(record(F/name/'raw_records.jsonl')) if v['sample_id'] in keep};assert answers.keys()==items.keys();scores=Counter();pairs=Counter()
 for k,r in items.items():
  task=r['task'];env=answers[k];v=validate(task,env['raw_output'],allowed_candidate_ids=r.get('candidate_ids'));pred=v.normalized_output or {};valid=v.valid and env['used_qwen'] and not env['fallback_used'];ref=r['response']
  if task=='object_attributes':
   assert valid;ok=pred['object_tag']==ref['object_tag'];x=details[k];x['output'][name]=pred['object_tag'];pairs[x['detector']==x['reference'],ok]+=1
  elif task=='query_parse':ok=all(pred.get(f)==ref[f] for f in fields)
  else:ok=pred.get('selected_node_id') in r['acceptable_node_ids']
  scores[task]+=int(valid and ok)
 assert all(data['three_task']['variants'][name][t]['kept_correct']==n for t,n in scores.items());counts=[pairs[a,b] for a,b in [(1,1),(1,0),(0,1),(0,0)]];stats[name]=dict(scores=scores,retained=counts[0],lost=counts[1],corrected=counts[2],still_wrong=counts[3]);print(name,dict(scores),counts)
assert [(stats['new_adapter_seed'+str(i)]['retained'],stats['new_adapter_seed'+str(i)]['corrected']) for i in [17,29,43]]==[(120,8),(120,9),(120,14)]
nav=read(record(N/'structure_subset_development_navigation_20261209_v1/summary.json'));audit={}
for mode in ['retrieval','confirmation']:
 allids=set();scenes=nav[mode]['retained']['scene_ids']
 for scene in scenes:
  for r in rows(N/f'nu_task_selected99_20261126_{mode}_local_v1'/scene/'method_predictions.jsonl'):
   if r['method']!='S2_6':continue
   assert r['inference']['Qwen_calls']==0 and r['inference']['motion_filter_applied']==(mode=='confirmation');allids.add(r['task_id'])
 assert len(allids)==1944;audit[mode]={'tasks':len(allids),'Qwen_calls':0,'unique_scenes':len(scenes),'task_sha256':sha('\n'.join(sorted(allids)).encode())}
assert audit['retrieval']['task_sha256']==audit['confirmation']['task_sha256']
follow=read(record(P/'outputs/reports/chapter4_follow_alternative_20261212/follow_scene-0193_f04.json'));assert follow['model_id']=='Qwen/Qwen3-1.7B' and follow['identity_matched'] and follow['original_full_states_matched'] and follow['selected_node_id']=='track-00000011';assert follow['language_model_output']['intent']==dict(action='follow_vehicle',target_category='vehicle',lane_relation='same_lane',direction='ahead',rank=None)
for name in ['completion/vehicle_frontend.py','completion/semantic_dataset.py','scenegraph/node_motion_unified_20261125.py','navigation/single8_task_20261125.py','navigation/follow_graph_20261211.py','vlm/qwen_navigation_intent.py','navigation/follow_rule_20261124.py','navigation/navstage2_20261124.py']:record(C/name)
paired=read(record(N/'selected69_regression_20261209_v1/summary.json'))['paired_ego20'];assert [r['count'] for r in paired]==[417,6525]
variants=['base','old_adapter','new_adapter','input_only_rule_v2','qwen_choice_with_evidence_gate','qwen_intent_graph_v3'];tests=[data['real_graph']['variants'][k]['retained']for k in variants];assert tests[-1]['language_seen_regression']['fields']['action']==14
r=read(record(Q/'qnext_20261124_comparison_v1/registration.json'));assert r['train_rows']==40
keys=['scene-0102-f012-d000','scene-0095-f000-d001','scene-0098-f016-d001'];assert [(details[k]['detector'],details[k]['output']['new_adapter_seed43'],details[k]['reference'])for k in keys]==[('car','car','car'),('bus','truck','truck'),('truck','bus','bus')]
tables=read(record(S/'tables.json'))
for row,v in zip(tables['qwen_candidate_choice']['rows'],tests,strict=True):
 rank=v['ranking'];lang=v['language_seen_regression']
 assert row[1:]==[v['ordinary_positive_correct'],v['ordinary_covered_correct'],v['true_no_match_wrong_selection'],v['controlled_fault_wrong_selection'],rank['valid'],lang['exact_correct'] if lang['total'] else '—']
conditions=nav['map_ablation']['retained']['conditions']
for row,key in zip(tables['planning_map_constraints']['rows'],'free_space drivable_area lane_area lane_direction lane_connection lane_direction_connection'.split(),strict=True):
 v=conditions[key];assert row[1:]==[v['route_generated'],format(100*v['route_generated_rate'],'.2f'),v['full_lane_legal'],format(100*v['full_lane_legal_among_routes'],'.2f')]
groups=Counter(r['controlled_fault'] for r in rows(record(P/'dataset/qwen/qnext_20261124_v1/validation_full.jsonl')) if r['scene_id'] not in nav['excluded_scene_ids'])
assert groups=={None:66,'insufficient_evidence':11,'stale_information':11,'conflicting_information':11}
with gzip.open(record(Path(tables['route_proposals']['source'])),'rt') as f:
 plans=[r['arms']['baseline'] for r in map(json.loads,f) if r['scene'] not in nav['excluded_scene_ids']]
assert len(plans)==67 and not any(r['qwen_used'] for r in plans) and sum(r['correct_clear_near_route'] for r in plans)==9
case=next(r for r in plans if r['scene']=='scene-0394' and r['frame_idx']==16)
assert case['selected_node_id'].endswith('338') and len(case['semantic_candidates'])==1
report=dict(experiments={'candidate_selection':groups,'map_conditions':conditions,'route_tasks':len(plans),'route_Qwen_calls':0,'case':case['task_id']},models=stats,all_crops=details,frequency=dist,figure=keys,rules=audit,follow={k:follow[k] for k in ['task_id','model_id','selected_node_id','language_model_output']},paired=paired,sources=sources);(S/'语义实验逐条复核_v49.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if '--draw' not in sys.argv:sys.exit(0)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from PIL import Image
font=Path.home()/'.local/share/fonts/SimSun.ttf';fontManager.addfont(font);mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'pdf.fonttype':42,'font.size':9.6,'text.color':'#162d38'})
fig=plt.figure(figsize=(5.75,148/72));ax=fig.add_axes([0,0,1,1],xlim=(0,414),ylim=(0,148));ax.axis('off');cn={'bus':'公交车','car':'小汽车','truck':'货车'}
for i,k in enumerate(keys):
 x=105+i*124;im=Image.open(imgs[k]);w,h=im.size;s=min(116/w,78/h);ax.imshow(im,extent=(x-w*s/2,x+w*s/2,106-h*s/2,106+h*s/2),aspect='auto',interpolation='antialiased');v=details[k];a,b,c=v['detector'],v['output']['new_adapter_seed43'],v['reference'];
 for j,t in enumerate([a,b,c]):ax.text(x,51-19*j,cn[t],color='#153141' if j!=1 else '#165c7d',ha='center',va='center',fontsize=10)
for j,l in enumerate(['检测类别','复核类别','标注类别']):ax.text(1,51-19*j,l,ha='left',va='center',fontsize=9.5)
for y in [61,3]:ax.plot([1,411],[y,y],lw=.75,color='#5a707a')
file=D/'figures/图5.6_车辆类别复核';fig.savefig(str(file)+'.png',dpi=420);fig.savefig(str(file)+'.pdf');plt.close(fig)

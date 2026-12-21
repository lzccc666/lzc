from pathlib import Path
import json,math,re
D=Path(__file__).resolve().parents[1];P=D.parents[1];N=P/'outputs/results/nuscenes/validation/iterations';Q=P/'outputs/results/qwen/validation/iterations';nav=N/'thesis_unified_20261215_v2';read=lambda p:json.loads(p.read_text());T=read(D.parent/'修订稿_v49/sources/tables.json');g=Q/'thesis_graph_replay_20261215_v1/summary.json';c=Q/'thesis_category_consistency_20261215_v1/summary.json';replay=Q/'thesis_route_intents_20261215_v1/replay.json'
T['qwen_examples']['source']=str(replay);r=read(nav/'4.3.json');b=r['result'];target=b['selected'];rows=[]
for tag,a,j in zip('AB',r['attempt_states'],b['planning_attempts']):
 z=j['proposal'];dist=math.hypot(*[max(0,abs(a[-1][k]-target['center'][i])-target['extent'][i]/2)for i,k in enumerate('xy')]);rows.append([tag,'%.2f'%z['map_length_m'],'%.3f'%z['distance_to_predicted_target_m'],'%.3f'%dist,'是' if j['independently_verified'] else '否'])
T['route_proposals'].update(headers=['候选点','沿车道距离/m','候选点距目标框/m','停车后距目标框/m','是否选用'],rows=rows,source=str(nav/'4.3.json'),note='沿车道距离按中心线量取。停车后计算后轴中心至目标框的最短距离。')
T['nuscenes_multiview_main']['note']='各组均在六相机联合视域内评价。前三种配置输出完整场景图，最终输出使用当帧有测量的节点，并对符合条件的小汽车进行中心补偿。'
rows=[]
for mode,condition in [('retrieval','普通检索'),('confirmation','静止确认')]:
 for model,name in [('rule','固定规则'),('model','Qwen2-VL')]:
  z=read(g)[model+'_'+mode]['all'];n=z['negative']-z['negative_selected'];rows.append([condition,name,z['correct'],n,'%.2f'%(100*n/z['negative']),z['pending_selected']])
T['navigation_v5'].update(title='表5.4 静止确认前后的目标选择结果',headers=['检索条件','解析方式','有目标时\n选对/608','无目标时\n正确拒绝/1276','正确拒绝率\n(%)','待定时\n选出/60'],rows=rows,source=str(g),note='正确拒绝指场景中没有满足指令的目标时，系统未返回对象。待定任务单独统计。')
T['planning_map_constraints']['rows'].pop(0);T['planning_map_constraints']['note']='各组的起点和目标相同。生成率按143条任务计算，通过率按各组已生成的路线数计算。连接指车道间的有向衔接关系。'
t=T['qwen_candidate_choice'];rows=[r[:3]+['%.2f'%(100*r[2]/18)]+r[3:6]for r in t['rows']];z=read(c)['groups']['checked'];n=z['ordinary_covered']['target_correct'];rows.append(['图查询＋类别核对',n+z['ordinary_missing']['target_correct'],n,'%.2f'%(100*n/18),z['true_no_match']['selected_nonnull'],z['controlled_fault']['selected_nonnull'],sum(x['schema_valid'] for x in z.values())]);t.update(title='表5.9 道路场景图上99条指令的目标选择结果',rows=rows,headers=['方案','有目标\n选对/55','候选内\n选对/18','候选内\n正确率/%','无目标\n误选/11','证据不足\n误选/33','格式有效\n/99'],source=[t['source'],str(c)],note='候选内的18条是55条有目标指令的子集。末行在意图解析和图查询之间增加类别核对，使用同一批指令复算。')
for k,idx in [('object_maintenance',[1,2,0]),('kitti_tracking_main',[0,1,2,3,6,4,5]),]:
 t=T[k];t['rows']=[t['rows'][i]for i in idx]
def mark(k,groups,first,low=(),skip=()):
 t=T[k];cells=[]
 for start,stop in groups:
  for j in range(first,len(t['headers'])):
   if j in skip:continue
   vals={i:float(m[0])for i in range(start,stop) if(m:=re.match(r'[\d.]+',str(t['rows'][i][j])))}
   if len(vals)<2:continue
   best=(min if j in low else max)(vals.values());cells.extend([i,j]for i,v in vals.items()if v==best)
 t['bold_cells']=cells
mark('nuscenes_front_methods',[(0,3),(3,6)],2,[7]);mark('nuscenes_multiview_main',[(0,4),(4,8)],2,[7]);mark('navigation_v5',[(0,2),(2,4)],2,skip=[5]);mark('planning_map_constraints',[(0,5)],1);mark('kitti_object_main',[(0,2),(2,4)],2,[6,7]);mark('kitti_tracking_main',[(0,4),(5,7)],2,[6]);mark('appendix_qwen',[(0,5)],1);mark('qwen_candidate_choice',[(0,7)],1,[4,5]);mark('object_maintenance',[(0,3)],1,[4])
# 用同一批逐场景计数补全四组输出消融。
from collections import Counter
src=N/'selected69_range50_20261210_v1/by_scene.json';scenes=read(src);rows=[]
for dist,scope in [('20 m','union6_ego20'),('全距离','union6_full')]:
 for cat,kind in [('小汽车','car'),('全类别','all')]:
  for typ,arm,name in [('complete','baseline','完整场景图'),('current','baseline','当帧观测'),('current','compensated','当帧观测＋补偿')]:
   c=sum((Counter(z['center'][typ][scope][kind][arm]['counts'])for z in scenes.values()),Counter());n=c['tp'];g=c['gt'];m=c['pred'];rows.append([dist+'\n'+cat,name,f'{n}/{g}',m,f'{100*n/m:.2f}',f'{100*n/g:.2f}',f'{200*n/(m+g):.2f}',f"{c['error_m']/n:.3f}"])
T['current_observation'].update(rows=rows,source=str(src),note='当帧观测包括新建和再次观测的节点。补偿指小汽车中心补偿。');mark('current_observation',[(0,3),(3,6),(6,9),(9,12)],2,[7],[3]);(D/'sources/tables.json').write_text(json.dumps(T,ensure_ascii=False,indent=2)+'\n')

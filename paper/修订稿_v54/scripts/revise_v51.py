from pathlib import Path
from collections import Counter
import re, json, hashlib
D=Path(__file__).resolve().parents[1];P=D.parents[1];S=D/'sources';O=D.parent/'修订稿_v50/sources';N=P/'outputs/results/nuscenes/validation/iterations';C=N/'thesis_compensated_cameras_20261215_v1';L=N/'thesis_lane_transitions_20261215_v1';A=N/'thesis_continuous_audit_20261215_v1';read=lambda p:json.loads(p.read_text());save=lambda p,v:p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');T=read(O/'tables.json');F=json.loads((O/'figures.json').read_text().replace('修订稿_v50','修订稿_v51'));lines=(O/'论文正文.md').read_text().splitlines()
def put(n,v):lines[n-1]=v
def sub(n,a,b):assert a in lines[n-1],a;put(n,lines[n-1].replace(a,b))
t=T['qwen_examples'];t.update(title='表4.2 驾驶指令对应的行驶动作与查询对象',headers=t['headers'][:3],rows=[r[:3]for r in t['rows']]);sub(575,'图4.3要求接近一辆静止的小汽车。其余五项任务见表4.2，表中分别列出需要查询的对象和需要计算的位置。','图4.3的任务是驶近一辆静止的小汽车并停车。表4.2列出其余五条指令对应的行驶动作和查询对象。')
sub(731,'图4.3给出了scene-0386第6帧的目标接近过程。','图4.3对应scene-0386第6帧。驾驶员要求驶近前方停着的小汽车，在附近停车。Qwen2-VL提取出“接近静止目标”这一动作和“小汽车”这一类别，程序据此查询场景图。');F['navigation_route']['caption']='图4.3 驶近前方静止小汽车并停车的规划结果';put(735,'{{figure:navigation_route|'+F['navigation_route']['caption']+'}}')
sub(693,'车道重合处允许在同一栅格改变车道编号，此时仅改变所属车道。回溯路径时合并连续重复的坐标，同时保留车道编号序列供检查。','在两段车道的重叠区域，同一位置可以对应多个车道编号。启用连接约束时，程序检查回溯得到的栅格坐标及车道编号序列。若两个连续状态的位置相同而车道编号不同，则在相同起终点间重新搜索，要求每一步均移至相邻栅格。')
sub(699,'仅改变车道编号而位置不变时，没有可归一化的位移向量，此时检查两条车道的连接条件。','重新搜索时，车道编号随位置一同更新，因而每次跨段移动都有明确的行驶方向。')
sub(703,'每次搜索最多扩展30000个状态','每次搜索的时间上限为3 s，最多扩展30000个状态');
sub(823,'据此计算关系F1。','汇总全部场景中满足端点配对条件的预测边、标注边和正确关系数，计算八方向关系的F1。')
put(851,'以图3.7为例，先确定摩托车1和小汽车1各自对应的标注对象，再比较预测与标注中小汽车相对摩托车的方位。对两端对象均已配对的关系，按第5.2节的计算方法汇总69个场景的结果。在六相机全距离视域内，八方向关系的F1为80.12%。')
put(839,'表5.3的四组结果均按第3.1节的方法对满足条件的小汽车进行中心补偿。前三组输出完整场景图，包括本帧获得测量的节点和仍在保留期内的历史节点。后两组共用同一套六相机跟踪结果，区别在于第四组输出当前帧获得测量的节点，包括新建节点和本帧再次观测到的已有节点。')
sub(843,'59.08%','59.10%');sub(843,'六相机采用最终输出后','六相机仅输出当前帧有测量的节点时');sub(847,'右端将最终输出与同一批标注配对。','右端将当前帧有测量的节点与同一批标注配对。两端均采用中心补偿。')
sub(869,'30条和51条','30条和54条');put(871,'同时考虑车道、方向和连接关系时，143条任务中有60条生成路线，生成率为41.96%。其中5条路线在首次搜索时出现了栅格位置不变而车道编号改变的情况。按第4.4.1节的方法重新搜索后，车道切换均发生在相邻栅格之间。将60条路线沿车道边界分段，逐段复核行驶方向和车道连接关系，60条均通过检查，通过率为100%。')
put(935,'表5.11将节点输出范围与车辆中心补偿分开比较。以第3.3节的scene-0916第14帧为例，完整场景图包含65个活动节点，其中42个在该帧取得测量，另23个沿用历史记录。“仅当前帧”选取这42个节点，保留其原有编号和历史观测。在两种输出范围内，分别统计补偿前后的结果。')
sub(939,'图5.8中，20 m内完整场景图有18431次预测未与当帧标注配对，当帧输出为7341次。','图5.8比较两组均采用中心补偿时的预测构成。20 m内，完整场景图中有18421次预测未与当帧标注配对，仅当前帧输出中有7331次。');sub(941,'44.18%升至65.27%','44.20%升至65.30%');sub(949,'在输出时选取当帧有测量的节点，重复预测和其他未配对预测合计减少11090次。进一步补偿小汽车中心后，全类别建图F1达到73.59%。','在相同的中心补偿条件下，输出当帧有测量的节点，重复预测和其他未配对预测合计减少11090次，全类别建图F1由59.10%提高到73.59%。');sub(955,'生成的60条路线中有57条通过车道规则复核','生成的60条路线均通过车道规则复核');sub(969,'60条已生成路线中有57条通过车道规则复核','143条任务中生成60条路线，均通过车道规则复核');
t=T['nuscenes_multiview_main'];data=read(C/'summary.json')['results'];rows=[]
for radius in (50,20):
 for k,name in zip(['S2_1','S2_3','S2_6','current'],['单相机融合','三相机融合','六相机融合（完整图）','六相机融合（仅当前帧）']):
  v=data[f'{radius}_{k}'];c=v['counts'];s=v['scores'];rows.append([f'{radius}m',name,f"{c['true_positive']}/{c['truth']}",*[f'{100*s[m]:.2f}'for m in ('precision','recall','F1','IDF1')],f"{s['center_error_m']:.3f}"])
t.update(rows=rows,note='四组均采用小汽车中心补偿，在六相机联合视域内评价。前三组输出完整场景图，第四组输出当前帧获得测量的节点。',source=str(C/'summary.json'))
t=T['planning_map_constraints'];audit=read(A/'summary.json')['results'];counts=read(L/'summary.json')['counts']
for row,k in zip(t['rows'][-2:],['lane_connection','lane_direction_connection']):
 n=counts[k]['tasks'];g=audit[k]['generated'];ok=audit[k]['passed'];row[1:]=[g,f'{100*g/n:.2f}',ok,f'{100*ok/g:.2f}']
t.update(source=[str(N/t['source']),str(L/'summary.json'),str(A/'summary.json')],note='生成率按143条给定目标的任务计算，通过率按各组已生成路线计算。两组含连接约束的方法均对原地切换车道编号的路径重新搜索。')
src=N/'selected69_range50_20261210_v1/by_scene.json';scenes=read(src);rows=[]
for dist,scope in [('20 m','union6_ego20'),('全距离','union6_full')]:
 for cat,kind in [('小汽车','car'),('全类别','all')]:
  for typ,arm,name in [('complete','baseline','完整图'),('current','baseline','仅当前帧'),('complete','compensated','完整图＋补偿'),('current','compensated','仅当前帧＋补偿')]:
   c=sum((Counter(z['center'][typ][scope][kind][arm]['counts'])for z in scenes.values()),Counter());n=c['tp'];g=c['gt'];m=c['pred'];rows.append([dist+'\n'+cat,name,f'{n}/{g}',m,f'{100*n/m:.2f}',f'{100*n/g:.2f}',f'{200*n/(m+g):.2f}',f"{c['error_m']/n:.3f}"])
T['current_observation'].update(rows=rows,note='每组前两行采用原始中心，后两行采用小汽车中心补偿。“仅当前帧”指本帧有测量的节点。');
def mark(k,groups,first,low=(),skip=()):
 t=T[k];cells=[]
 for start,stop in groups:
  for j in range(first,len(t['headers'])):
   if j in skip:continue
   vals={i:float(m[0])for i in range(start,stop) if(m:=re.match(r'[\d.]+',str(t['rows'][i][j])))}
   if len(vals)<2:continue
   best=(min if j in low else max)(vals.values());cells.extend([i,j]for i,v in vals.items()if v==best)
 t['bold_cells']=cells
# 用同一批逐场景计数补全四组输出消融。
mark('nuscenes_multiview_main',[(0,4),(4,8)],2,[7]);mark('planning_map_constraints',[(0,5)],1);mark('current_observation',[(i,i+4)for i in range(0,16,4)],2,[7],[3]);save(S/'tables.json',T);save(S/'figures.json',F);(S/'论文正文.md').write_text('\n'.join(lines)+'\n')

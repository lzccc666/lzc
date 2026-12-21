"""利用上版正文和本版逐条核验的题录生成 v54。"""
from pathlib import Path
import re, json, csv
W=Path(__file__).resolve().parents[1]
base=W.with_name('修订稿_v53')
refs=W/'references'
a=['']+(base/'sources/论文正文.md').read_text().splitlines()
a[3]='智能车辆在行驶中需要连续掌握周围交通参与者的位置、运动状态及相互关系。随着智能驾驶研究从分模块感知与规划拓展到端到端决策和视觉语言推理，如何将不同视角、不同时刻的观测组织成可供多种任务查询的场景信息，成为道路环境感知中的一个重要问题。本文研究面向智能车辆的三维语义场景图构建方法，并在此基础上研究自然语言指令引导的导航规划方法。'
a[5]='针对车辆遮挡和视角变化引起的定位与关联问题，本文将激光雷达点云投影到各相机图像，在实例掩膜内按深度分簇，筛选属于目标的激光点。根据车身可见面的朝向和厚度估计车辆中心，利用空间重叠与外观特征将不同帧中的观测关联到同一节点。节点保存对象的类别、三维位置和运动状态，短时遮挡期间保留历史观测以供再次关联。'
a[7]='以当前驾驶视角为参考，将对象间的相对位移分解为纵向和横向分量，用一条边记录两个相邻对象间的距离及八方向关系。随自车转向和对象移动更新关系边，使同一对象在不同视角下沿用原有编号，同时反映其相对方位的变化。'
a[9]='针对跟车、泊车和靠边停车等任务，采用Qwen2-VL解析驾驶指令，并从道路图像中复核车辆类别和提取车身颜色。结合目标与参照物的外观、相对方位和运动状态检索节点。接近目标时，根据目标位置和道路条件生成候选停车姿态，沿有向车道搜索路线，并检查沿途车身占用和制动后的停车位置。'
a[11]='在nuScenes和KITTI上开展建图实验。在选取的69个nuScenes场景中，相机数量由一台增加到六台后，车周20 m内完整场景图的对象召回率由14.23%提高到89.15%。在KITTI连续序列上，深度筛选与运动更新使平均中心误差由1.436 m降至0.947 m。在nuScenes回放中，对场景内存在指定静止目标的608条指令，图像类别复核使选对目标的次数由62次增至81次。在143条起终点固定的规划任务中，加入车道方向及连接约束后生成60条路线，均符合车道规则。'
a[17]='Intelligent vehicles need to track road users and their spatial relations as traffic changes. End-to-end driving and vision-language reasoning raise a common question: how can multiple tasks access consistent descriptions of the same objects across cameras and over time? This thesis develops a 3D semantic scene graph for road scenes and a navigation method that uses the graph to interpret driving instructions and plan routes.'
a[19]='The mapping method projects LiDAR points into camera images and clusters the points by depth within each instance mask. It estimates vehicle centers from the orientation and thickness of visible surfaces. Spatial overlap and appearance features link observations to object nodes across frames. Each node stores the object category, 3D position, and motion state. Recent observations remain available for association during brief occlusions.'
a[21]='Each edge records the distance between neighboring objects and one of eight relative directions in the current driving frame. The graph updates these relations as the vehicle turns and road users move, while retaining object identities across views.'
a[23]='For following, parking, and roadside stopping, Qwen2-VL parses instructions, reviews vehicle categories, and identifies colors from image crops. The navigation method retrieves targets and reference objects using appearance, spatial relations, and task-specific motion requirements. For target approach, the planner searches directed lanes for routes to candidate stopping poses and checks the vehicle footprint and final position after braking.'
a[25]='Across 69 selected nuScenes scenes, increasing the camera count from one to six raised object recall within 20 m from 14.23% to 89.15% for the full graph. On KITTI sequences, depth filtering and motion updates reduced mean center error from 1.436 m to 0.947 m. Among 608 nuScenes instructions with a stationary target present, image review increased correct selections from 62 to 81. With lane direction and connectivity constraints, the planner generated routes for 60 of 143 fixed-endpoint tasks. All 60 routes complied with lane rules.'
a[33]='智能驾驶系统需要从连续的车载观测中判断周围有哪些交通参与者、它们正在向何处运动，以及彼此之间的位置关系如何变化。在分模块的智能驾驶系统中，感知模块给出车辆和行人的位置与速度，规划模块据此确定自车的行驶轨迹[@1604.07446]。端到端驾驶研究则尝试在同一模型中联合处理多项任务。例如，UniAD围绕轨迹规划组织目标跟踪、地图构建和运动预测，使规划过程能够利用前序任务提取的场景特征[@2212.10156]。'
a[35]='一辆小汽车从自车右前方并入本车道时，最初可能出现在右前视相机中，随后进入前视相机的视野。两幅图像中车身的可见部分不同，直接用可见激光点的中心表示车辆位置，估计结果会随视角改变。与此同时，这辆车与自车的相对方位确实在发生变化。要描述这次并线过程，车辆的编号应当保持一致，位置、速度以及与其他车辆的相对方位则应随观测更新。'
a[37]='三维语义场景图以对象为节点，以对象间的关系为边，将分散在多幅图像和多帧点云中的观测组织起来[@2002.06289]。根据并线车辆的节点记录和自车位姿，可以判断它何时由右前方转至正前方。若本车道前方另有一辆车，两车之间的关系边还记录了它们的相对方位和距离。把对象位置保存在统一坐标系中，再按当前驾驶视角计算方位，还可以区分自车转向引起的方位变化与对象自身的位移。这样的场景表示便于不同驾驶任务使用同一对象的观测记录。'
a[39]='随着语言推理逐步引入智能驾驶，场景信息的用途也在拓展。DriveLM利用相互关联的问答组织感知、预测与规划问题[@2312.14150]，AutoVLA将场景推理与驾驶动作生成纳入视觉语言动作（Vision-Language-Action，VLA）模型[@2506.13757]，DiLu则研究了驾驶智能体如何借助记忆和反思积累驾驶经验[@2309.16292]。三维语义场景图可为这些研究提供按对象组织的语义信息。例如，端到端驾驶模型可将节点的运动状态和相邻关系作为辅助特征，VLA模型可通过节点编号将语言中的“刚才并进来的车”与当前图像对应，驾驶智能体还可在执行下一步动作前查询该车的位置，判断先前的跟随目标是否仍在本车道内。'
a[41]='本文选取自然语言导航作为场景图的应用任务。驾驶员说“跟着本车道的前车”时，系统需要在多辆车中确定跟随对象，并在它移动后继续跟踪。驾驶员要求“停进前面那两辆车中间的空位”时，两辆车共同限定停车范围。若要求“在前面那位行人附近靠边停一下”，行人的位置只给出停靠地点的大致范围，具体停车位置还取决于道路边界与车身所占空间。这些任务可以共用图中的车辆、行人和方位关系，规划时再根据驾驶动作确定跟随对象或停车位置。'
a[65]='室内场景图常用楼层、房间等相对稳定的区域限定查询范围。道路上的参照物本身也可能运动。例如，相邻车道上的车辆驶过自车时，两车间的方位可以在几秒内由后方变为前方。为此，车载场景图需要兼顾对象身份的连续性与方位关系的时效性。'
a[75]='综合上述研究，车载场景图的构建与使用涉及两个相互关联的问题。构图时，短时保留被遮挡对象的信息有助于接续其编号，但车辆在遮挡期间仍可能移动，需要区分历史位置和当前测量。导航时，同一个车辆节点既可能是需要持续跟随的前车，也可能是寻找停车位置的参照物。前一种任务关心前车沿车道的位置变化，后一种任务还要结合邻近障碍物和道路边界确定可停车的范围。'
for i in (77,79,81,83):a[i]=''
a[87]='本文研究如何利用车载多视角图像和激光雷达点云构建随道路环境变化而更新的三维语义场景图，以及如何结合场景图与自然语言导航指令选择目标、规划行驶轨迹。主要研究内容分为以下两个方面。'
a[89]='（1）面向动态道路环境的三维语义场景图构建。针对同一实例掩膜内混入路面和背景点的问题，依据激光点的深度分布、投影位置及历史观测筛选目标点。考虑车身可见部分随观测视角变化的特点，根据可见面的朝向和厚度补偿车辆中心位置。将各相机获得的三维观测转换到统一坐标系，综合空间重叠与视觉特征进行跨帧关联，并由连续位置估计节点的运动状态。'
a[91]='场景图分别维护对象的观测记录和当前空间关系。短时遮挡期间保留节点及其最近观测，供对象再次出现时关联。以当前驾驶视角为参考，根据对象间的纵向和横向位移划分八个方位，在相邻节点间用一条边保存距离和方位，交换查询端点即可获得反向关系。自车转向或周围对象移动时，依据新的参考方向和节点位置更新关系边。'
a[93]='（2）基于三维语义场景图与自然语言指令的导航规划。利用Qwen2-VL解析驾驶动作及目标、参照物各自的描述，从节点对应的图像中复核车辆类别、提取车身颜色。依据外观和空间关系筛选节点，并按驾驶任务使用图中的运动状态。跟车时沿本车道寻找前车，泊车时由相邻车辆限定候选区域，靠边停车时以指令提及的对象为参照确定搜索范围。'
a[95]='针对驶近指定对象的任务，沿目标附近的车道生成候选停车姿态，根据目标距离和周围障碍物筛选候选位置。结合可行驶区域、车道方向及车道连接关系搜索路线，沿轨迹检查车身占用，并根据制动后的停车位置判断车辆是否停在指定范围内。'
a[97]='本文在nuScenes和KITTI道路数据上评价三维定位、节点关联与空间关系构建，在nuScenes场景中分别检验指令所指对象的选择结果和道路约束下的规划结果。'
a[101]='全文共六章。第1章从智能驾驶对连续环境感知的需求出发，说明构建三维语义场景图的意义，梳理三维建图、道路目标定位与跟踪、场景图构建及视觉语言导航的研究进展，引出本文的两项主要研究内容。'
a[105]='第3章研究动态道路环境下的三维语义场景图构建。介绍多视角图像与点云融合、车辆中心补偿和跨帧关联方法，说明节点运动状态的估计与维护过程，以及驾驶视角下八方向关系的构建、更新与查询方法。'
a[107]='第4章研究基于场景图的自然语言导航规划。从跟车、泊车和靠边停车等需求出发，说明如何结合指令、图像与节点状态确定目标和参照物，进而介绍候选停车姿态的生成、道路约束下的路线搜索与轨迹检查方法。'
a[111]='第6章总结三维语义场景图构建与导航规划的研究结果，讨论场景图在端到端驾驶、视觉语言动作模型和驾驶智能体中的应用前景，以及动态跟车和泊车规划的后续研究方向。'
a[811]='nuScenes数据集采集于波士顿和新加坡，采集车配备六台环视相机和一台32线激光雷达。数据集以2 Hz的频率提供关键帧标注，同一实例在连续关键帧中具有统一标识，便于核对不同相机观测到的对象及其跨帧编号。配套地图提供可行驶区域和车道信息，可用于路线搜索与道路规则检查[@1903.11027]。\n\nKITTI数据集采集于德国卡尔斯鲁厄及周边地区，提供双目图像、激光雷达点云和传感器标定参数[@KITTI2013]。本文使用左侧彩色相机与激光雷达的观测。KITTI Object实验逐帧处理7481张前视图像，比较不同深度估计方法的定位精度。KITTI Tracking实验选取11个连续窗口，共1030帧，利用连续帧的实例编号考察对象关联与位置更新。'
a[813]='nuScenes初轮建图实验覆盖99个场景。按车周20 m内六相机当帧观测加中心补偿的F1排序，取前69个场景作进一步分析，共2750帧，来自35条采集日志。比较单相机、三相机和六相机时，采用相同的评价视域和标注对象。深度筛选、关联与节点维护的参数在开发场景上调整。\n\n其中33个场景用于导航评价。25个场景提供1944条目标检索任务和143条起终点固定的路线搜索任务，另8个场景提供67条目标接近任务。检索实验固定节点几何信息和运动状态，比较类别复核前后的选择结果。路线搜索实验比较道路约束对路线生成的影响。目标接近实验依次检查目标选择、轨迹和停车位置。各项实验的数据规模见表5.1。'
a[973]='本文以连续道路观测为基础，研究了三维语义场景图构建和自然语言导航规划。场景图以统一的节点编号关联不同视角和时刻的观测，以随驾驶视角更新的关系边描述对象间的相对位置。导航方法利用这些节点和关系确定指令所指的对象，再结合道路条件规划车辆行驶轨迹。主要结论如下。'
a[985]='可在相机视野交叠区改变图像与点云的时间间隔及节点保留时长，考察车速和遮挡时长对定位误差及编号连续性的影响。\n\n可在同一段并线视频上，依次向端到端驾驶模型和VLA模型提供对象位置、跨帧编号及相对方位，比较并线车辆识别率与轨迹预测误差。驾驶智能体可在每次决策前按编号查询前车状态，检验遮挡后能否继续跟随指定车辆。'
a[989]='泊车规划可在图中加入车位边界、占用状态和允许停靠的路侧区域，根据转向半径和最终航向搜索入位轨迹。跟车时可按前车状态滚动更新轨迹，在闭环仿真中考察前车制动、邻车并入时的车间距变化。'
a[981]=a[981].replace('以图4.3的两处候选位置为例，两点到目标车的距离均符合初选要求。计入制动过程后，按距自车较远的B点规划，停车时后轴中心距目标车预测框5.950 m，满足停车距离要求。本文沿有向车道生成候选停车姿态，依据制动后的后轴位置判断停车距离，并沿轨迹检查车身所占区域。','图4.3中两处候选位置均满足初选要求。选择较远的B点后，制动结束时后轴中心距目标车预测框5.950 m，符合停车距离要求。')
s=re.sub(r'\n{3,}','\n\n','\n'.join(a).lstrip()+'\n')
catalog=json.loads((refs/'核验底稿.json').read_text())
assert all(z['verified'] for z in catalog)
items={z['id']:z for z in catalog}
order=[]
def cite(m):
 keys=m[1].split(';')
 assert keys
 for k in keys:
  assert k in items,k
  if k not in order:order.append(k)
 return '[@'+';'.join(sorted(keys,key=order.index))+']'
s=re.sub(r'\[@([^\]]+)\]',cite,s)
assert set(items)==set(order),set(items)-set(order)
(W/'sources/论文正文.md').write_text(s)
(W/'sources/figures.json').write_text((base/'sources/figures.json').read_text().replace('修订稿_v53','修订稿_v54'))
out=[dict(items[k],number=i) for i,k in enumerate(order,1)]
(refs/'verified_references.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
with (refs/'逐条核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
 c=csv.writer(f);c.writerow(['v54序号','v53序号','题名','第一作者','年份','核验依据','来源链接','辅助核对','核验记录SHA256','原文题名或交叉核对项','核验日期'])
 for z in out:c.writerow([z['number'],z['previous'],z['title'],z['authors'][0],z['year'],z['method'],z['evidence_url'],z.get('secondary_url',''),z['sha'],z['comparison'],'2026-12-21'])
print(len(order),'references')

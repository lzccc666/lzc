# 毕业论文与代码交接

2026 年 12 月 8 日　供 Google Antigravity 接续使用

论文题目为《面向智能车辆的三维语义场景图构建与导航方法研究》。在本机打开 `/home/lzc/lzc`，从 v15 绪论扩写版接续。本文的项目内路径均相对于该目录。修改正文前，先定位对应的 Markdown、图表配置和实验来源，再另存一版 Windows Word 可编辑稿。

## 一、论文从哪一版接着改

| 文件 | 用途 |
|---|---|
| [v15 绪论扩写版 Word](../../../paper/修订稿_v15/硕士论文初稿_v15_绪论扩写版.docx) | 2026 年 12 月 3 日生成。摘要已按车载场景调整，1.3 和 1.4 已扩写。目录内 `硕士论文初稿.docx` 的正文 XML 与它相同。 |
| [v15 绪论扩写版 PDF](../../../paper/修订稿_v15/硕士论文初稿_v15_绪论扩写版.pdf) | 当前预览为 79 页，含前置页和参考文献。Word 在 Windows 上排版后再确认最终页数。 |
| [论文正文 Markdown](../../../paper/修订稿_v15/sources/论文正文.md) | 可持续编辑的正文。图表按占位键关联到同目录的 `figures.json`、`tables.json`，引文使用 `[@条目ID]`。 |
| [Word 构建脚本](../../../paper/修订稿_v15/scripts/build_word.py) | 从 v15 源目录生成 `硕士论文初稿.docx`。复制版本目录后运行脚本，检查图表配置里的绝对路径和 `qa/page_map.json` 的目录页码。 |
| [参考文献库](../../../paper/修订稿_v15/references/verified_references.json) | 114 条，中文 52 条、英文 62 条。当前 Markdown 中 114 条均有引文标记，首次引用顺序与编号一致。 |

当前为完整六章稿。摘要到参考文献前，Markdown 约 4.10 万个非空白字符，含英文、公式和标记，其中约 3.00 万个汉字。用户目标约 120 页、6 万字，继续扩写方法细节和实验分析，页数以 Windows 定稿为准。旧 `PAPER_MEMORY.md` 和 `MEMORY.md` 保存早期决策，现稿以 v15 和本交接为准。

## 二、正文改哪些地方

- 第 1 章已有扩写的 1.3 和 1.4。摘要保留研究问题、方法和总体结果，具体分母、样本数和小数留给第 5 章。指令使用简短的车载表达，如“泊入右前方空车位”“跟随本车道前车”。这些例子用于说明任务语义，随附实验结论按各自实测范围撰写。
- 第 2 章介绍用到的原理，保留 2.1 至 2.6。2.2.1 讲通用检测与分割原理，3.1.1 讲本项目怎样使用 YOLO-World 和 MobileSAM。第 3 章重点补足 3.4 空间关系构建中的八方向划分、对象对边存储、查询和增量更新。
- 第 4 章保留“导航方法”主线。4.1 写 Qwen 理解、类别判断和低秩适配，4.2 写导航目标选择，4.3 和 4.4 写接近点和离线路径规划。第 5 章按 nuScenes、KITTI、Qwen 和消融组织。两份已核对的师兄论文 PDF，目录末尾均为参考文献和致谢，未列附录。v15 也未设附录，按学校要求或材料需要决定是否新增。
- 图 3.1 已用 `scene-0916` 第 14 帧前视实图制作，该帧的 4 辆汽车和 1 辆摩托车均成功配对。更换图片时继续从真实逐帧记录选择至少三辆车、涵盖不同车辆类别的清楚案例。图注交代展示视域，图表汇总使用原实验分母。[图表来源配置](../../../paper/修订稿_v15/sources/figures.json)
- 按小节逐次沟通改稿。中文正式自然，避免堆砌套话和过密的小标题。新增文献应在正文支撑具体论述，统一按首次引用顺序编号。格式参考 `/home/lzc/参考毕业论文`。v15 已设置中文正文宋体、标题黑体。Windows 终稿需复核目录域、公式、页码和个别中文字形。

## 三、实验口径与可写结论

### nuScenes 感知与导航

主实验使用原选 99 个场景、3,943 帧，覆盖 40 条采集日志。沿用原 50 场景、补充 19 场景及历史预留 30 场景，按原先结构化、动态对象少的偏好选场。多视角、共享扫描与相关消融按各自范围叙述。论文导航目标检索用 38 场景的 2,315 条冻结任务。已使用的测试组再次评价称回归。[原选场景清单](../../../dataset/processed/nuscenes_selected99_single8_local_v1/manifest.json)

新增车中心补偿在对象关联和跟踪定号后执行。对当前证据能拟合出单一可见面的汽车，沿可见面的法向、背离激光雷达修正地面中心，最大 0.6 m。该步骤用于车辆定位对照。99 场景全量复算共调整 925 个预测，3,943 帧输出节点编号全部一致。全距离六相机下，小汽车配对中心误差由 1.139 m 降至 1.128 m，行驶中的汽车由 1.149 m 降至 1.126 m。3 m 配对数为 19,613 对 19,614，1 m 配对数为 9,819 对 9,885。全距离重复预测由 5,432 条降为 5,431 条，含 2 条退出和 1 条进入重复计数。20 m 内重复计数均为 3,453 条。[全量结果](../../../outputs/results/nuscenes/validation/iterations/vehicle_center_selected99_20261208_v1/summary.json)

开启与关闭补偿时，导航回放选对 285/833，接近任务生成 16/81 条路线，跟车任务各生成 2/12 条轨迹。接近规划中 22 条任务没有符合输入条件的对象，另有 40 条未筛出语义候选。导航主批次沿用原坐标。正文分别写选对对象、静止确认、路线生成和实际到达，公开数据回放按离线结果表述。[导航回放结果](../../../outputs/results/nuscenes/validation/iterations/vehicle_center_selection_20261208_v1/导航补偿决策.md)

nuScenes 的 20 m 范围以当帧前视相机地面位置为原点，在匹配前筛选预测和标注。全距离仍有参评相机视域、相机深度和标注可见性要求。正式匹配采用同类一对一的 3 m 地面中心距离。1 m 数字用于补充定位诊断。精确率为配对数除以评价范围内的预测数，召回率为配对数除以范围内的标注数，F1 为两者的调和平均。对比补偿的定位变化时，另算两边共同配对对象的平均误差。

### KITTI 单帧与连续帧

原选连续帧为 3 个窗口，每组 30 帧，共 90 帧。扩展基线覆盖 11 个序列窗口、1,030 帧，含更早的 10 个窗口、1,000 帧。Tracking 按初始 IMU 世界地面坐标做 3 m 一对一匹配，当前冻结改进项召回 2,739/3,257，约 84.10%。Object 是独立的 7,481 张单帧定位批次，使用整流相机坐标和原 3D 距离口径，普通均值和稳健均值分别配对 24,228/33,191 和 26,332/33,191。[Tracking 基线](../../../outputs/results/kitti/validation/iterations/kitti_local_all_20261125_tracking_v1/evaluation_summary_v2.json) [Object 基线](../../../outputs/results/kitti/validation/iterations/kitti_object_all_20261125_v3/evaluation_summary.json)

本轮完成全部 1,030 帧 Tracking 补偿回放。使用原检测缓存，从官方 Velodyne 读回缺失的深度输入，重建深度字节与历史记录相符。跟踪后共修正 236 个汽车预测，基线在 1,030 帧全部复现。全距离下匹配小汽车平均中心误差从 0.961 m 降至 0.937 m，1 m 配对由 1,474 增至 1,508，3 m 配对均为 2,625/2,921，重复汽车预测均为 249。20 m 小汽车配对均为 445/534，平均误差均为 0.810 m。[Tracking 结果说明](../../../outputs/results/kitti/validation/iterations/kitti_tracking_vehicle_center_20261208_v1/结果说明.md) [逐项汇总](../../../outputs/results/kitti/validation/iterations/kitti_tracking_vehicle_center_20261208_v1/summary.json)

本轮 KITTI Object 完成 7,481 张单帧图像，覆盖 141 条行驶记录。两组共用本轮 GPU 检测分割，在同一批输入上比较补偿前后的中心。与历史批次逐帧核对，1,694/7,481 张的检测掩膜校验值完全一致，6 张的 3 m 匹配计数有差异。前述历史配对数用于原单帧表，本轮配对数用于补偿对照。

本轮稳健均值对照中，小汽车的 3 m 匹配均为 24,641/27,945，召回率均为 88.18%，精确率均为 77.08%（分母 31,970 条预测）。两组共用的 23,445 个带深度的二维配对中，平均中心误差由 1.579 m 降到 1.542 m。按 3 m 门限匹配的平均中心误差由 1.216 m 降到 1.180 m，重复预测由 2,823 降到 2,818，3 m 新增和丢失各 1 个匹配。小汽车、卡车和行人合计的 3 m 配对，普通均值两组均为 24,224/33,191，稳健均值两组均为 26,331/33,191。[Object 全量结果与复现命令](../../../outputs/results/kitti/validation/iterations/kitti_object_vehicle_center_gpu7481_20261208_v1/本轮结果.md)

### Qwen 语义与候选选择

v15 表 5.5 对应历史 603 条专项验证请求，涵盖指令解析、图像裁剪类别判断及候选排序。同期历史保留测试的正目标选择，类别最近为 82/264，基础 Qwen 为 39/264，三个新 Adapter 分别为 19/264、1/264、10/264。正文可报告已验证的解析与类别判断表现，目标排序结论按对应请求和分母单独写。[历史 Qwen 分组说明](../../project_guide/11_阶段进度与召回提升现状.md)

12 月 8 日首轮在固定的 171 条候选排序题上，把 Qwen 的输出约束为一项候选或拒答，再套用原证据门限。95 道有目标的题里只有 36 道的正确对象出现在候选中。新条件格式通过为 171/171，正目标正确为 8/95，真无目标误选 10/19，受控故障误选 0/57。同输入规则为 20/95、4/19 和 0/57。[首轮对照](../../../outputs/results/qwen/validation/iterations/qwen_candidate_choice_20261208_v1/summary.json)

第二轮让 Qwen 提取目标类别、参照类别、方向、距离顺序和证据要求，由程序按场景图选择。最终开发回归的正目标正确从基础 Qwen 的 9/95 提高到 17/95，候选内选对 17/36，真无目标误选为 4/19，受控故障误选从 51/57 降至 0/57。16 条已见车载指令中，14 条动作正确、8 条全部字段正确。固定规则仍为主方案，Qwen 解析保留作对照。后续用事先冻结的自然改写句验证否定、参照和驾驶约束。[Qwen 双阶段结果](../../../outputs/results/qwen/validation/iterations/qwen_intent_graph_20261208_v3/本轮优化结果.md)

候选覆盖核查逐题复现了原规则。候选由前 8 个增加到前 16 个或整张场景图时，正确对象覆盖均为 36/95，规则选对均为 20/95。59 条漏目标请求中，28 条在整图没有同类预测，31 条的同类预测均离标注超过 3 m，其中 2 条在历史同帧的单帧输出中能配对。优先用同一帧、同一前视范围比较更新后场景图的目标覆盖，再追踪这两条请求在融合环节的对象去向。[候选覆盖核查](../../../outputs/results/qwen/validation/iterations/qwen_candidate_coverage_audit_20261208_v1/候选覆盖核查.md)

## 四、项目代码和本地环境

| 要找的实现 | 代码入口 |
|---|---|
| 检测分割、深度、对象关联 | `conceptgraph/completion/vehicle_frontend.py`、`conceptgraph/completion/depth.py`、`conceptgraph/slam/streamlined_mapping.py`、`conceptgraph/slam/mapping.py` |
| 节点运动状态、八方向 | `conceptgraph/scenegraph/node_motion_unified_20261125.py`、`conceptgraph/scenegraph/relation_single8_20261125.py` |
| 车中心补偿、99 场景复算 | `conceptgraph/scenegraph/vehicle_center.py`、`scripts/vehicle_center_selected99_20261208.py`。感知接入和 4 场景验证见 `conceptgraph/completion/nuscenes_vehicle_center_perception.py`、`scripts/vehicle_center_perception_20261208.py`。 |
| 目标选择、路线、跟车 | `conceptgraph/navigation/single8_task_20261125.py`、`conceptgraph/navigation/navstage2_20261124.py`、`conceptgraph/navigation/follow_rule_20261124.py` |
| KITTI Tracking 深度恢复和中心补偿 | `scripts/kitti_tracking_restore_depth_20261208.py`、`scripts/kitti_tracking_vehicle_center_20261208.py`。恢复后的深度在 `dataset/processed/kitti_tracking_depth_restored_20261208/`。 |
| KITTI Object 单帧补偿 | `conceptgraph/completion/kitti_object_vehicle_center.py`、`scripts/kitti_object_vehicle_center_20261208.py` |
| Qwen 模型与候选对照 | `conceptgraph/vlm/qwen_semantic_delegate.py`、`conceptgraph/vlm/qnext_20261124.py`、`scripts/qwen_candidate_choice_20261208.py`、`scripts/qwen_intent_graph_20261208.py`、`scripts/qwen_candidate_coverage_audit_20261208.py` |

项目本机分支为 `1003`，核对时 HEAD 为 `6b19442`。v15 以及 12 月新增实验脚本仍在本地工作区，`outputs/` 的大部分实验产物受 Git 忽略规则管理。Antigravity 在同一台机器上应直接打开现有工作区。跨机时一并复制上述未跟踪的稿件、相应源码和交接所链接的结果、协议及输入清单，先检查本地软链接是否能解析。旧导航页中的远程根目录和分支说明属于历史环境。

本机核验为 Ubuntu 24.04.5 LTS、Intel Core i9-13900K、约 62 GiB 系统内存、RTX 4080 16 GB、Python 3.10.20、PyTorch 2.0.1+cu118。论文历史实验平台按各批次的留档配置写，新本机运行结果必要时单独标明。本地环境激活命令如下。

```bash
cd /home/lzc/lzc
source /home/lzc/.local/share/lzc-thesis-1003/activate.sh
```

数据入口是 `dataset/raw/`、`dataset/processed/` 和 `dataset/qwen/`，权重在 `checkpoint/`，逐帧结果和汇总位于 `outputs/results/<数据集>/<划分>/iterations/<run_id>/`。复现实验使用新 `run_id`。先读 `AGENTS.md` 和本交接，再按 `doc/project_guide/01_代码模块与调用链.md` 查模块。

## 五、接续顺序

1. 先对照 v15 Word 和 PDF，沿用摘要里的车载任务场景。按用户下一条指令改指定小节，每轮给出新 Word 稿及对应源文件位置。
2. 在 3.1.3 写三维中心偏差与 0.6 m 补偿，在 3.2 区分跨帧关联和最终坐标输出。把 nuScenes 全量补偿对照放入第 5 章，主定位指标使用同一批配对对象计算，保留全距离与 20 m 的标注口径。
3. 给 3.4 增补八方向示意图和真实场景说明。对照第 4 章研究步骤，按目标筛选、接近点生成和路线检查的次序梳理论证。
4. 更新 KITTI 与 Qwen 小节时引用对应批次的汇总和逐题记录。先确认声明的帧数与有效证据帧数，再撰写增量结论。完成正文后重算首次引文顺序，在 Windows Word 中刷新目录及交叉引用。

## 可直接粘贴到 Antigravity 的开场指令

> 请打开 `/home/lzc/lzc`，先读 `doc/交接/20261208/Antigravity_论文与代码交接.md` 和 `AGENTS.md`。从 `paper/修订稿_v15/硕士论文初稿_v15_绪论扩写版.docx` 和 `paper/修订稿_v15/sources/论文正文.md` 接续，先定位我指定的小节和对应的真实代码、实验汇总，逐节修改。论文题目为《面向智能车辆的三维语义场景图构建与导航方法研究》。使用自然的中文工科论文写法，导航例子采用车载指令。修改后的正文和图表沿用真实实验分母与口径，参考文献按文中首次引用编号。另存 Windows Word 可编辑的 DOCX，并给出我能核对的源文件和结果路径。

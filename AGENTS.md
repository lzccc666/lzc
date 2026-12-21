# 本项目执行约定

- 与用户全程中文沟通，优先用直白解释。入口是 `项目导航.md` 和 `doc/project_guide/`。
- 用户要求后续新实验采用整理后的路径。新代码写 `conceptgraph/`，新命令写 `scripts/`；不在outputs中继续新增可维护源码。outputs中的source_snapshot/source_bundle仅保存执行快照。
- 原始输入用 `dataset/raw/`，预处理输入用 `dataset/processed/`，Qwen训练数据用 `dataset/qwen/`。新生成的输入不放outputs。
- 新实验结果用 `outputs/results/<dataset>/<split>/iterations/<run_id>/`，通过 `conceptgraph.project_paths.experiment_directory` 创建独立run；运行日志和跨实验报告用 `outputs/reports/`。训练结果可以用dataset字段qwen、split字段train或validation。CARLA用carla和相应split。
- 保护阶段1—8的原始数据、模型、论文原稿、MEMORY.md、PAPER_MEMORY.md和历史结果。旧路径的兼容链接保持有效。冻结实验脚本保留原实体，用于历史复现；后续新实验使用新入口。
- 大任务事前写清运行时间和存储预算，磁盘空闲低于20GiB停止新增大文件，保留进度。共享卷现有传感器数据按已授权路径访问，不擅自搬移或删除。
- 新实验冻结配置、输入清单、源码和随机种子，保存逐帧证据、汇总与必要的场景/log统计。
- 不自动恢复已停止的旧Goal；本轮任务只按当前用户请求推进，不无期限扩大实验或训练。

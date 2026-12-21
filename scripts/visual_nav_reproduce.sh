#!/usr/bin/env bash
# Run in a fresh namespace. The archived thesis data and local checkpoints stay in place.
set -euo pipefail
cd /home/lzc/lzc
export VN_SUFFIX="_${1:?provide a new run name}_"
export PYTHONPATH="$PWD/Grounded-Segment-Anything/segment_anything:${PYTHONPATH:-}"
G="$HOME/.cg1003/bin/python"
"$G" - <<'PY'
from conceptgraph.navigation.visual_review import *
assert shutil.disk_usage(P).free>25*2**30
D.mkdir();R.mkdir()
(R/'预算.md').write_text('预计30–90分钟，预算5 GiB，磁盘保留20 GiB。种子17。')
src=N/'structure_subset_development_navigation_20261209_v1/summary.json'
(D/'excluded.txt').write_text(' '.join(read(src)['excluded_scene_ids'])+'\n')
shutil.copyfile(P/'dataset/processed/visual_navigation_20261220/policy.json',D/'policy.json')
PY
exec > >(tee "outputs/reports/visual_navigation_20261220${VN_SUFFIX}/commands.log") 2>&1
set -x
"$G" -m scripts.thesis_graph_replay_20261215 "visual_baseline_20261220_v1${VN_SUFFIX}"
"$G" -m scripts.thesis_unified_navigation_20261215 "visual_baseline_20261220_v1${VN_SUFFIX}"
"$G" -m scripts.qwen_navigation_scope_20261209 --excluded "dataset/processed/visual_navigation_20261220${VN_SUFFIX}/excluded.txt" --run-id "visual_table_20261220_v1${VN_SUFFIX}"
"$G" -m scripts.visual_nav_infer baseline1 baseline
"$G" -m scripts.visual_nav_infer single1 baseline --batch 1
"$G" -m scripts.visual_nav_bind
"$G" -m scripts.visual_nav_index
"$G" -m scripts.visual_nav_attributes
"$G" - <<'PY'
from conceptgraph.navigation.visual_review import *
save(D/'cars.json',[o for o in read(D/'requests.json') if o['label'] in ('car','truck','bus')])
PY
"$G" -m scripts.visual_nav_infer class1 class
"$G" -m scripts.visual_nav_infer color2 appearance --manifest cars.json
"$G" -m scripts.visual_nav_infer body2 body --manifest cars.json
"$G" -m scripts.visual_nav_control control1
"$G" -m scripts.visual_nav_language
"$G" -m scripts.visual_nav_replay replay3
"$G" -m scripts.visual_nav_plan plan4
"$G" -m scripts.visual_nav_follow follow1
"$G" -m scripts.visual_nav_runtime runtime1 12
"$G" -m scripts.visual_nav_runtime async2 12 --async
"$G" -m scripts.visual_nav_audit audit3
"$G" -m scripts.visual_nav_figures
"$G" -m scripts.visual_nav_review_page
for task in legacy1115:scene-0016:36:0 16 19 21 24 reference:scene-0394-main-06; do
    "$G" -m scripts.visual_nav_trace "$task"
done
"$G" -m scripts.visual_nav_verify
"$G" -m pytest -q tests/test_visual_navigation_20261220.py tests/navigation/test_online_state_machine.py tests/navigation/test_online_cache_evidence.py

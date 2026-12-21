from pathlib import Path
import json,csv,hashlib,gzip,pickle,re
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
from PIL import Image
O=Path('/home/lzc/lzc/outputs/reports/thesis_figures_20261126');B=Path('/home/lzc/lzc/outputs/project_v2/thesis_completion_v1'); C=B/'source_bundle/github_sync_001/checkout'
for d in ['figures','figure_data']: (O/d).mkdir(exist_ok=True)
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
T={};F={};S=[]
def j(p):
 path=B/p; S.append({'type':'报告','path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()});return json.loads(path.read_text())
def table(key,title,headers,rows,source,note=''):
 T[key]=dict(title=title,headers=headers,rows=rows,source=source,note=note)
 with (O/'figure_data'/f'{key}.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def pct(x):return '未定义' if x is None else f'{100*x:.2f}'
N={'single_frame':'单帧','original_fusion':'原融合','timestamp_only':'只记录时间','one_to_one_no_expiry':'一对一无过期','one_to_one_timestamp':'一对一带时间','one_to_one_depth_quality':'深度质量','one_to_one_depth_robust_motion':'深度＋稳健运动'}
FIGURE_FILENAMES={
 'pipeline':'Figure3-1_公开录制数据研究流程',
 'case':'Figure4-1_nuScenes_scene-0039第2帧检测分割对象定位案例',
 'relations_case':'Figure4-2_nuScenes_scene-0039第2帧关系几何案例',
 'mapping':'Figure6-1_nuScenes对象建图比较',
 'retrieval':'Figure6-2_目标检索选对与误选权衡',
 'qwen':'Figure6-3_Qwen专项五模型比较',
 'maps':'Figure6-4_地图约束离线诊断',
}
def save(fig,key,source):
 stem=FIGURE_FILENAMES[key]
 fig.savefig(O/'figures'/f'{stem}.png',dpi=350,bbox_inches='tight');fig.savefig(O/'figures'/f'{stem}.pdf',bbox_inches='tight');fig.savefig(O/'figures'/f'{stem}.svg',bbox_inches='tight');plt.close(fig);F[key]={'path':str(O/'figures'/f'{stem}.png'),'source':source,'export':'350 dpi PNG + vector PDF','filename':stem,'generator':'scripts/build_thesis_figures_20261126.py','backend':'Python matplotlib'}
p='statistics/causal_mapping_full_001/report.json';m=j(p)['methods'];order=list(N)
table('mapping','表6-4 nuScenes对象建图结果',['条件','配对/5723','预测数','找全率/%','精确率/%','误差/m'],[[N[k],m[k]['all']['true_positive'],m[k]['all']['predictions'],pct(m[k]['all']['recall']['value']),pct(m[k]['all']['matched_prediction_precision']['value']),f"{m[k]['all']['center_error_m_mean']['value']:.3f}"] for k in order],p,'同类、地面XY中心≤3 m一对一匹配；误差仅匹配内。')
fig,axs=plt.subplots(1,3,figsize=(8.6,3.25))
for ax,metric,title,mul in zip(axs,['recall','matched_prediction_precision','center_error_m_mean'],['位置找全率 / %','匹配精确率 / %','匹配中心误差 / m'],[100,100,1]):
 for i,k in enumerate(order):
  v=m[k]['all'][metric];est=v['value']*mul;lo,hi=np.array(v['ci95'])*mul;ax.errorbar(est,i,xerr=[[est-lo],[hi-est]],fmt='o',color='#315b80',capsize=2)
 ax.set_yticks(range(len(order)),[N[k] for k in order] if ax is axs[0] else []);ax.invert_yaxis();ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
fig.suptitle('nuScenes：38个验证／调试场景，11 log，1508帧，5723次GT观测',fontsize=10)
fig.text(.5,.01,'点：估计值；误差线：95% log聚类bootstrap区间；同类XY≤3 m一对一配对；误差仅匹配内',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.07,1,.92));save(fig,'mapping',p)
p='statistics/temporal_identity_full_001/report.json';ids=j(p)['methods']
table('identity','表6-5 全序列身份及官方列表返回',['条件','IDTP','IDF1/%','相邻变化/连续匹配','返回同ID/变ID/未知'],[[N[k],ids[k]['all_gated']['counts']['IDTP'],pct(ids[k]['all_gated']['metrics']['IDF1']['value']),f"{ids[k]['all_gated']['counts']['adjacent_identity_changes']}/{ids[k]['all_gated']['counts']['adjacent_matched_transitions']}",'/'.join(str(ids[k]['all_gated']['counts']['official_return_'+s]) for s in ['same_id','changed_id','unknown_id'])] for k in order],p,'返回机会各167次；未关联端点为未知，不是人工遮挡标注。')
p='mapping_evaluation/causal_relations_full_001/summary.json';rel=j(p); rr=[]
for k,name in [('direct_geometry','直接几何'),('structured','结构化'),('incremental','增量')]:
 counts={v:sum(s['methods'][k][v] for s in rel['scenes']) for v in ['true_positive','predicted','truth','unresolved_edges']};a,b,c,u=[counts[x] for x in ['true_positive','predicted','truth','unresolved_edges']];rr.append([name,a,b,c,u,pct(a/b),pct(a/c),pct(2*a/(b+c)),pct(a/(b+u))])
table('relations','表6-6 对象关系评价',['方式','正确','可关联预测','参考','未解','精确率/%','找全率/%','F1/%','下界/%'],rr,p,'参考为官方几何规则关系；下界把全部未解关系计错。')
p='statistics/causal_retrieval_full_001/report.json';ret=j(p)['methods'];names=['类别最近','当前裁剪CLIP','对象图联合规则','稀疏CLIP网格'];keys=['category_nearest_current_detection','clip_current_crop','existing_object_joint_rule','vlmaps_style_sparse_clip_grid']
table('retrieval','表6-7 公开数据目标检索',['方法','选对/733','选对率/%','误选/382','误选率/%'],[[name,ret[k]['positive_selection']['numerator'],pct(ret[k]['positive_selection']['estimate']),ret[k]['no_match_false_selection']['numerator'],pct(ret[k]['no_match_false_selection']['estimate'])] for name,k in zip(names,keys)],p,'构造开发指令；关联协议略有差异；网格为VLMaps风格近似实现。')
fig,axs=plt.subplots(1,2,figsize=(8.1,3.1))
for ax,metric,title in zip(axs,['positive_selection','no_match_false_selection'],['正查询选对率 / %','无匹配误选率 / %（越低越好）']):
 for i,k in enumerate(keys):
  d=ret[k][metric];v=100*d['estimate'];lo,hi=np.array(d['ci95'])*100;ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,color='#315b80')
 ax.set_yticks(range(4),names);ax.invert_yaxis();ax.set_xlabel(title);ax.set_xlim(left=0);ax.grid(axis='x',alpha=.2)
fig.suptitle('冻结开发查询：38场景，11 log；正查询733条，无匹配查询382条',fontsize=10)
fig.text(.5,.01,'点：估计值；误差线：95% log聚类bootstrap区间；稀疏网格为VLMaps风格近似对照',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.07,1,.92));save(fig,'retrieval',p)

p='statistics/causal_modules_full_001/report.json';m=j(p)['conditions'];table('modules','表6-9 对象维护模块消融',['条件','找全率/%','精确率/%','匹配误差/m','相邻变化率/%'],[[name,pct(m[k]['recall']['estimate']),pct(m[k]['precision']['estimate']),f"{m[k]['center_error_m_mean']['estimate']:.3f}",pct(m[k]['identity_switch_rate']['estimate'])] for k,name in [('full','完整'),('without_dynamic_maintenance','去动态维护'),('without_short_term_expiry','去短期过期')]],p,'相邻变化率仅连续匹配内；完整为深度＋稳健运动。')
p='ablations/causal_selection_ablation_full_001/report.json';m=j(p)['conditions'];table('selection_ablation','表6-10 选择证据与关系边消融',['条件','选对/733','误选/382','不选择/1115','关联未知'],[[name,v['positive_selected_correct'],v['no_match_false_selection']['numerator'],v['no_selection'],v['association_unknown']] for (k,v),name in zip(m.items(),['完整联合规则','去选择端深度门限','去关系边（保留几何回退）'])],p,'固定对象图，共3345条记录。')

(O/"tables.json").write_text(json.dumps(T,ensure_ascii=False,indent=2))
(O/"sources.json").write_text(json.dumps(S,ensure_ascii=False,indent=2))

with (O/"图表说明.md").open("w") as f:
 for k,v in T.items():
  f.write("## "+v["title"]+"\n\n"+v["note"]+"\n\n证据："+v["source"]+"\n\n")

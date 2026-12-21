"""Time existing thesis queries without modifying the frozen encoders or evaluation."""
import json,sys,shutil,hashlib,fcntl,time,types,lzma,platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from conceptgraph.project_paths import PROJECT_ROOT as P,experiment_directory
from conceptgraph.navigation import single8_task_20261125 as rule
from conceptgraph.completion import nu_task_replay_20261125 as rp
N=P/'outputs/results/nuscenes/validation/iterations'
Q=P/'outputs/results/qwen/validation/iterations'
D=Q/'thesis_intent_20261215_v5'
out=experiment_directory('nuscenes','validation',sys.argv[1],create=True)
snapshot=out/'source_snapshot';snapshot.mkdir()
def save(name,v):
    (out/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def read(p):return json.loads(p.read_text())
def fingerprint(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(seconds):
    return dict(n=len(seconds),mean_ms=1000*np.mean(seconds),median_ms=1000*np.median(seconds),p95_ms=1000*np.percentile(seconds,95),per_second=1/np.mean(seconds))
cfg=read(D/'protocol.json');items=read(D/'replay.json')['items']
phrases={v['text']:json.loads(v['response'])for k,v in items.items() if ':' in k}
origin=N/'structure_subset_development_navigation_20261209_v1/summary.json'
nav=read(origin);scenes=nav['retrieval']['retained']['scene_ids']
source=N/'nuscenes_selected99_single8_local_v1'
tasks_file=P/'dataset/processed/nu_task_single8_20261125_v1/method_tasks.jsonl'
ref_file=Q/'thesis_graph_replay_20261215_v1/results.jsonl'
files=[D/'protocol.json',D/'replay.json',origin,tasks_file,ref_file]
for p in [Path(__file__),Path(rule.__file__),Path(rp.__file__),P/'conceptgraph/completion/relation_nav_runtime_20261125.py',P/'conceptgraph/scenegraph/relation_single8_20261125.py',P/'scripts/qwen_intent_graph_20261208.py',P/'conceptgraph/vlm/qnext_20261124.py',P/'scripts/thesis_graph_replay_20261215.py']:
    files.append(p);shutil.copy2(p,snapshot/p.name)
def timing_model():
    import torch
    from transformers import AutoTokenizer
    from scripts.qwen_intent_graph_20261208 import generate
    from conceptgraph.vlm import qnext_20261124 as base
    with (P/'outputs/reports/nuscenes_single8_local_v1/local_cuda.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.manual_seed(17)
        tok=AutoTokenizer.from_pretrained(base.MODEL,local_files_only=True,padding_side='left')
        model=base.load_model().eval()
        rows=[]
        for q in list(phrases)[:3]+list(phrases):
            torch.cuda.synchronize(); start=time.perf_counter()
            a=generate(model,tok,[cfg['prompt']+q+cfg['suffix']])[0].strip()
            torch.cuda.synchronize();dt=time.perf_counter()-start
            rows.append(dict(query=q,output=a,seconds=dt))
        save('model_rows.json',rows)
        return dict(device=torch.cuda.get_device_name(),batch=1,warmup=3,model=cfg['model'],**stats([v['seconds']for v in rows[3:]]))
def mapping():
    rows=[]
    for scene in nav['selected99_relations']['retained']['scene_ids']:
        p=source/scene/'complete.json';files.append(p);r=read(p);s=r['stage_seconds']
        rows.append(dict(scene=scene,frames=r['counts']['frames'],calls=r['counts']['actual_GPU_image_calls'],front=r['GPU_frontend_wall_s'],projection=s['cached_detection_load_and_projection'],fusion=s['S2_6'],all_methods_relations=s['node_schema_and_relations']))
    save('mapping.json',rows);f=sum(x['frames']for x in rows);assert f==2750 and all(x['calls']==6*x['frames'] for x in rows)
    totals={k:sum(x[k]for x in rows)/f for k in ('front','projection','fusion','all_methods_relations')}
    return dict(frames=f,per_group_seconds=totals,serial_estimate_hz=1/(totals['front']+totals['projection']+totals['fusion']))
names=dict(小汽车='car',卡车='truck',行人='pedestrian',摩托车='motorcycle',公交车='bus',自行车='bicycle')
directions={'无':None,'左侧':'left','右侧':'right','前方':'front','后方':'back'}
def parse(text):
    v=phrases[text];r=directions[v['方位']];anchor=v['参照'];ok=(r is None)==(anchor=='无')
    return dict(supported=ok,target_categories=[names[v['目标']]],anchor_categories=[] if anchor=='无' else [names[anchor]],relation=r,requires_static=v['动作']=='接近静止目标',near_m=6.,reason='incomplete_reference')
select=types.FunctionType(rule.select.__code__,dict(rule.select.__globals__,parse_query=parse))
select.__kwdefaults__=rule.select.__kwdefaults__
def query():
    tasks=defaultdict(list);ref={r['task']:r for r in map(json.loads,ref_file.open())}
    for t in map(json.loads,tasks_file.open()):
        if t['task_id'] in items:tasks[t['scene'],t['sample_token']].append(t)
    def search(t,f,confirmed):
        protocol=t['protocol'];payload=f['methods']['S2_6'];pose=np.array(f['views']['CAM_FRONT']['camera_pose'])
        records=[n for n in payload['nodes'] if any(rp.visible(n['center_world_m'],f['views'][cam])for cam in rp.POLICY['scopes'][protocol])]
        return select(protocol,t['query_text'],records,payload['predictions'],pose,f['frame_idx'],f['render_timestamp_s'],confirmed=confirmed)
    rows=[]
    for scene in scenes:
        p=source/scene/'frames.jsonl.xz';files.append(p)
        for f in map(json.loads,lzma.open(p,'rt')):
            for t in tasks[scene,f['sample_token']]:
                k=t['task_id'];r=dict(task=k,scene=scene,frame=f['frame_idx'])
                for confirmed,label in [(False,'retrieval'),(True,'confirmation')]:
                    if not rows:search(t,f,confirmed)
                    start=time.perf_counter();b=search(t,f,confirmed);r[label]=time.perf_counter()-start
                    r[label+'_node']=b['selected_source_node_id']
                    assert r[label+'_node']==ref[k]['model_'+label]['node'] and b['status']==ref[k]['model_'+label]['status']
                rows.append(r)
    assert len(rows)==len(ref)==1944
    save('query_rows.json',rows)
    return {label:stats([r[label]for r in rows])for label in ['retrieval','confirmation']}
if __name__=='__main__':
    result={'seed':17,'mode':sys.argv[2],'platform':platform.platform(),'unique':len(phrases)}
    if sys.argv[2]=='model':result['single_instruction']=timing_model()
    else:result.update(mapping=mapping(),query=query())
    save('summary.json',result);print(result)
    save('inputs.json',{str(p):fingerprint(p)for p in files})

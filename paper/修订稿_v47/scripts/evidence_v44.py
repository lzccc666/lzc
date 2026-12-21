"""以冻结配对和补偿向量复算表3.1分组，以同一时间窗复核表3.3。"""
from pathlib import Path
import gzip, lzma, math, json, sys, hashlib
D=Path(__file__).resolve().parents[1];P=D.parents[1];S=D/'sources';sys.path.insert(0,str(P))
from conceptgraph.completion.motion import robust_xy_speed
N=P/'outputs/results/nuscenes/validation/iterations';base=N/'nuscenes_selected99_single8_local_v1'
files={}
def use(p):
    files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
summary=json.loads(use(N/'selected69_range50_20261210_v1/summary.json').read_text());kept=summary['kept_scenes']
with gzip.open(use(N/'vehicle_center_selected99_20261208_v1/by_frame.jsonl.gz'),'rt') as f:
    offsets={(x['scene'],x['frame']):x['offsets'] for x in map(json.loads,f) if x['scene'] in kept}
trace=[];adjusted=[];car='a96cb2c1bd894e9aa320d7b8bb98c1d2';track='track-00000000'
for scene in kept:
    with gzip.open(use(base/f'evaluation/{scene}.jsonl.gz'),'rt') as f:
        ev={e['frame_idx']:e for e in map(json.loads,f)}
    path=use(next((base/scene).glob('frames.jsonl.*')));times={}
    with (lzma.open if path.suffix=='.xz' else gzip.open)(path,'rt') as f:
        for r in map(json.loads,f):
            i=r['frame_idx'];times[i]=r['official_sample_timestamp_s'];e=ev[i];a=e['result']['union6']['S2_6'];g=r['methods']['S2_6'];off=offsets[scene,i]
            pred={p['node_id']:p['center'][:2] for p in g['predictions']}
            for pair in a['metrics']['matches']:
                nid=a['prediction_node_ids'][pair['prediction_index']];t=e['evaluation_only_official'][pair['truth_index']]
                if nid in off:
                    raw=pred[nid];target=t['center'][:2];assert abs(math.dist(raw,target)-pair['distance_m'])<1e-6
                    adjusted.append([scene,i,nid,t['instance_token'],t['attribute_motion'],math.dist(raw,target),math.dist([x+y for x,y in zip(raw,off[nid])],target)])
                if scene=='scene-0027' and nid==track and 4<=i<=11:
                    n=next(n for n in g['nodes'] if n['node_id']==nid);m=n['measurement'];assert n['category']=='car' and t['instance_token']==car and n['motion_time']['current_update']
                    frames=[int(k.split(':')[1]) for k in m['observation_keys']];assert frames==list(range(frames[0],i+1))
                    centers=[next(u['center'] for u in ev[k]['evaluation_only_official'] if u['instance_token']==car) for k in frames]
                    ref=robust_xy_speed(centers,[times[k] for k in frames]);v=m['measured_raw_speed_mps']
                    assert n['motion_state']==('dynamic' if v>.5 else 'static') and (v>.5)==(ref>.5)
                    trace.append(dict(frame=i,window=frames,points=m['current_points'],support=m['current_support_fraction'],error=pair['distance_m'],speed=v,ref=ref,attribute=t['official_attributes'],state=n['motion_state']))
assert [r['frame']for r in trace]==list(range(4,12))
metrics={}
for key,rows in [('car',adjusted),('dynamic',[x for x in adjusted if x[4]=='dynamic'])]:
    b,a=[sum(t[j] for t in rows)/len(rows) for j in (5,6)];counts=summary['center']['complete']['union6_full'][key]['paired']['counts'];assert len(rows)==counts['corrected_baseline_matches']
    metrics[key]=dict(n=len(rows),before=b,after=a,reduction=100*(b-a)/b,better=sum(t[5]>t[6] for t in rows))
mae=sum(abs(t['speed']-t['ref']) for t in trace)/len(trace)
for name in ['conceptgraph/completion/motion.py','conceptgraph/navigation/lane_instruction_replay_20261211.py','scripts/lane_straight_natural_20261211.py','conceptgraph/completion/map_constraint_ablation.py']:use(P/name)
report=dict(metrics=metrics,scene='scene-0027',node=track,truth=car,trace=trace,mae=mae,columns=['scene','frame','node','truth','motion','before_m','after_m'],adjusted=adjusted,sha256=files)
(S/'第三章逐帧核验_v44.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(metrics,mae)

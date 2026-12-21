"""Independent dynamic-obstacle and identity audit for finalized follow trajectories."""
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union

from conceptgraph.completion.navsemantic_tasks_20261124 import route_measure, yaw
from conceptgraph.completion.reference_regions import load_reference_prior, object_polygon
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, angle_difference, swept_body_polygon

VEHICLE_CATEGORIES = ('car', 'truck', 'bus')
load_prior = lru_cache(4)(load_reference_prior)


def matched_instance(inp, pred, official, official_vehicle_ids):
    selected = pred['selected_node_id']
    if selected is None or not inp['prediction_history'] or not official:
        return None
    official = [o for o in official if o['instance_token'] in official_vehicle_ids]
    current = [p for p in inp['prediction_history'][-1]['objects'] if p['category'] in VEHICLE_CATEGORIES]
    if not official or not current:
        return None
    costs = np.linalg.norm(np.asarray([p['center'] for p in current])[:,None,:]-
                           np.asarray([o['translation'] for o in official])[None,:,:],axis=2)
    return next((official[j]['instance_token'] for i,j in zip(*linear_sum_assignment(costs))
                 if str(current[i]['node_id'])==selected and costs[i,j]<=3.),None)


def run(inp, pred, annotation, witness, official_vehicle_ids):
    target = annotation['target_instance_token']
    anchors = witness['future_official_anchors']
    official = anchors[0]['objects']
    chosen = matched_instance(inp,pred,official,official_vehicle_ids)
    trajectory = pred['predicted_states']
    record = dict(task_id=inp['task_id'], method_status=pred['status'],
                  selected_identity_correct=chosen==target, official_instance_matched=chosen,
                  trajectory_geometry_time_passed=False, predicted_trajectory_emitted=bool(trajectory),
                  failures=[], joint_success=False, checks=[])
    if not trajectory:
        return record
    states = [VehicleState(**r) for r in trajectory]
    route = dict(continuations=[dict(tokens=r['tokens'],line=LineString(r['line_xy']),
                                     polygon=shape(r['polygon_geojson'])) for r in witness['allowed_successor_routes']])
    stamp = np.array([r['time_s'] for r in anchors])
    by_anchor = [{o['instance_token']:o for o in r['objects']} for r in anchors]
    by_polygon = [{token:object_polygon(obj) for token,obj in frame.items()} for frame in by_anchor]
    envelopes = {}
    spec = VehicleSpec()
    road = load_prior(inp['map_location'])['drivable']
    issues = set()
    initial = np.asarray(inp['initial_rear_axle_world_pose'])
    if math.dist([states[0].x,states[0].y],initial[:2,3])>1e-6 or abs(angle_difference(states[0].yaw_rad,inp['initial_yaw_rad']))>1e-6:
        issues.add('initial_state_mismatch')
    for before,after in zip([states[0]]+states[:-1],states):
        intervals = [i for i in range(len(stamp)-1) if stamp[i]<=after.time_s+1e-8 and stamp[i+1]>=before.time_s-1e-8]
        window=tuple(range(min(intervals),max(intervals)+2))
        if window not in envelopes:
            by_instance = {}
            for i in window:
                for token,geometry in by_polygon[i].items():
                    by_instance.setdefault(token,[]).append(geometry)
            envelopes[window]=unary_union([unary_union(values).convex_hull for values in by_instance.values()])
        i=next((i for i in range(len(stamp)-1) if stamp[i]<=after.time_s+1e-8 and after.time_s<=stamp[i+1]+1e-8),len(stamp)-2)
        lo,hi=by_anchor[i][target],by_anchor[i+1][target]
        alpha=(after.time_s-stamp[i])/(stamp[i+1]-stamp[i])
        target_xy=(1-alpha)*np.asarray(lo['translation'][:2])+alpha*np.asarray(hi['translation'][:2])
        same,distance=route_measure(route,[after.x,after.y],target_xy)
        gap=distance-spec.front_from_rear_axle_m-max(lo['size'][1],hi['size'][1])/2 if same else None
        target_yaw=yaw(lo)+alpha*angle_difference(yaw(hi),yaw(lo))
        sweep=swept_body_polygon(before,after,spec)
        on_road=bool(road.covers(sweep))
        safe=not sweep.intersects(envelopes[window])
        direction=abs(angle_difference(after.yaw_rad,target_yaw))<=math.radians(30.)
        tests=dict(road_sweep=on_road, obstacle_sweep=safe, same_directed_route=same,
                   gap=gap is not None and 5.<=gap<=60., heading=direction)
        issues.update(key for key,value in tests.items() if not value)
        record['checks'].append(dict(time_s=after.time_s,road=on_road,safe=safe,same_route=same,gap_m=gap,heading_ok=bool(direction)))
    if abs(states[-1].time_s-3.)>1e-8 or len(states)!=31:
        issues.add('time_horizon')
    start,finish=Point(states[0].x,states[0].y),Point(states[-1].x,states[-1].y)
    progress=[r['line'].project(finish)-r['line'].project(start) for r in route['continuations']
              if r['polygon'].covers(finish)]
    if not progress or max(progress)<.5: issues.add('no_forward_progress')
    record.update(failures=sorted(issues),trajectory_geometry_time_passed=not issues,
                  joint_success=(chosen==target and not issues))
    return record

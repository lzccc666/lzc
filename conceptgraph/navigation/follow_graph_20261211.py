"""Select an ahead vehicle in the predicted graph, then run a timed follow forecast."""
from functools import lru_cache
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from conceptgraph.completion.reference_regions import load_reference_prior
from conceptgraph.navigation.follow_rule_20261124 import POLICY, routes_from
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, angle_difference


@lru_cache(maxsize=4)
def lane_map(location):
    prior = load_reference_prior(location)
    entries = prior['lanes']
    lines = {e['token']: LineString(np.asarray(e['centerline'])[:, :2]) for e in entries}
    polygons = [Polygon(e['polygon']) for e in entries]
    return dict(entries=entries, lines=lines, tree=STRtree(polygons), lanes={e['token']: e for e in entries})


def tangent(line, s):
    a = line.interpolate(max(0., s-.25))
    b = line.interpolate(min(line.length, s+.25))
    return math.atan2(b.y-a.y,b.x-a.x)


def possible_lanes(index, xy, heading=None):
    p = Point(xy)
    lanes = []
    for i in index['tree'].query(p, predicate='covered_by'):
        token = index['entries'][i]['token']
        line = index['lines'][token]
        s = line.project(p)
        error = 0. if heading is None else abs(angle_difference(tangent(line, s), heading))
        if error <= math.radians(30):
            lanes.append((line.distance(p), error, token))
    return sorted(lanes)


def observations(history):
    tracks = {}
    for frame in history:
        for obj in frame['objects']:
            key = str(obj['node_id'])
            ts = obj['measurement_timestamp_s']
            # Keep the original geometric estimate first observed at this measurement.
            tracks.setdefault(key, {}).setdefault(ts, obj)
    return tracks


def estimate_velocity(samples, minimum_span=.4):
    times = sorted(samples)
    latest = times[-1]
    window = [t for t in times if latest-t <= 2.]
    if len(window) < 2 or latest-window[0] < minimum_span:
        return None, 0.
    first, last = window[0], window[-1]
    return (np.asarray(samples[last]['center'][:2])-samples[first]['center'][:2])/(last-first), last-first


def path_line(route, lanes):
    return LineString(np.concatenate([np.asarray(lanes[t]['centerline'])[:, :2] for t in route]))


def route_length_and_speed(ego, pose_heading, route, lanes, obj, velocity, odometry):
    used = list(route)
    while len(used) <= POLICY['maximum_lane_hops']:
        previous = lanes[used[-1]]
        choices = [(abs(angle_difference(float(lanes[n]['start_pose'][2]), float(previous['end_pose'][2]))), n)
                   for n in previous['outgoing'] if n in lanes and n not in used
                   and math.dist(previous['end_pose'][:2], lanes[n]['start_pose'][:2]) <= POLICY['maximum_lane_join_gap_m']]
        if not choices:
            break
        choices.sort()
        if len(choices) > 1 and choices[1][0]-choices[0][0] < math.radians(10):
            break
        used.append(choices[0][1])
    line = path_line(used, lanes)
    if len(odometry) < 2:
        return [], used, dict(trajectory_reason='INSUFFICIENT_PAST_ODOMETRY')
    a, b = odometry[max(0, len(odometry)-3)], odometry[-1]
    dt = b['time_s']-a['time_s']
    if dt <= 0:
        return [], used, dict(trajectory_reason='INVALID_ODOMETRY_TIME')
    ego_motion = (np.asarray(b['xy'])-a['xy'])/dt
    ego_speed = max(0., float(ego_motion@np.array([math.cos(pose_heading),math.sin(pose_heading)])))
    start = line.project(Point(ego))
    closest = line.interpolate(start)
    off = ego-np.array([closest.x,closest.y])
    goal = line.project(Point(obj['center'][:2]))
    yaw = tangent(line, goal)
    target_speed = max(0., float(velocity@np.array([math.cos(yaw),math.sin(yaw)])))
    dimensions = obj.get('extent')
    if dimensions is None or len(dimensions) < 2 or not np.isfinite(dimensions).all() or max(dimensions[:2]) <= 0:
        return [], used, dict(trajectory_reason='NO_PREDICTED_TARGET_EXTENT')
    spec = VehicleSpec()
    initial_gap = goal-start-spec.front_from_rear_axle_m-max(dimensions[:2])/2
    speed = max(0., min(POLICY['max_speed_mps'], ego_speed, target_speed+
                       POLICY['gap_gain_per_s']*(initial_gap-POLICY['desired_body_gap_m'])))
    states = []
    for t in np.linspace(0., POLICY['horizon_s'], 31):
        s = min(line.length,start+speed*t)
        p = line.interpolate(s)
        blend = min(1., float(t))
        x,y = np.array([p.x,p.y])+(1-blend)*off
        yaw = pose_heading+blend*angle_difference(tangent(line,s),pose_heading)
        states.append(dict(time_s=float(t), x=float(x), y=float(y), yaw_rad=yaw))
    return states, used, dict(estimated_ego_speed_mps=ego_speed, estimated_target_speed_mps=target_speed,
                             command_speed_mps=speed, predicted_initial_body_gap_m=initial_gap)


def infer(task, language):
    result = dict(task_id=task['task_id'], status='LANGUAGE_NOT_PARSED', selected_node_id=None,
                  selected_center=None, predicted_states=[], language=language, candidates=[],
                  GT_in_inference=False,past_only=True)
    if language['status'] != 'parsed':
        return result
    intent = language['intent']
    if intent['action'] != 'follow_vehicle' or intent['direction'] != 'ahead' or intent['lane_relation'] not in {None,'same_lane'}:
        result['status'] = 'LANGUAGE_NOT_FOLLOWABLE'
        return result
    history = task['prediction_history']
    if not history or not history[-1]['objects']:
        result['status'] = 'NO_CURRENT_GRAPH'
        return result
    ego = np.asarray(task['initial_rear_axle_world_pose'])[:2,3]
    heading = task['initial_yaw_rad']
    index = lane_map(task['map_location'])
    maps = index['lanes']
    starts = possible_lanes(index, ego, heading)
    if not starts:
        result['status'] = 'NO_DIRECTED_START_LANE'
        return result
    routes = {token: routes_from(maps[token],maps) for _,_,token in starts}
    traces = observations(history)
    ranked = []
    result['ego_lane_candidates'] = starts
    cats = set(POLICY['target_categories']) if intent['target_category']=='vehicle' else {intent['target_category']}
    for obj in history[-1]['objects']:
        if obj['category'] not in cats:
            continue
        node = str(obj['node_id'])
        age = task['issue_time_s']-obj['measurement_timestamp_s']
        v, span = estimate_velocity(traces[node])
        speed = float(np.linalg.norm(v)) if v is not None else 0.
        movement_heading = math.atan2(v[1],v[0]) if speed >= 1. else None
        record = dict(node_id=node, category=obj['category'], center=obj['center'], age_s=age,
                      track_span_s=span, speed_mps=speed, possible_routes=[])
        result['candidates'].append(record)
        if not 0 <= age <= POLICY['maximum_measurement_age_s']:
            record['reason']='stale';continue
        # Extrapolation only uses measured track motion, for at most the admitted age.
        center = np.asarray(obj['center'][:2])
        if v is not None and speed <= 25.:
            center = center + v*age
        track_obj = dict(obj, center=[*center,float(obj['center'][2])])
        for ego_off, ego_diff, start in starts:
            for target_off, target_yaw, end in possible_lanes(index, center, movement_heading):
                route = routes[start].get(end)
                if route is None:
                    continue
                line = path_line(route, maps)
                distance = line.project(Point(center))-line.project(Point(ego))
                if not POLICY['minimum_forward_m'] <= distance <= POLICY['maximum_forward_m']:
                    continue
                if any(len({t for t in maps[a]['outgoing'] if t in maps and
                            math.dist(maps[a]['end_pose'][:2], maps[t]['start_pose'][:2])<=POLICY['maximum_lane_join_gap_m']})>1
                       for a in route[:-1]):
                    continue
                record['possible_routes'].append(dict(tokens=route, ahead_m=distance,
                    ego_offset_m=ego_off, target_offset_m=target_off))
                score = (distance, ego_off+target_off, ego_diff+target_yaw, node)
                ranked.append((score, node, track_obj, route, v, span))
        if not record['possible_routes']:
            record['reason']='no_compatible_forward_directed_lane'
    if not ranked:
        result['status']='NO_FORWARD_PREDICTED_VEHICLE'
        return result
    ranked.sort(key=lambda x:x[0])
    _, node,obj,route,v,span = ranked[0]
    # Score identity against the actual stored observation, not extrapolated coordinates.
    current = next(o for o in history[-1]['objects'] if str(o['node_id'])==node)
    result.update(selected_node_id=node, selected_center=current['center'], selected_category=obj['category'],
                  selected_lane_tokens=route, selected_target_extrapolated_xy=obj['center'][:2], target_history_span_s=span)
    if v is None:
        result['status']='INSUFFICIENT_PAST_TARGET_MOTION';return result
    states, used, extra = route_length_and_speed(ego,heading,route,maps,obj,v,task['past_rear_axle_odometry'])
    result.update(status='PREDICTED_GEOMETRY_TIME_TRAJECTORY' if states else extra['trajectory_reason'],
                  predicted_states=states, trajectory_lane_tokens=used, **extra)
    return result

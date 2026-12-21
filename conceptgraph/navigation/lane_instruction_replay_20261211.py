"""Two instruction-driven navigation actions over the directed lane graph."""

import json
import math

import numpy as np
from shapely.geometry import LineString, Point

from conceptgraph.navigation.reference_guided_vehicle import reference_guided_vehicle
from conceptgraph.navigation.vehicle_geometry import (
    VehicleSpec, angle_difference, audit_executed_states,
)

FORWARD = "沿当前车道往前开十二米。"
RIGHT = "在前面的路口右转，驶入右转后的车道。"


def language_prompt(instruction):
    return (
        '把中文车载指令转为单个JSON，严格只含 action 和 distance_m。'
        'action取 keep_lane_forward（留在当前车道继续前行）或 turn_right（在前方路口右转）。'
        'distance_m是乘员明确说的前行米数，未说就填null。不要自行补充。'
        '“沿当前车道前进八米”输出 {"action":"keep_lane_forward","distance_m":8}。'
        '“前面的路口右拐”输出 {"action":"turn_right","distance_m":null}。'
        f'指令：{instruction}'
    )


def decode_answer(raw):
    parsed = json.loads(raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```'))
    if set(parsed) != {'action', 'distance_m'}:
        raise ValueError('unexpected_slot')
    action, distance = parsed['action'], parsed['distance_m']
    if action == 'keep_lane_forward' and type(distance) in (int, float) and 3 <= distance <= 30:
        return parsed
    if action == 'turn_right' and distance is None:
        return parsed
    raise ValueError('invalid_lane_instruction')


def goal_candidates(intent, start, prior):
    point = Point(start.x, start.y)
    matches = []
    lanes = prior.lanes
    for i in prior.index.query(point, predicate='within'):
        lane = lanes[prior.tokens[i]]
        if lane['lane_type'] != 'lane':
            continue
        line = prior.lines[lane['token']]
        progress = line.project(point)
        delta = abs(angle_difference(start.yaw_rad, heading(line, progress)))
        if delta <= math.radians(30):
            matches.append((line.distance(point), delta, lane['token'], progress))
    if not matches:
        return []
    _, _, token, progress = min(matches)
    line = prior.lines[token]
    if intent['action'] == 'keep_lane_forward':
        distance = intent['distance_m']
        projected = line.interpolate(progress)
        tangent = heading(line, progress)
        longitudinal_error = ((start.x-projected.x)*math.cos(tangent)
                              +(start.y-projected.y)*math.sin(tangent))
        if abs(longitudinal_error) <= .5 and line.length-progress >= distance+1.:
            return [dict(proposal([token], line, progress+distance), requested_distance_m=distance)]
        return []
    if not 0 <= line.length-progress <= 16.:
        return []
    proposals = []
    for connector in prior.transitions[token]:
        lane = lanes.get(connector)
        if lane is None or lane['lane_type'] != 'lane_connector':
            continue
        change = math.degrees(angle_difference(lane['end_pose'][2], lane['start_pose'][2]))
        if not -135 <= change <= -45:
            continue
        for nxt in prior.transitions[connector]:
            if nxt not in lanes or lanes[nxt]['lane_type'] != 'lane':
                continue
            last = prior.lines[nxt]
            if last.length < 7.:
                continue
            chain = [token, connector, nxt]
            combined = LineString(np.concatenate([lanes[c]['centerline'][:, :2] for c in chain]))
            goal = proposal(chain, last, 5.)
            goal['line'] = list(combined.coords)
            goal['connector_heading_change_deg'] = change
            proposals.append(goal)
    return sorted(proposals, key=lambda o: (LineString(o['line']).project(Point(o['goal_xy'])), o['lane_tokens']))


def heading(line, arc):
    a = line.interpolate(max(0., arc-.25))
    b = line.interpolate(min(line.length, arc+.25))
    return math.atan2(b.y-a.y, b.x-a.x)


def proposal(tokens, line, arc):
    point = line.interpolate(arc)
    return dict(lane_tokens=tokens, goal_xy=[point.x, point.y], goal_yaw=heading(line, arc), line=list(line.coords))


def build_corridor(prior, goal, obstacles):
    from conceptgraph.navigation.navstage2_20261124 import MethodCorridor
    return MethodCorridor([prior.lanes[t] for t in goal['lane_tokens']], prior.transitions, prior.road, obstacles)


def run_proposal(start, prior, goal, obstacles, budget_s):
    corridor = build_corridor(prior, goal, obstacles)
    return reference_guided_vehicle(start, goal['goal_xy'], goal['goal_yaw'], corridor,
                                    goal['line'], budget_s=budget_s)


def audit_route(states, prior, goal, obstacles):
    spec = VehicleSpec()
    corridor = build_corridor(prior, goal, obstacles)
    result = audit_executed_states(states, corridor.road, obstacles, spec)
    if not states:
        return result
    stages = corridor.initial_stages(states[0])
    for before, after in zip(states, states[1:]):
        stages = corridor.validate_step(before, after, stages, spec)['next_stages']
        if not stages:
            break
    endpoint = states[-1]
    position_error = math.dist((endpoint.x, endpoint.y), goal['goal_xy'])
    yaw_error = abs(math.degrees(angle_difference(endpoint.yaw_rad, goal['goal_yaw'])))
    dist = sum(math.dist((a.x,a.y), (b.x,b.y)) for a,b in zip(states, states[1:]))
    reached = position_error <= .65+1e-8 and yaw_error <= 12.+1e-8
    topology_pass = len(goal['lane_tokens'])-1 in stages
    requested = goal.get('requested_distance_m')
    distance_valid = requested is None or abs(dist-requested) <= 1.
    return dict(result, passed=result['passed'] and topology_pass and reached and distance_valid,
                requested_distance_m=requested, traveled_distance_pass=distance_valid,
                geometry_and_controls_pass=result['passed'], directed_lanes_pass=topology_pass,
                position_error_m=position_error, yaw_error_deg=yaw_error,
                trajectory_length_m=dist, duration_s=endpoint.time_s-states[0].time_s)

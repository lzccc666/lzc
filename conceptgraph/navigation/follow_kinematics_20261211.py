"""Replay a geometric three-second follow proposal as bounded bicycle controls."""
from dataclasses import asdict, replace
import math

import numpy as np
from shapely.geometry import LineString, Point

from conceptgraph.navigation.continuous_lane_trajectory_20261211 import reconstruct
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, angle_difference, step_vehicle


SPEC = replace(VehicleSpec(), max_speed_mps=15., max_acceleration_mps2=1.5, max_braking_mps2=3.)
LOOKAHEAD_SECONDS = .55
INITIAL_STEERING_RAD = 0.


def audit(states):
    """Check the kinematic increments without using the generator."""
    bad = set()
    if len(states) != 31:
        bad.add('horizon')
    for a,b in zip(states,states[1:]):
        dt = b['time_s']-a['time_s']
        if abs(dt-SPEC.dt_s)>1e-8:
            bad.add('time_step')
        acceleration = (b['speed_mps']-a['speed_mps'])/dt
        if not -SPEC.max_braking_mps2-1e-7 <= acceleration <= SPEC.max_acceleration_mps2+1e-7:
            bad.add('acceleration')
        if not 0 <= b['speed_mps'] <= SPEC.max_speed_mps or abs(b['steering_rad']) > SPEC.max_steering_rad+1e-7:
            bad.add('state_limit')
        if abs(b['steering_rad']-a['steering_rad']) > SPEC.max_steering_rate_radps*dt+1e-7:
            bad.add('steering_rate')
        travel = .5*(a['speed_mps']+b['speed_mps'])*dt
        turn = travel*math.tan(.5*(a['steering_rad']+b['steering_rad']))/SPEC.wheelbase_m
        if abs(angle_difference(b['yaw_rad']-a['yaw_rad'], turn))>1e-7:
            bad.add('yaw_residual')
        chord = travel*np.sinc(turn/(2*np.pi))
        heading = a['yaw_rad']+.5*turn
        if math.hypot(b['x']-a['x']-chord*math.cos(heading), b['y']-a['y']-chord*math.sin(heading))>1e-6:
            bad.add('translation_residual')
    return dict(passed=not bad, violations=sorted(bad), states=len(states))


def finalize(pred):
    raw = pred['predicted_states']
    if not raw:
        return pred
    initial = raw[0]
    state = VehicleState(**initial, speed_mps=min(SPEC.max_speed_mps,pred['estimated_ego_speed_mps']),
                         steering_rad=INITIAL_STEERING_RAD)
    arc = LineString([[p['x'],p['y']] for p in raw])
    end_heading = raw[-1]['yaw_rad']
    goal_speed = pred['command_speed_mps']
    states = [asdict(state)]
    controls = []
    for _ in range(30):
        station = arc.project(Point(state.x,state.y))
        ahead = station+max(2.8,LOOKAHEAD_SECONDS*state.speed_mps)
        target = arc.interpolate(min(ahead,arc.length))
        excess = max(0.,ahead-arc.length)
        x = target.x+excess*math.cos(end_heading)
        y = target.y+excess*math.sin(end_heading)
        distance = math.hypot(x-state.x,y-state.y)
        turn = angle_difference(math.atan2(y-state.y,x-state.x), state.yaw_rad)
        command = math.atan2(2*SPEC.wheelbase_m*math.sin(turn), max(.5,distance))
        acceleration = (goal_speed-state.speed_mps)/SPEC.dt_s
        state = step_vehicle(state, acceleration, command, SPEC)
        controls.append(dict(acceleration_mps2=acceleration,steering_command_rad=command))
        row = asdict(state)
        row['time_s'] = round(row['time_s'],9)
        states.append(row)
    control_audit = audit(states)
    rebuilt, curve = reconstruct([VehicleState(**row) for row in states], spec=SPEC, step=SPEC.dt_s)
    limits_pass = (curve['continuous_curvature'] and curve['max_curvature_per_m'] <= 1/SPEC.minimum_turn_radius_m+1e-8
                   and curve['max_steering_rate_radps'] <= SPEC.max_steering_rate_radps+1e-8)
    final_audit = dict(control_audit, seed_control_replayed=control_audit['passed'],
                       continuous_curve_limits_passed=limits_pass, passed=control_audit['passed'] and limits_pass)
    return dict(pred, reference_geometry_states=raw, control_integration_states=states,
                predicted_states=[asdict(row) for row in rebuilt], controls=controls,
                continuous_curve=curve, kinematic_audit=final_audit, motion_model='continuous_bicycle_3s_0.1s')

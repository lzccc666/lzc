"""Continuous steering reconstruction and conservative lane-trajectory check."""
from dataclasses import asdict
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from shapely import prepare
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from conceptgraph.completion.execution_direction_audit import minimum_cosine
from conceptgraph.navigation.lane_instruction_replay_20261211 import build_corridor
from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, angle_difference, footprint_polygon

STEP = .05
NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)
SPEC = VehicleSpec()


def reconstruct(raw, spec=SPEC, step=STEP):
    """Integrate continuous steering and piecewise-linear velocity on the retained clock."""
    if len(raw) < 2:
        raise ValueError('no_seed_trajectory')
    t = np.array([s.time_s for s in raw])
    speed_knots = np.array([s.speed_mps for s in raw])
    steer_knots = np.array([s.steering_rad for s in raw])
    if abs(t[0]) > 1e-8 or not np.allclose(np.diff(t), spec.dt_s, atol=1e-8, rtol=0):
        raise ValueError('invalid_seed_timing')
    if (np.max(np.abs(steer_knots)) > spec.max_steering_rad+1e-8 or
        np.max(speed_knots) > spec.max_speed_mps+1e-8 or
        np.max(np.diff(speed_knots)/spec.dt_s) > spec.max_acceleration_mps2+1e-8 or
        np.min(np.diff(speed_knots)/spec.dt_s) < -spec.max_braking_mps2-1e-8):
        raise ValueError('seed_control_out_of_limits')
    spline = PchipInterpolator(t, steer_knots)
    derivative = spline.derivative()
    critical = derivative.derivative().roots(extrapolate=False)
    rate = float(np.max(np.abs(derivative(np.r_[t, critical[np.isfinite(critical)]]))))
    if rate <= spec.max_steering_rate_radps+1e-8:
        steer = spline
        steering_method = 'pchip_rate_verified'
    else:
        steer = lambda seconds: np.interp(seconds, t, steer_knots)
        rate = float(np.max(np.abs(np.diff(steer_knots))/spec.dt_s))
        steering_method = 'continuous_piecewise_linear_steering'
    if rate > spec.max_steering_rate_radps+1e-8:
        raise ValueError('steering_rate_limit')
    def speed(seconds):
        return np.interp(seconds, t, speed_knots)

    def angular_velocity(seconds):
        return speed(seconds)*np.tan(steer(seconds))/spec.wheelbase_m

    n = round(t[-1]/step)
    clock = np.linspace(0, t[-1], n+1)
    half = np.diff(clock)/2
    timed_nodes = clock[:-1,None]+half[:,None]*(1+NODES)
    angle_steps = half*np.sum(angular_velocity(timed_nodes)*WEIGHTS, axis=1)
    angles = raw[0].yaw_rad+np.r_[0.,np.cumsum(angle_steps)]
    node_half = (timed_nodes-clock[:-1,None])/2
    inner_nodes = clock[:-1,None,None]+node_half[:,:,None]*(1+NODES)
    node_angles = angles[:-1,None]+node_half*np.sum(angular_velocity(inner_nodes)*WEIGHTS, axis=2)
    vx, vy = speed(timed_nodes)*np.cos(node_angles), speed(timed_nodes)*np.sin(node_angles)
    xs = raw[0].x+np.r_[0.,np.cumsum(half*np.sum(vx*WEIGHTS,axis=1))]
    ys = raw[0].y+np.r_[0.,np.cumsum(half*np.sum(vy*WEIGHTS,axis=1))]
    states = [VehicleState(float(x),float(y),angle_difference(float(yaw),0),float(v),float(a),float(ti))
              for x,y,yaw,v,a,ti in zip(xs,ys,angles,speed(clock),steer(clock),clock)]
    max_steer = float(np.max(np.abs(steer_knots)))
    metrics = dict(continuous_curvature=True, interpolation=steering_method, sampling_dt_s=step,
                   max_steering_rate_radps=rate, max_curvature_per_m=math.tan(max_steer)/spec.wheelbase_m,
                   min_allowed_radius_m=spec.minimum_turn_radius_m,
                   integration='eight-point Gaussian quadrature over each control interval',
                   max_speed_mps=float(np.max(speed_knots)), max_abs_steering_rad=max_steer)
    return states, metrics


def audit_continuous(states, curve, prior, goal, obstacles, spec=SPEC):
    """Check resampled motion with analytic bounded deviations over every complete interval."""
    corridor = build_corridor(prior, goal, [])
    polygons, lines = corridor.polygons, corridor.lines
    road = corridor.road
    blocks = unary_union(obstacles)
    for obj in [road, blocks, *polygons]:
        prepare(obj)
    joins = [unary_union([a,b]) for a,b in zip(polygons,polygons[1:])]
    for obj in joins:
        prepare(obj)
    active = corridor.initial_stages(states[0])
    if not active:
        return dict(passed=False, reason='start_not_on_current_lane')
    vmax = curve['max_speed_mps']
    kmax = curve['max_curvature_per_m']
    rate = curve['max_steering_rate_radps']
    steer = curve['max_abs_steering_rad']
    distance = 0.
    bodies = [footprint_polygon(s,spec) for s in states]
    r = math.hypot(spec.front_from_rear_axle_m,spec.width_m/2)
    for i, (a,b) in enumerate(zip(states,states[1:])):
        dt = b.time_s-a.time_s
        local_v = max(a.speed_mps,b.speed_mps)
        acc = (b.speed_mps-a.speed_mps)/dt
        if not -spec.max_braking_mps2-1e-8 <= acc <= spec.max_acceleration_mps2+1e-8:
            return dict(passed=False, reason='acceleration_limit', interval=i)
        p, q = Point(a.x,a.y), Point(b.x,b.y)
        centroid_max_acc = abs(acc)+local_v**2*kmax
        yaw_max_acc = abs(acc)*kmax+vmax*rate/(spec.wheelbase_m*math.cos(steer)**2)
        # For any point of the body, deviation from its tip-to-tip chord is
        # bounded by max(abs(second spatial derivative in time))*dt²/8.
        eps_body = (centroid_max_acc+r*(yaw_max_acc+(local_v*kmax)**2))*dt**2/8+1e-8
        sweep = unary_union([bodies[i],bodies[i+1]]).convex_hull.buffer(eps_body)
        if not road.covers(sweep) or blocks.intersects(sweep):
            return dict(passed=False, reason='continuous_swept_collision_or_boundary', interval=i)
        chord = LineString([p,q]) if p.distance(q)>1e-10 else p
        tube = chord.buffer(centroid_max_acc*dt**2/8+1e-8)
        mid = np.array([(a.x+b.x)/2,(a.y+b.y)/2])
        half_travel = local_v*dt/2+centroid_max_acc*dt**2/8+1e-8
        angle_limit = local_v*kmax*dt
        possible = set()
        for j in active:
            for k in (j,j+1):
                if k>=len(polygons) or not polygons[j].covers(p) or not polygons[k].covers(q):
                    continue
                region = polygons[j] if j==k else joins[j]
                if not region.covers(tube):
                    continue
                if k!=j:
                    end = corridor.lanes[j]['end_pose'][:2]
                    start = corridor.lanes[k]['start_pose'][:2]
                    if max(math.dist(v,w) for v in ((a.x,a.y),(b.x,b.y)) for w in (end,start))+half_travel > .75:
                        continue
                def positive(m):
                    line = lines[m]
                    indices = line.possible_nearest(mid,half_travel)
                    return all(minimum_cosine(a.yaw_rad-angle_limit, a.yaw_rad+angle_limit,
                                              line.headings[idx])>1e-10 for idx in indices)
                if local_v>1e-10 and not all(positive(m) for m in {j,k}):
                    continue
                possible.add(k)
        if not possible:
            return dict(passed=False,reason='continuous_directed_lane_assignment',interval=i)
        active = possible
        distance += .5*(a.speed_mps+b.speed_mps)*dt
    final = states[-1]
    pos = math.dist([final.x,final.y],goal['goal_xy'])
    yaw = abs(math.degrees(angle_difference(final.yaw_rad,goal['goal_yaw'])))
    requested = goal.get('requested_distance_m')
    dist_ok = requested is None or abs(distance-requested)<=1.
    valid = len(polygons)-1 in active and pos<=.65+1e-8 and yaw<=12.+1e-8 and dist_ok
    return dict(passed=valid,reason=None if valid else 'goal_pose_or_distance',
                audited_intervals=len(states)-1, trajectory_length_m=distance, duration_s=final.time_s,
                position_error_m=pos, yaw_error_deg=yaw, traveled_distance_pass=dist_ok)


def smooth_audit(seed, prior, goal, obstacles):
    states, curve = reconstruct(seed)
    audit = audit_continuous(states,curve,prior,goal,obstacles)
    return states, curve, audit

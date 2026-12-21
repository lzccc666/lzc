"""Generate and check review-only parking candidates on recorded geometry."""
from itertools import combinations
import math

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import comb
from shapely import intersects, prepare
from shapely.geometry import Point, LineString, MultiPoint
from shapely.ops import unary_union
from shapely.strtree import STRtree

from conceptgraph.navigation.vehicle_geometry import VehicleSpec, VehicleState, footprint_polygon
from conceptgraph.scenegraph.relation_single8_20261125 import direction_for_delta

SPEC = VehicleSpec()
CLEARANCE = .12
CENTER_SHIFT = (SPEC.front_from_rear_axle_m - SPEC.rear_overhang_m) / 2


def axis(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def left(forward):
    return np.array([-forward[1], forward[0]])


def signed_angle(a, b):
    return (a-b+math.pi)%(2*math.pi)-math.pi


def xy(p):
    return np.array(p.coords[0][:2])


def local_road(model, point, radius=55):
    region = point.buffer(radius)
    return unary_union([model.bounds[i] for i in model.bounds_tree.query(region, predicate='intersects')]).intersection(region)


def nearest_heading(model, position, preferred):
    point = Point(position)
    indices = model.lane_tree.query(point, predicate='dwithin', distance=8.)
    headings = []
    for i in indices:
        line = model.centerlines[i]
        s = line.project(point)
        delta = xy(line.interpolate(min(s+.3, line.length))) - xy(line.interpolate(max(s-.3, 0)))
        if np.linalg.norm(delta) > 1e-6:
            yaw = math.atan2(delta[1], delta[0]); error = abs(signed_angle(yaw, preferred))
            if error < math.radians(75):
                headings.append((line.distance(point) + error, yaw, int(i)))
    return min(headings) if headings else (None, preferred, None)


def support(obj, forward, lat):
    coords = np.asarray(obj['polygon'].exterior.coords)[:-1,:2] - obj['center']
    return np.min(coords @ forward), np.max(coords @ forward), np.max(np.abs(coords @ lat))


def target_candidates(kind, model, start, drive, objects, *, official=False):
    origin = np.array([start.x, start.y]); fwd = axis(start.yaw_rad)
    seen = [o for o in objects if 3.0 < np.linalg.norm(o['center']-origin) <= 35.
            and (o['center']-origin)@fwd >= 2.]
    cars = [o for o in seen if o['category']=='car' and o['stationary']]
    if kind == 'pedestrian_curb':
        for person in seen:
            if person['category']!='pedestrian' or direction_for_delta(person['center']-origin,fwd) not in ('front','front_right','front_left'):
                continue
            q=Point(person['center']); arc=drive.boundary.project(q); edge=xy(drive.boundary.interpolate(arc))
            if q.distance(Point(edge)) > 3.25:
                continue
            if not any(model.walks[i].buffer(.4).covers(q) for i in model.walk_tree.query(q,predicate='dwithin',distance=.4)):
                continue
            _, yaw, lane = nearest_heading(model, edge, start.yaw_rad)
            u=axis(yaw); v=left(u)
            # Choose the side from its road coverage. Slide parallel to the curb
            # in small increments to allow reconstruction from a real rear axle.
            for along in (0., 1., -1., 2., -2., 3., -3.):
                for inward in (1.2, 1.45, 1.75):
                    for sign in (1., -1.):
                        center=edge+along*u+sign*inward*v
                        if np.linalg.norm(center-person['center']) <= 6.:
                            yield (float(np.linalg.norm(center-person['center']))+.06*abs(along), center, yaw, [person], lane,
                                   dict(curb_point=edge.tolist(), requested_relation='ego front sector; pedestrian near road boundary'))
    elif kind == 'behind_vehicle':
        for vehicle in cars:
            center=vehicle['center']
            if direction_for_delta(center-origin,fwd)!='front_right':
                continue
            _, lane_yaw, lane = nearest_heading(model, center, start.yaw_rad)
            yaw = vehicle.get('yaw') if official else lane_yaw
            if yaw is None or abs(signed_angle(yaw,start.yaw_rad))>math.radians(55):
                continue
            u=axis(yaw); v=left(u)
            back,_,_=support(vehicle,u,v)
            for gap in (1.8,2.4,1.2,.7,3.0):
                for lateral in (0.,-.28,.28,-.65,.65):
                    target=center+(back-gap-SPEC.length_m/2)*u+lateral*v
                    if (target-origin)@fwd >= 3.:
                        yield (abs(gap-1.8)+abs(lateral)*.6,target,yaw,[vehicle],lane,
                               dict(gap_m=gap, heading_source='official box' if official else 'local lane heading proxy',
                                    requested_relation='ego front-right sector then behind reference vehicle'))
    elif kind == 'between_vehicles':
        for a,b in combinations(cars,2):
            separation=np.linalg.norm(a['center']-b['center'])
            if not 3.6 <= separation <= 11.:
                continue
            mid=(a['center']+b['center'])/2
            _, lane_yaw, lane = nearest_heading(model, mid, start.yaw_rad)
            if official:
                yaw = a['yaw']
                # Both parked cars may face opposite ways across the bay.
                if abs(math.sin(signed_angle(yaw,b['yaw']))) > math.sin(math.radians(19.)):
                    continue
                orientations=(yaw,yaw+math.pi)
            else:
                d=(a['center']-b['center'])/separation
                inferred=math.atan2(d[1],d[0])+math.pi/2
                orientations=(inferred,inferred+math.pi,lane_yaw,lane_yaw+math.pi)
            for yaw in orientations:
                u=axis(yaw); v=left(u)
                a0,b0=sorted((a,b),key=lambda o:o['center']@v)
                delta=b0['center']-a0['center']
                if abs(delta@u) > 1.3 or abs(delta@v) < 3.6:
                    continue
                left_edge=max(np.asarray(a0['polygon'].exterior.coords)@v)
                right_edge=min(np.asarray(b0['polygon'].exterior.coords)@v)
                width=right_edge-left_edge
                if width<SPEC.width_m+2*CLEARANCE or width>7.0:
                    continue
                edge_mid=mid+(((left_edge+right_edge)/2)-mid@v)*v
                for shift in (0., -.45, .45):
                    ctr=edge_mid+shift*u
                    yield (float(width)+abs(shift),ctr,yaw,[a0,b0],lane,
                           dict(gap_width_m=float(width), requested_relation='two side-by-side stationary vehicles with spacing'))
    else:
        raise ValueError(kind)


def poly(points):
    result=Polynomial([0.]); n=len(points)-1
    p=Polynomial([0.,1.]); q=Polynomial([1.,-1.])
    for i,v in enumerate(points):
        result+=comb(n,i)*float(v)*p**i*q**(n-i)
    return result


def extrema(f):
    roots=f.deriv().roots()
    ts=[0.,1.,*(float(t.real) for t in roots if abs(t.imag)<1e-7 and 0<t.real<1)]
    y=f(ts) if isinstance(ts,np.ndarray) else f(np.asarray(ts))
    return y.min(),y.max()


def curve_segment(start, end, initial_travel, final_travel, a, b):
    u,v=axis(initial_travel),axis(final_travel)
    control=np.array([start,start+a*u,start+2*a*u,end-2*b*v,end-b*v,end])-start
    x,y=map(poly,control.T)
    vx,vy=x.deriv(),y.deriv(); ax,ay=vx.deriv(),vy.deriv()
    speed2=vx**2+vy**2
    d2min,d2max=extrema(speed2)
    if d2min<.09:
        return None
    cross=vx*ay-vy*ax
    # The nontrivial stationary values of kappa^2 solve 2 C' S - 3 C S'=0.
    roots=(2*cross.deriv()*speed2-3*cross*speed2.deriv()).roots()
    ts=np.asarray([0.,1.,*(float(r.real) for r in roots if abs(r.imag)<1e-7 and 0<r.real<1)])
    kmax=float(np.max(np.abs(cross(ts))/np.maximum(speed2(ts),1e-12)**1.5))
    if kmax > .99/SPEC.minimum_turn_radius_m:
        return None
    norm_a=float(np.linalg.norm(20*np.diff(control,n=2,axis=0),axis=1).max())
    norm_j=float(np.linalg.norm(60*np.diff(control,n=3,axis=0),axis=1).max())
    omega=math.sqrt(d2max)*kmax
    angular_acc=norm_j/math.sqrt(d2min)+2*omega*norm_a/math.sqrt(d2min)
    body_radius=math.hypot(SPEC.front_from_rear_axle_m,SPEC.width_m/2)
    bound=norm_a+body_radius*(angular_acc+omega**2)
    n=max(36,math.ceil(math.sqrt(bound/(8*.012))),math.ceil(math.sqrt(d2max)/.28))
    clock=np.linspace(0.,1.,n+1)
    pts=np.column_stack((x(clock),y(clock)))+start
    angles=np.arctan2(vy(clock),vx(clock))
    return pts,angles,1/(8*n*n)*bound,kmax,(control+start)


def audit_segment(segment, gear, drive, forbidden, obstacles):
    pts,angles,error,kmax,_=segment
    angles=angles if gear==1 else angles+math.pi
    states=[VehicleState(float(x),float(y),float(phi)) for (x,y),phi in zip(pts,angles)]
    bodies=[footprint_polygon(s) for s in states]
    length=float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())
    if len(forbidden) == 1:
        forbidden_poly = forbidden[0]
    else:
        forbidden_poly = unary_union(forbidden)
    obstacle_poly = unary_union(obstacles)
    prepare(forbidden_poly); prepare(obstacle_poly)
    for a,b in zip(bodies,bodies[1:]):
        corners=np.concatenate((np.asarray(a.exterior.coords)[:-1],np.asarray(b.exterior.coords)[:-1]))
        envelope=MultiPoint(corners).convex_hull.buffer((CLEARANCE+error)/math.cos(math.pi/32),quad_segs=8)
        if not drive.covers(envelope) or intersects(forbidden_poly,envelope) or intersects(obstacle_poly,envelope):
            return None
    return dict(poses=[[float(x),float(y),float(phi)] for (x,y),phi in zip(pts,angles)],gear=gear,
                arc_length_m=length, curvature_bound_per_m=kmax, sweep_chord_error_bound_m=error,
                curve_control_xy=segment[-1].tolist(), swept_intervals=len(pts)-1)


def fitted_segments(start, goal, gear, scales=(.22,.16,.27,.12,.32)):
    a=np.array([start.x,start.y]); b=np.array([goal.x,goal.y]); d=np.linalg.norm(b-a)
    if d<1.3:
        return
    orientation=0 if gear>0 else math.pi
    pairs=[(k,k) for k in scales]+[(.14,.25),(.25,.14),(.18,.30),(.30,.18)]
    for x,y in pairs:
        seg=curve_segment(a,b,start.yaw_rad+orientation,goal.yaw_rad+orientation,d*x,d*y)
        if seg is not None:
            yield seg


def plan(start, goal, kind, drive, forbidden, obstacles):
    for seg in fitted_segments(start,goal,1):
        audit=audit_segment(seg,1,drive,forbidden,obstacles)
        if audit and audit['arc_length_m'] <= math.dist((start.x,start.y),(goal.x,goal.y))*1.75+2:
            return [audit]
    if kind=='behind_vehicle':
        return staged_behind(start,goal,drive,forbidden,obstacles)
    if kind!='between_vehicles':
        return None
    # A stop-and-reverse cusp has matched body headings and zero endpoint
    # curvature in both geometric segments. Gear is exposed for human review.
    terminal_xy=np.array([goal.x,goal.y]); start_xy=np.array([start.x,start.y]); initial=axis(start.yaw_rad)
    desired=axis(goal.yaw_rad)
    for along in (6.,9.,12.):
        for slope in (0.,.25,-.25,.5,-.5,1.,-1.):
            mid=terminal_xy+along*desired+slope*along*left(desired)
            yaw=math.atan2(*(mid-terminal_xy)[::-1])
            if (mid-start_xy)@initial < 4.:
                continue
            switch=VehicleState(*mid,yaw)
            if not drive.covers(footprint_polygon(switch).buffer(CLEARANCE)):
                continue
            reverse=None
            for seg in fitted_segments(switch,goal,-1):
                reverse=audit_segment(seg,-1,drive,forbidden,obstacles)
                if reverse:
                    break
            if reverse is None:
                continue
            for seg in fitted_segments(start,switch,1):
                first=audit_segment(seg,1,drive,forbidden,obstacles)
                if first:
                    return [first,reverse]
    return None


def staged_behind(start,goal,drive,forbidden,obstacles):
    """Try a forward staging pose followed by a slow reverse into the gap."""
    terminal=np.array([goal.x,goal.y]); origin=np.array([start.x,start.y]); initial=axis(start.yaw_rad)
    desired=axis(goal.yaw_rad); lateral=left(desired)
    dr=(origin-terminal)@lateral
    side=1 if dr>=0 else -1
    forbidden_union=unary_union(forbidden); obstacle_union=unary_union(obstacles)
    prepare(forbidden_union); prepare(obstacle_union)
    for after in (7.,10.,13.,16.):
        for shift in (3.,5.,7.):
            for phi in (0.,.3*side,-.3*side):
                loc=terminal+after*desired+side*shift*lateral
                if (loc-origin)@initial < 7.:
                    continue
                pre=VehicleState(*loc,goal.yaw_rad+phi)
                body=footprint_polygon(pre).buffer(CLEARANCE/.998)
                if not drive.covers(body) or intersects(forbidden_union,body) or intersects(obstacle_union,body):
                    continue
                for seg in fitted_segments(pre,goal,-1,scales=(.22,.16,.27)):
                    second=audit_segment(seg,-1,drive,[forbidden_union],[obstacle_union])
                    if second:
                        break
                else:
                    continue
                for seg in fitted_segments(start,pre,1):
                    first=audit_segment(seg,1,drive,[forbidden_union],[obstacle_union])
                    if first:
                        return [first,second]
    return None

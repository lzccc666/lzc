"""Estimate a small inward correction from the visible side of a car."""

import numpy as np


def visible_surface_offset(points_xy, center_xy, lidar_xy):
    """Return an XY offset in meters when points support a single visible face."""
    if len(points_xy) < 8:
        return None

    surface_xy = np.median(points_xy, axis=0)
    toward_lidar = lidar_xy - surface_xy
    lidar_distance = np.linalg.norm(toward_lidar)
    if np.linalg.norm(center_xy - surface_xy) > 0.8 or lidar_distance < 2.0:
        return None

    eigenvalues, axes = np.linalg.eigh(np.cov(points_xy.T))
    if eigenvalues[1] <= 3.0 * eigenvalues[0]:
        return None

    normal, tangent = axes.T
    facing = (toward_lidar / lidar_distance) @ normal
    normal_span = np.ptp(np.quantile(points_xy @ normal, [0.1, 0.9]))
    tangent_span = np.ptp(np.quantile(points_xy @ tangent, [0.1, 0.9]))
    if abs(facing) < 0.85 or normal_span > 0.45 or tangent_span < 0.6:
        return None

    # The choice of eigenvector sign is arbitrary. Point away from the LiDAR.
    inward = -normal * np.sign(facing)
    surface_depth = np.median(points_xy @ inward)
    missing_half_span = (1.2 - normal_span) / 2
    distance = float(np.clip(surface_depth + missing_half_span - center_xy @ inward, 0.0, 0.6))
    return distance * inward if distance >= 0.1 else None


def current_car_observation(node, observations):
    measurement = node['measurement']
    if not node['motion_time']['current_update'] or not measurement['source_closed']:
        return None
    keys = measurement['observation_keys']
    if not keys or (measurement['current_support_fraction'] or 0) < 0.5:
        return None
    raw = observations.get(keys[-1])
    if raw is not None and raw['category'] == 'car' and len(raw.get('pixels_flat', [])) >= 8:
        return raw
    return None


def world_points_xy(raw, view):
    pose = np.asarray(view['camera_pose'])
    intrinsic = np.asarray(view['intrinsic'])
    rows, columns = np.divmod(np.asarray(raw['pixels_flat']), view['width'])
    depth = np.asarray(raw['depth_mm']) / 1000
    camera_points = np.column_stack((
        (columns - intrinsic[0, 2]) * depth / intrinsic[0, 0],
        (rows - intrinsic[1, 2]) * depth / intrinsic[1, 1],
        depth,
    ))
    return camera_points @ pose[:2, :3].T + pose[:2, 3]


def compensate_predictions(payload, views, lidar_origins):
    """Return S2_6 predictions with corrected XY centers and offsets by node ID."""
    observations = {raw['key']: raw for raw in payload['raw_observations']}
    offsets = {}
    for node in payload['nodes']:
        if node['category'] != 'car':
            continue
        raw = current_car_observation(node, observations)
        if raw is None:
            continue
        view = views[raw['source_key'][0]]
        token = raw['input_sensor_tokens']['lidar_token']
        if token != view['lidar_token'] or token not in lidar_origins:
            continue

        points = world_points_xy(raw, view)
        center = np.asarray(node['center_world_m'])[:2]
        offset = visible_surface_offset(points, center, lidar_origins[token])
        if offset is not None:
            offsets[node['node_id']] = offset

    predictions = []
    for prediction in payload['predictions']:
        offset = offsets.get(prediction['node_id'])
        if offset is not None:
            center = prediction['center']
            prediction = {**prediction, 'center': (np.asarray(center[:2]) + offset).tolist() + list(center[2:])}
        predictions.append(prediction)
    return predictions, offsets

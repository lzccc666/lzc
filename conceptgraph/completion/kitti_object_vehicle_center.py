"""KITTI Object adapter for the shared LiDAR visible-surface offset."""

import numpy as np

from conceptgraph.completion.depth import depth_support
from conceptgraph.completion.kitti_transfer import observations
from conceptgraph.scenegraph.vehicle_center import visible_surface_offset


def corrected_observations(detections, projected, calibration):
    baseline = observations(detections, projected)
    lidar_origin = calibration['R0_rect'] @ calibration['Tr_velo_to_cam'][:, 3]
    ground = [0, 2]
    corrected = []
    shifts = []
    for original, mask in zip(baseline, detections['mask'], strict=True):
        methods = dict(original['methods'])
        if original['category'] == 'car':
            for method, measured in original['methods'].items():
                current = measured['center_camera0']
                if current is None or measured['depth_evidence'].get('support_fraction', 1.0) < 0.5:
                    continue
                support, _ = depth_support(projected['depth'], mask, robust='robust' in method)
                points = projected['xyz_camera0'][support][:, ground]
                center = np.asarray(current)
                offset = visible_surface_offset(points, center[ground], lidar_origin[ground])
                if offset is not None:
                    center[ground] += offset
                    methods[method] = dict(measured, center_camera0=center.tolist())
                    shifts.append(dict(prediction_index=original['prediction_index'], method=method,
                                       offset_camera_xz_m=offset.tolist()))
        corrected.append(dict(original, methods=methods))
    return baseline, corrected, shifts

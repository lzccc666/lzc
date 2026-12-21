"""Export corrected S2 centers and retain an early-correction control."""

import numpy as np

from conceptgraph.completion.nuscenes_full_20261125_run import FullS2
from conceptgraph.scenegraph.node_motion_unified_20261125 import unified_nodes
from conceptgraph.scenegraph.vehicle_center import compensate_predictions, visible_surface_offset, world_points_xy


def export_corrected_centers(mapper, predictions, views, lidar_origins, timestamp):
    """Build the corrected output from completed tracking and current measurements."""
    nodes = unified_nodes(predictions, mapper.evidence_states(), mapper.resolve_evidence_id, timestamp)
    payload = dict(predictions=predictions, nodes=nodes, raw_observations=mapper._nm_raw.values())
    return compensate_predictions(payload, views, lidar_origins)


class _CorrectedMeasurements:
    def update(self, sparse, dense_predictions, dense_measurements, timestamp):
        mapper = self.mapper
        for observation in sparse:
            mapper.correct_measurement(observation, observation.get('_observation_key'))
        for obj in mapper.objects:
            observation = dense_measurements.get(obj['stable_object_id'])
            if observation is not None:
                source = mapper.measurement_sources[obj['mask_idx'][-1]]
                mapper.correct_measurement(observation, source['_observation_key'])
        return super().update(sparse, dense_predictions, dense_measurements, timestamp)


class VehicleCenterS2Mapper(FullS2):
    def __init__(self, cfg, classes):
        super().__init__(cfg, classes)
        layer = self.position_layer
        layer.__class__ = type('VehicleCenterPositionLayer', (_CorrectedMeasurements, type(layer)), {})

    def prepare_measurements(self, views, lidar_origins):
        self.measurement_views = views
        self.lidar_origins = lidar_origins
        self.center_corrections = []

    def correct_measurement(self, observation, key):
        if observation['category'] != 'car' or key is None:
            return
        raw = self._nm_raw.get(tuple(key))
        if raw is None or (raw['depth_evidence'].get('support_fraction') or 0) < 0.5:
            return
        camera = key[0]
        token = raw['input_sensor_tokens']['lidar_token']
        if token not in self.lidar_origins:
            return
        points_xy = world_points_xy(raw, self.measurement_views[camera])
        center = np.asarray(observation['center'], dtype=float)
        offset = visible_surface_offset(points_xy, center[:2], self.lidar_origins[token])
        if offset is not None:
            corrected = center.copy()
            corrected[:2] += offset
            observation['center'] = corrected
            self.center_corrections.append(dict(source_key=key, original_center_m=center.tolist(),
                                                corrected_center_m=corrected.tolist(), offset_xy_m=offset.tolist()))

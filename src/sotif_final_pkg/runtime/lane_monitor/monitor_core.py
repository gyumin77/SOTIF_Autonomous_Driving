"""ROS-independent, conservative projected wheel/boundary proximity checks."""
import math
import numpy as np
import cv2
from vehicle_geometry import world_geometry, transform_xy, pose_matrix
from odometry import rpy, matrix_quaternion
from departure import WHEELS, DepartureTracker, verification_errors
from alignment_diagnostics import forward_xy


def nearest_segment(point, points):
    a = np.asarray(points, dtype=float)
    d = np.roll(a, -1, axis=0)-a
    t = np.clip(np.sum((point-a)*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1e-20), 0, 1)
    distances = np.linalg.norm(a+t[:, None]*d-point, axis=1)
    j = int(np.argmin(distances))
    return float(distances[j]), j


class Monitor:
    def __init__(self, lane_map, geometry, band='road', odom_transform=(0, 0, 0), validation=None, failure_threshold=.3, max_gap=.2):
        if band not in ('road', 'outer_band', 'inner_band'):
            raise ValueError('Invalid band')
        self.map, self.geometry, self.band = lane_map, geometry, band
        self.transform = tuple(odom_transform)
        self.validation = validation or {}
        self.tracker = DepartureTracker(failure_threshold, max_gap)
        self.lines = {n: np.asarray(b['world_xy_m'], dtype=float) for n, b in lane_map['boundaries'].items()}

    def evaluate(self, x, y, yaw):
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError('Nonfinite odometry')
        tx, ty, theta = self.transform
        x, y = transform_xy([[x, y]], tx, ty, theta)[0]
        yaw += theta
        return self.evaluate_world_matrix(pose_matrix([x, y, 0, 0, 0, yaw]))

    def evaluate_world_matrix(self, matrix):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError('Invalid chassis transform')
        if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3)) or not np.isclose(np.linalg.det(matrix[:3, :3]), 1):
            raise ValueError('Nonrigid chassis transform')
        x, y, z = matrix[:3, 3]
        roll, pitch, yaw = rpy(matrix)
        forward = forward_xy(matrix)
        wheels, hull = world_geometry(self.geometry, x, y, yaw, matrix)
        shell, hole = {'road': ('outer', 'inner'), 'outer_band': ('outer', 'center'),
                       'inner_band': ('center', 'inner')}[self.band]
        results = {}
        for name, wheel in wheels.items():
            center = np.asarray(wheel['center'])
            checks = {}
            for key, line in self.lines.items():
                distance, idx = nearest_segment(center, line)
                boundary = self.map['boundaries'][key]
                half_paint = boundary['marking_width_m']/2
                nominal = distance-wheel['radius']-half_paint
                support = boundary['direct_white_support']
                checks[key] = {'distance_to_line_m': distance,
                               'projected_clearance_m': nominal,
                               'possible_contact': nominal <= boundary['uncertainty_m'],
                               'nominal_projection_overlap': nominal <= 0,
                               'segment_index': idx,
                               'segment_direct_white_support': bool(support[idx] and support[(idx+1) % len(support)]),
                               'boundary_uncertainty_m': boundary['uncertainty_m']}
            def inside(n):
                return cv2.pointPolygonTest(self.lines[n].astype(np.float32), tuple(map(float, center)), False) >= 0
            in_band = inside(shell) and not inside(hole)
            distance = min(checks[shell]['distance_to_line_m'], checks[hole]['distance_to_line_m'])
            margin = (distance if in_band else -distance)-wheel['radius']
            results[name] = dict(wheel, center_in_selected_band=in_band,
                                 selected_band_margin_m=margin, boundaries=checks)
        errors = verification_errors(self.validation)
        if set(wheels) != set(WHEELS):
            errors.append('four named wheel geometries required')
        lane_states = {}
        lane_band = self.validation.get('lane2_band')
        for name, wheel in results.items():
            state = 'UNKNOWN'
            if lane_band in ('outer_band', 'inner_band'):
                outer, inner = {'outer_band': ('outer', 'center'), 'inner_band': ('center', 'inner')}[lane_band]
                # A disk is disjoint from an annulus iff entirely beyond its shell
                # or entirely inside its hole. Tangency/uncertainty counts as overlap.
                point = tuple(map(float, wheel['center']))
                ds = cv2.pointPolygonTest(self.lines[outer].astype(np.float32), point, False)
                dh = cv2.pointPolygonTest(self.lines[inner].astype(np.float32), point, False)
                beyond = ds < 0 and wheel['boundaries'][outer]['distance_to_line_m'] > wheel['radius'] + self.map['boundaries'][outer]['uncertainty_m'] + 1e-9
                in_hole = dh > 0 and wheel['boundaries'][inner]['distance_to_line_m'] > wheel['radius'] + self.map['boundaries'][inner]['uncertainty_m'] + 1e-9
                state = 'OUTSIDE' if beyond or in_hole else 'INTERSECTS'
            wheel['lane2_state'] = state
            lane_states[WHEELS.get(name, name)] = state
        return {'lane2_wheel_states': lane_states, 'verification_errors': errors,
                'evaluation': 'UNKNOWN' if errors else 'UNOBSERVED',
                'world_pose': {'x_m': float(x), 'y_m': float(y), 'z_m': float(z), 'yaw_rad': float(yaw),
                               'quaternion_xyzw': matrix_quaternion(matrix), 'reference': 'chassis',
                               'forward_world_xy': forward.tolist(),
                               'heading_rad': float(np.arctan2(forward[1], forward[0]))},
                'band': self.band, 'wheels': results, 'hull_world_xy_m': hull.tolist(),
                'possible_contact': any(c['possible_contact'] for w in results.values() for c in w['boundaries'].values()),
                'selected_band_departure_candidate': any(w['selected_band_margin_m'] <= 0 for w in results.values()),
                'min_selected_band_margin_m': min(w['selected_band_margin_m'] for w in results.values()),
                'verified_boundary_violation': False,
                'contact_classification': 'estimated_contact_candidate',
                'status': 'PROVISIONAL: estimated texture boundaries, projected spheres, static wheel centers; live landmark alignment unverified'}


class RoadMonitor(Monitor):
    """Road annulus and XY centers; legacy paint diagnostics are supplemental."""
    def __init__(self, *args, **kwargs):
        from road_departure import RoadDepartureTracker
        super().__init__(*args, **kwargs)
        self.band = 'road'
        self.lines = {n: self.lines[n] for n in ('outer', 'inner')}
        self.tracker = RoadDepartureTracker(self.tracker.threshold, self.tracker.max_gap)

    def evaluate_world_matrix(self, matrix):
        from road_departure import center_states
        matrix = np.asarray(matrix, dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1]) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3)) or
            not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
            raise ValueError('Invalid rigid chassis transform')
        x, y, z = matrix[:3, 3]
        _, _, yaw = rpy(matrix)
        wheels, hull = world_geometry(self.geometry, x, y, yaw, matrix)
        states = center_states(self.lines, wheels)
        forward = forward_xy(matrix)
        for name, wheel in wheels.items():
            checks = {}
            for key in ('outer', 'inner'):
                distance, idx = nearest_segment(np.array(wheel['center']), self.lines[key])
                boundary = self.map['boundaries'][key]
                support = boundary['direct_white_support']
                checks[key] = dict(distance_to_line_m=distance, projected_clearance_m=distance,
                    possible_contact=False, nominal_projection_overlap=False,
                    segment_index=idx, segment_direct_white_support=bool(support[idx] and support[(idx+1)%len(support)]),
                    boundary_uncertainty_m=boundary['uncertainty_m'])
            inside = states[WHEELS[name]] == 'INSIDE'
            margin = min(c['distance_to_line_m'] for c in checks.values()) * (1 if inside else -1)
            wheel.update(road_state=states[WHEELS[name]], center_in_selected_band=inside,
                         selected_band_margin_m=margin, boundaries=checks)
        errors = [key+' unverified' for key in ('geometry', 'alignment')
                  if self.validation.get(key, {}).get('verified') is not True]
        observation_errors = [] if set(wheels) == set(WHEELS) else ['four named wheel centers required']
        return dict(road_wheel_states=states, verification_errors=errors, observation_errors=observation_errors,
                    world_pose=dict(x_m=float(x), y_m=float(y), z_m=float(z), yaw_rad=float(yaw),
                                    quaternion_xyzw=matrix_quaternion(matrix), reference='chassis',
                                    forward_world_xy=forward.tolist(), heading_rad=float(np.arctan2(forward[1],forward[0]))),
                    band='road', wheels=wheels, hull_world_xy_m=hull.tolist(), possible_contact=False,
                    selected_band_departure_candidate=any(v=='OUTSIDE' for v in states.values()),
                    min_selected_band_margin_m=min(w['selected_band_margin_m'] for w in wheels.values()),
                    verified_boundary_violation=False, contact_classification='not_used_center_criterion',
                    status='PROVISIONAL: extracted road annulus, static SDF wheel XY centers; runtime registration/geometry unverified')

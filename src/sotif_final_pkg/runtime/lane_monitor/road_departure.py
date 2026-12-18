"""Phase 1 center-only road metric. Classification is always provisional.

The legacy episode engine supplies conservative gap/unknown/reset handling;
no lane identity or paint/disk clearance participates in this metric.
"""
from departure import DepartureTracker, WHEELS


class RoadDepartureTracker(DepartureTracker):
    def update(self, result, stamp, epoch=0):
        errors = result.get('verification_errors', [])
        proxy = dict(result, lane2_wheel_states={k: ('INTERSECTS' if v == 'INSIDE' else v)
                     for k, v in result.get('road_wheel_states', {}).items()},
                     verification_errors=result.get('observation_errors', []))
        super().update(proxy, stamp, epoch)
        for key in ('evaluation', 'outside_wheel_count', 'warning', 'departure_duration_s',
                    'failure_event_id', 'confirmed_failure_count', 'departure_update', 'root_cause'):
            result[key] = proxy[key]
        result['evaluation'] = {'PASS': 'NORMAL', 'FAILURE': 'ROAD_DEPARTURE'}.get(result['evaluation'], result['evaluation'])
        result.update(metric='road_four_wheel_xy_centers_v1', metric_validity='PROVISIONAL',
                      verification_errors=errors,
                      provisional_reason='Track registration and runtime articulated wheel centers require independent verification')
        for event in self.events:
            event.update(metric='road_four_wheel_xy_centers_v1', metric_validity='PROVISIONAL')
        return result


def center_states(lines, wheels):
    import cv2
    import numpy as np
    states = {}
    for name, wheel in wheels.items():
        point = tuple(map(float, wheel['center']))
        outer = cv2.pointPolygonTest(np.asarray(lines['outer'], np.float32), point, False)
        inner = cv2.pointPolygonTest(np.asarray(lines['inner'], np.float32), point, False)
        # Boundary points are retained on-road; strictly inside the hole is off-road.
        states[WHEELS.get(name, name)] = 'INSIDE' if outer >= 0 and inner <= 0 else 'OUTSIDE'
    return states

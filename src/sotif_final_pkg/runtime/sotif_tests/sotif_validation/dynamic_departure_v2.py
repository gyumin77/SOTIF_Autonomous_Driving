"""Compare interpolated P3D wheel geometry and independent native Gazebo links."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from audit_departure_bag import ROOT, classify
from verify_departure_live_v411 import as_transform
from alignment_diagnostics import pose_error
from vehicle_geometry import inspect_vehicle, pose_matrix, world_geometry

MAX_INTERPOLATION_GAP = .06
CONTACT_DWELL = .30
EVENT_GAP = .20


def bracket(rows, stamps, stamp):
    index = bisect_left(stamps, stamp)
    if index < len(stamps) and abs(stamps[index] - stamp) < 1e-7:
        return rows[index], rows[index], 0.
    if not 0 < index < len(stamps):
        return None
    previous, next_row = rows[index - 1], rows[index]
    duration = next_row['sim_s'] - previous['sim_s']
    if not 0 < duration <= MAX_INTERPOLATION_GAP:
        return None
    return previous, next_row, (stamp - previous['sim_s']) / duration


def interpolate(rows, stamps, stamp):
    interval = bracket(rows, stamps, stamp)
    if interval is None:
        return None
    a, b, weight = interval
    x, y, received = [a[key] + weight * (b[key] - a[key])
                      for key in ('x_m', 'y_m', 'received_s')]
    yaw_a, yaw_b = a['heading_rad'] + math.pi/2, b['heading_rad'] + math.pi/2
    delta = math.atan2(math.sin(yaw_b-yaw_a), math.cos(yaw_b-yaw_a))
    yaw = yaw_a + weight * delta
    return pose_matrix((x, y, .011641, 0., 0., yaw)), received


def crossings(samples, kind):
    episodes = []
    start = previous = None
    for item in samples:
        time = item['stamp_s']
        if item[kind] != 'FULL' or (previous is not None and not 0 < time - previous <= EVENT_GAP):
            if start is not None and previous - start >= CONTACT_DWELL:
                episodes.append(dict(start_s=start, end_s=previous, duration_s=previous-start))
            start = None
        if item[kind] == 'FULL' and start is None:
            start = time
        previous = time
    if start is not None and previous - start >= CONTACT_DWELL:
        episodes.append(dict(start_s=start, end_s=previous, duration_s=previous-start))
    return episodes


def region(positions, contour, margin):
    states = classify(positions, contour, margin)
    count = list(states.values()).count('OUTSIDE')
    if count == 4:
        return 'FULL'
    if count >= 1:
        return 'PARTIAL'
    return 'UNKNOWN' if 'UNCERTAIN' in states.values() else 'IN_LANE'


def diagnose(folder, geometry, contours, margin):
    with (folder / 'odometry.csv').open() as f:
        p3d = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    pstamps = [x['sim_s'] for x in p3d]
    batches = defaultdict(dict)
    with (folder / 'native_poses.csv').open() as f:
        for row in csv.reader(f):
            if len(row) == 10:
                batches[int(row[0]) + int(row[1])*1e-9][row[2]] = as_transform(row)
    offsets = {entry['link']: entry['collision_pose'][:3] for entry in geometry['collisions']
               if entry['link'] in geometry['wheels'] and entry['type'] == 'sphere'}
    errors = []
    confusion = {}
    samples = []
    for stamp, native in sorted(batches.items()):
        interp = interpolate(p3d, pstamps, stamp)
        if interp is None or 'ego_vehicle::chassis' not in native:
            continue
        transform, received = interp
        vehicle = native['ego_vehicle']
        reference = vehicle @ native['ego_vehicle::chassis']
        physical = {name: {'center': (vehicle @ native[f'ego_vehicle::{name}'] @
                                      np.r_[offset, 1.])[:2].tolist()}
                    for name, offset in offsets.items()}
        nominal, _ = world_geometry(geometry, 0., 0., 0., transform)
        error = pose_error(transform, reference)
        error['wheel_xy_m'] = max(math.dist(physical[x]['center'], nominal[x]['center']) for x in physical)
        errors.append(error)
        item = dict(stamp_s=stamp, received_s=received,
                    chassis_x_m=float(reference[0,3]), chassis_y_m=float(reference[1,3]), **error)
        for name, bounds in contours.items():
            predicted = region(nominal, bounds, margin)
            actual = region(physical, bounds, margin)
            confusion.setdefault(name, Counter())[(actual, predicted)] += 1
            item[f'{name}_reference'] = actual
            item[f'{name}_interpolated'] = predicted
        samples.append(item)
    max_error = {name: max((x[name] for x in errors), default=None)
                 for name in ('position_error_m', 'rotation_error_rad', 'wheel_xy_m')}
    status = 'PASS' if (len(samples) >= 20 and max_error['position_error_m'] <= .15
                        and max_error['rotation_error_rad'] <= .03
                        and max_error['wheel_xy_m'] <= .15) else 'INCONCLUSIVE'
    motion = {}
    result_path = folder/'result.json'
    if result_path.is_file():
        motion = json.loads(result_path.read_text())
    start = motion.get('fault_wall_s')
    end = start + motion['stop_time_s'] + .5 if start and motion.get('stop_time_s') is not None else None
    stopping = [x for x in samples if start and end and start <= x['received_s'] <= end]
    stop_location = {name: dict(Counter(x[f'{name}_reference'] for x in stopping)) for name in contours}
    serialized = {name: {f'{a}->{b}': count for (a,b), count in pairs.items()}
                  for name, pairs in confusion.items()}
    summary = dict(geometry_classification=status, synchronized_pairs=len(samples),
                   native_samples=len(batches), maximum_interpolated_error=max_error,
                   region_confusion=serialized,
                   native_departure_episodes={k: crossings(samples, k+'_reference') for k in contours},
                   interpolated_departure_episodes={k: crossings(samples, k+'_interpolated') for k in contours},
                   stopping_segment_reference_states=stop_location,
                   stopping_test_classification=motion.get('classification'))
    return summary, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    geometry = inspect_vehicle(ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf')
    lane_map = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())
    boundaries = {name: np.asarray(b['world_xy_m'], np.float32)
                  for name, b in lane_map['boundaries'].items()}
    uncertainty = max(b['uncertainty_m'] for b in lane_map['boundaries'].values())
    contours = dict(selected_lane=(boundaries['outer'], boundaries['center']),
                    whole_road=(boundaries['outer'], boundaries['inner']))
    runs = []
    for index, folder in enumerate(args.evidence, 1):
        result, rows = diagnose(folder, geometry, contours, uncertainty)
        runs.append(dict(folder=str(folder), **result))
        if rows:
            with (args.output / f'wheel_samples_{index:02d}.csv').open('x', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(runs, indent=2)+'\n')
    print(json.dumps(runs, indent=2))


if __name__ == '__main__':
    main()

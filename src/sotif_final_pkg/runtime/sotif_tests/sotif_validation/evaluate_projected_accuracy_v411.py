"""Validate a simulator-only dynamic reference before scoring partial hypotheses."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

from nav_msgs.msg import Odometry
import numpy as np
from rclpy.serialization import deserialize_message

from project_front_reference_v411 import ROOT, ROI_START, ROWS, camera_setup, fit_intersections
from odometry import convert_pose

NAME_MAP = dict(left='center', right='outer')
MAX_SKEW_NS = 25_000_000


def p3d_series(bag, geometry):
    poses = {}
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db:
        topic, = db.execute("SELECT id FROM topics WHERE name='/odom'").fetchone()
        for data, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY id', (topic,)):
            msg = deserialize_message(data, Odometry)
            if (msg.header.frame_id, msg.child_frame_id) != ('world', 'base_link'):
                continue
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            point, q = msg.pose.pose.position, msg.pose.pose.orientation
            try:
                pose, _ = convert_pose(geometry, 'world', 'base_link', [point.x, point.y, point.z],
                                       [q.x, q.y, q.z, q.w])
            except ValueError:
                continue
            poses[stamp] = pose
    return poses, sorted(poses)


def reference(stamp, poses, timestamps, optical, intrinsic, contours):
    nearest = bisect_left(timestamps, stamp)
    options = timestamps[max(0, nearest-1):nearest+1]
    if not options:
        return None
    pose_stamp = min(options, key=lambda item: abs(item-stamp))
    if abs(stamp - pose_stamp) > MAX_SKEW_NS:
        return None
    camera = poses[pose_stamp] @ optical
    lanes = {side: [fit_intersections(contours[side], camera, intrinsic, row+ROI_START)
                    for row in ROWS] for side in NAME_MAP}
    return dict(**lanes, pose_skew_s=abs(stamp-pose_stamp) * 1e-9)


def distribution(values):
    if not values:
        return dict(rows=0, mae_px=None, rmse_px=None, max_px=None)
    return dict(rows=len(values), mae_px=float(np.mean(np.abs(values))),
                rmse_px=float(np.sqrt(np.mean(np.square(values)))),
                max_px=float(np.max(np.abs(values))))


def evaluate(trial, predictions, old, labels):
    optical, intrinsic = camera_setup()
    geometry = json.loads((ROOT / 'lane_monitor/data/vehicle_geometry.json').read_text())
    lane_map = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())
    contours = {name: np.asarray(lane_map['boundaries'][region]['world_xy_m'])
                for name, region in NAME_MAP.items()}
    poses, stamps = p3d_series(trial / 'input_bag/input_bag_0.db3', geometry)
    heldout = {}
    offsets = []
    checked = set()
    for item in labels['samples']:
        stamp = item['stamp_ns']
        observations = reference(stamp, poses, stamps, optical, intrinsic, contours)
        heldout[stamp] = observations
        if observations is None:
            continue
        for side in NAME_MAP:
            for label, estimate in zip(item[side], observations[side]):
                if estimate is not None and estimate['sensor_visible'] and label is not None:
                    offsets.append(estimate['x'] - label)
                    checked.add(stamp)
    visible = distribution(offsets)
    calibrated = (len(offsets) >= 8 and len(checked) >= 4
                  and visible['mae_px'] <= 4. and visible['max_px'] <= 8.)
    errors, offscreen = defaultdict(dict), defaultdict(dict)
    visibility_counts = defaultdict(lambda: dict(assessed_measured_rows=0, measured_rows_offscreen=0))
    evaluated_frames = defaultdict(set)
    if calibrated:
        rows, reported = {}, {}
        for item in predictions:
            if item['phase'] != 'blackout':
                continue
            candidates = {method: pred['centers'] for method, pred in item['methods'].items()
                          if pred.get('evidence') == 'partial_hypothesis'}
            rows[item['stamp_ns']] = candidates
            reported[item['stamp_ns']] = item['methods']
        for method, observations in old.items():
            for item in observations:
                if item['offset_s'] >= 0 and item['state'] == 'PARTIAL_TRACKING' and item['stamp_ns'] in rows:
                    rows[item['stamp_ns']][method] = item['inferred_centers']
        for stamp, candidates in rows.items():
            observations = reference(stamp, poses, stamps, optical, intrinsic, contours)
            if observations is None:
                continue
            for method, prediction in reported[stamp].items():
                for side in NAME_MAP:
                    if prediction.get(side, {}).get('kind') != 'measured':
                        continue
                    for bound in observations[side]:
                        if bound is not None:
                            visibility_counts[method]['assessed_measured_rows'] += 1
                            visibility_counts[method]['measured_rows_offscreen'] += int(not bound['sensor_visible'])
            for index, (left, right) in enumerate(zip(observations['left'], observations['right'])):
                if not left or not right or not 45 <= right['x'] - left['x'] <= 370:
                    continue
                center = (left['x'] + right['x']) / 2.
                for method, estimate in candidates.items():
                    delta = estimate[index] - center
                    evaluated_frames[method].add(stamp)
                    errors[method][(stamp, index)] = delta
                    if not (left['sensor_visible'] and right['sensor_visible']):
                        offscreen[method][(stamp, index)] = delta
    comparisons = {}
    if 'V4.10-B2' in errors:
        b2 = errors['V4.10-B2']
        for name, items in errors.items():
            if name == 'V4.10-B2':
                continue
            shared = b2.keys() & items.keys()
            comparisons[name] = dict(b2=distribution([b2[key] for key in shared]),
                                     alternative=distribution([items[key] for key in shared]))
    return dict(reference_classification='PASS' if calibrated else 'INCONCLUSIVE',
                synchronized_odometry=len(poses), visible_validation=visible,
                visible_distinct_frames=len(checked), visible_reference_by_stamp=heldout,
                inferred_center={name: dict(all_rows=distribution(list(items.values())),
                                               offscreen_rows=distribution(list(offscreen[name].values())),
                                               frames=len(evaluated_frames[name]))
                                 for name, items in errors.items()},
                common_partial_rows_vs_b2=comparisons,
                geometric_visibility_crosscheck=visibility_counts,
                control_eligible=False)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--b2', type=Path, required=True)
    parser.add_argument('--c', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.trial, read(args.predictions),
                              {'V4.10-B2': read(args.b2), 'V4.10-C': read(args.c)},
                              json.loads(args.labels.read_text())), indent=2))


if __name__ == '__main__':
    main()

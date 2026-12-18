"""Independently audit wheel-center departure on recorded Gazebo odometry."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'lane_monitor'))
from alignment_diagnostics import static_report
from odometry import convert_pose
from vehicle_geometry import inspect_vehicle, world_geometry

MAX_GAP = .20
OUT_DURATION = .30


def classify(wheels, contours, boundary_margin):
    outer, inner = contours
    states = {}
    for name, wheel in wheels.items():
        point = tuple(map(float, wheel['center']))
        signed = min(cv2.pointPolygonTest(outer, point, True),
                     -cv2.pointPolygonTest(inner, point, True))
        states[name] = ('UNCERTAIN' if abs(signed) <= boundary_margin else
                        'INSIDE' if signed > 0 else 'OUTSIDE')
    return states


def audit(bag, output):
    lane_map = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())
    geometry = inspect_vehicle(ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf')
    contours = {name: np.asarray(boundary['world_xy_m'], np.float32) for name, boundary
                in lane_map['boundaries'].items()}
    margin = max(boundary['uncertainty_m'] for boundary in lane_map['boundaries'].values())
    selected = (contours['outer'], contours['center'])
    road = (contours['outer'], contours['inner'])
    examples = {}
    for label, pose in {
            'start_lane': (-2.55, -22.7, 1.563693),
            'inside_infield': (0., 0., 0.),
            'outside_road': (0., -26.5, 1.57)}.items():
        wheels, _ = world_geometry(geometry, *pose)
        examples[label] = dict(pose=pose, selected_lane=classify(wheels, selected, margin),
                               whole_road=classify(wheels, road, margin))
    samples = Counter()
    frequencies = []
    durations = {'selected_lane': 0., 'whole_road': 0.}
    starts = dict.fromkeys(durations)
    episodes = []
    previous = None
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db, (
            output / 'trajectory.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('stamp_s', 'x_m', 'y_m', 'heading_rad', 'body_xy_speed_mps',
                         'selected_out_wheels', 'road_out_wheels'))
        for data, in db.execute('SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
                                "WHERE name = '/odom' ORDER BY messages.id"):
            msg = deserialize_message(data, Odometry)
            if (msg.header.frame_id, msg.child_frame_id) != ('world', 'base_link'):
                samples['different_odom_sources'] += 1
                continue
            position, orientation = msg.pose.pose.position, msg.pose.pose.orientation
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            try:
                chassis, _ = convert_pose(geometry, msg.header.frame_id, msg.child_frame_id,
                                          [position.x, position.y, position.z],
                                          [orientation.x, orientation.y, orientation.z, orientation.w])
            except ValueError:
                samples['invalid_pose'] += 1
                starts = dict.fromkeys(starts)
                continue
            if previous == stamp:
                samples['duplicate_timestamps'] += 1
                continue
            if previous is not None:
                gap = stamp - previous
                if not 0 < gap <= MAX_GAP:
                    starts = dict.fromkeys(starts)
                    samples['gap_or_reversal'] += 1
                else:
                    frequencies.append(gap)
            previous = stamp
            samples['valid_p3d'] += 1
            x, y = chassis[:2, 3]
            forward = -chassis[:2, 1]
            heading = math.atan2(forward[1], forward[0])
            wheels, _ = world_geometry(geometry, 0, 0, 0, chassis)
            row = [stamp, x, y, heading, math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)]
            for name, region in (('selected_lane', selected), ('whole_road', road)):
                states = classify(wheels, region, margin)
                count = list(states.values()).count('OUTSIDE')
                row.append(count)
                if count != 4:
                    starts[name] = None
                    continue
                if starts[name] is None:
                    starts[name] = stamp
                elapsed = stamp - starts[name]
                if elapsed >= OUT_DURATION and not any(
                        e['metric'] == name and e['start_s'] == starts[name] for e in episodes):
                    episodes.append(dict(metric=name, start_s=starts[name], crossed_threshold_s=stamp))
                durations[name] = max(durations[name], elapsed)
            writer.writerow(row)
    result = dict(classification='INCONCLUSIVE', known_configurations=examples, sample_counts=samples,
                  timestamp_gap_p95_s=float(np.percentile(frequencies, 95)) if frequencies else None,
                  nominal_median_hz=float(1/np.median(frequencies)) if frequencies else None,
                  four_out_longest_observed_s=durations, diagnostic_episodes=episodes,
                  observation_gap_limit_s=MAX_GAP, event_threshold_s=OUT_DURATION,
                  boundary_uncertainty_margin_m=margin, static_registration=static_report(lane_map, geometry),
                  runtime_pose_alignment_verified=False, ground_contact_verified=False,
                  limits=['full 3D world/base_link transform with SDF rest wheel offsets',
                          'does not observe rear articulation or tire contact patches',
                          'known configurations check logic against the provisional map',
                          'historical runner aborts at two samples, potentially censoring 0.30 s evidence'])
    (output / 'departure_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    print(json.dumps(audit(args.bag, args.output), indent=2))


if __name__ == '__main__':
    main()

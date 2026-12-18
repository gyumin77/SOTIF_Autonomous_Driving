"""Evaluate on identical recorded images using a frozen pre-blackout YOLO seed."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from interfaces_pkg.msg import DetectionArray

from curve_search_v48 import search_curve
from core_v46 import H, polygon_to_measure, search_lower_lane, search_lower_reacquire
from marking_guard_v46 import MarkingGuard
from refined_search_v49 import search_global_refined, search_lower_refined


def prior(trial, first_stamp):
    bag = trial / 'input_bag/input_bag_0.db3'
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db:
        detections = db.execute(
            'SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
            'WHERE name = ? ORDER BY timestamp DESC', ('/sotif/v43_blackout/detections',))
        for data, in detections:
            msg = deserialize_message(data, DetectionArray)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if stamp >= first_stamp:
                continue
            lane = max((item for item in msg.detections if item.class_name == 'lane2'
                        and len(item.mask.data) >= 3), key=lambda item: item.score, default=None)
            if lane is not None:
                seed = polygon_to_measure([(point.x, point.y) for point in lane.mask.data],
                                          (lane.mask.height, lane.mask.width))
                if seed is not None:
                    return seed, stamp
    raise ValueError(f'{trial.name}: no usable pre-window YOLO seed')


def errors(candidate, annotation):
    result = {'left_abs_error': [], 'right_abs_error': [], 'center_abs_error': []}
    for i, (left, right) in enumerate(zip(annotation['left'], annotation['right'])):
        if left is not None:
            result['left_abs_error'].append(abs(candidate.lefts[i] - left))
        if right is not None:
            result['right_abs_error'].append(abs(candidate.rights[i] - right))
        if left is not None and right is not None:
            result['center_abs_error'].append(abs(candidate.centers[i] - (left + right) / 2.))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('samples', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frames = json.loads((args.samples / 'frames.json').read_text())
    labels = json.loads((args.samples / 'manual_points.json').read_text())
    reports = []
    for trial in sorted(args.baseline.glob('trial_*')):
        subset = [f for f in frames if f['name'].startswith(trial.name + '_')]
        anchor, stamp = prior(trial, min(f['stamp_ns'] for f in subset))
        for frame in subset:
            image = cv2.imread(str(args.samples / (frame['name'] + '_camera.png')))
            for algorithm, search in [('v46_lower', search_lower_lane),
                                      ('v46_global', search_lower_reacquire), ('v48_curve', search_curve),
                                      ('v48_extended', partial(search_curve, extended_view=True)),
                ('v49_lower', search_lower_refined), ('v49_global', search_global_refined)]:
                started = time.perf_counter_ns()
                diagnostics = Counter()
                guard = MarkingGuard(image, H)
                lane = search(image, anchor, diagnostics=diagnostics, candidate_guard=guard)
                row = dict(frame=frame['name'], algorithm=algorithm, accepted=lane is not None,
                           seed_stamp_ns=stamp, seed=vars(anchor),
                           duration_ms=(time.perf_counter_ns() - started) / 1e6,
                           lane=vars(lane) if lane is not None else None,
                           diagnostics=dict(diagnostics + guard.counts))
                if lane is not None:
                    row.update(errors(lane, labels[frame['name']]))
                reports.append(row)
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()

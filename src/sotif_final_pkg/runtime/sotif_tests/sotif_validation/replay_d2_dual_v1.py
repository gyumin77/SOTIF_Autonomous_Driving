"""Replay fresh local/global dual search with and without KF-assisted association."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time

import cv2
from cv_bridge import CvBridge
from interfaces_pkg.msg import DetectionArray
import numpy as np
from sensor_msgs.msg import Image

from d2_dual_shadow_v1 import DualShadow
from d2_restricted import audit_reference, unavailable
from replay_v410b2 import extract_pair, message_ids, read_message, transitions
from summarize_observe import jsonl, latency, values


def replay(trial, output):
    stack, = trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    stack_rows = stack.read_text(errors='replace').splitlines()
    boundaries = {x['event']: x['time_monotonic'] for x in values(stack_rows, 'V43_BLACKOUT_EVENT ')}
    start, end = boundaries['START'], boundaries['END']
    begin, finish = start-1.7, end+.20
    frames = [row for row in jsonl(trial/'observer_frames.jsonl')
              if begin <= row['monotonic_ns']*1e-9 <= finish]
    detections = [row for row in values(stack_rows, 'V46_YOLO_ACCEPT ')
                  if begin <= row['monotonic'] < start]
    anchor_history = {key: DualShadow(key == 'kf') for key in ('measured', 'kf')}
    accepted = {key: {} for key in anchor_history}
    timings = {key: [] for key in anchor_history}
    counts = {key: Counter() for key in anchor_history}
    confirmed = {key: Counter() for key in anchor_history}
    missed = Counter()
    records = []
    bridge = CvBridge()
    lane = 'lane2'
    original = 'LOST'
    output.mkdir(parents=True, exist_ok=False)
    bag = (trial/'input_bag/input_bag_0.db3').resolve()
    with sqlite3.connect(f'{bag.as_uri()}?mode=ro', uri=True) as db, (output/'frames.jsonl').open('x') as stream:
        cameras = message_ids(db, '/sotif/adaptive_gamma/enhanced_image_raw', {row['stamp_ns'] for row in frames})
        yolo = message_ids(db, '/detections', {row['stamp_ns'] for row in detections})
        for now, kind, row in transitions(trial, frames, detections, begin, finish):
            if kind == 'mode':
                original = row['current']
                continue
            if kind == 'lane_change':
                lane = row['target']
                for tracker in anchor_history.values():
                    tracker.reset()
                continue
            stamp = row['stamp_ns']
            if kind == 'detection':
                message = read_message(db, yolo, stamp, DetectionArray)
                if message is None:
                    missed['yolo'] += 1
                    continue
                seed, centers = extract_pair(message, lane, bridge)
                for tracker in anchor_history.values():
                    tracker.seed(seed, centers, now, stamp)
                continue
            if not row['counters'].get('camera_frames'):
                continue
            message = read_message(db, cameras, stamp, Image)
            if message is None:
                missed['camera'] += 1
                continue
            image = bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            phase = 'normal' if now < start else 'blackout' if now < end else 'restored'
            evidence = {}
            for key, tracker in anchor_history.items():
                before = time.perf_counter_ns()
                status, measured, diagnostic = tracker.check(image, now, stamp)
                ms = (time.perf_counter_ns()-before)*1e-6
                if phase == 'blackout':
                    counts[key][status] += 1
                    if status != 'throttled':
                        timings[key].append(ms)
                    if status == 'measured_dual':
                        accepted[key][stamp] = np.asarray([measured.lefts, measured.rights])
                        confirmed[key][diagnostic['source']] += 1
                evidence[key] = dict(status=status, duration_ms=ms, diagnostic=diagnostic,
                                     lane=asdict(measured) if measured else None)
            sample = dict(phase=phase, offset_s=now-start, stamp_ns=stamp, original_state=original,
                          evidence=evidence)
            records.append(sample)
            stream.write(json.dumps(sample)+'\n')
    scores = audit_reference(accepted, trial)
    summary = dict(trial=str(trial), blackout_s=end-start, control_eligible=False,
                   missing_inputs=missed, methods={key: dict(counts=counts[key], accepted_sources=confirmed[key],
                    processing_ms=latency(timings[key]), projection=scores[key],
                    **unavailable(records, accepted[key])) for key in anchor_history})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    replay(args.trial,args.output)

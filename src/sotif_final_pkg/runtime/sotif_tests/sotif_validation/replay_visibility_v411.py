"""Compare V4.11 evidence paths on original OBSERVE camera callback sequences."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

import cv2
from cv_bridge import CvBridge
from interfaces_pkg.msg import DetectionArray
from sensor_msgs.msg import Image

from replay_v410b2 import extract_pair, message_ids, read_message, transitions
from core_v46 import LaneMeasure
from partial_policy_v410b2 import CENTER_TOLERANCE_PX, max_difference
from summarize_observe import jsonl, latency, values
from visibility_v411 import METHODS, VisibilityProbe


def report(items):
    blackout = [x for x in items if x['phase'] == 'blackout']
    attempted = [x for x in blackout if x['original_search']]
    counts = {}
    for method in METHODS:
        reductions = Counter()
        near_rejections = {side: Counter() for side in ('left', 'right')}
        for item in blackout:
            candidate = item['methods'][method]
            reductions[candidate.get('evidence', candidate.get('reason'))] += 1
            for side, counter in near_rejections.items():
                if side in candidate:
                    counter[candidate[side]['kind']] += 1
        states = Counter(x['methods'][method]['state'] for x in blackout)
        misses = [x for x in attempted if not x['original_candidate']]
        counts[method] = dict(
            evidence=reductions, states=states, side_results=near_rejections,
            dual_candidate_on_original_no_candidate=sum(
                x['methods'][method].get('evidence') == 'dual_candidate' for x in misses),
            partial_on_original_no_candidate=sum(
                x['methods'][method].get('evidence') == 'partial_hypothesis' for x in misses),
            processing_ms=latency([x['methods'][method]['duration_ms'] for x in blackout]))
    return dict(blackout_frames_assessed=len(blackout), original_searches=len(attempted),
                original_no_candidate=sum(not x['original_candidate'] for x in attempted),
                original_accepted=sum(x['original_accepted'] for x in attempted),
                methods=counts, control_eligible=False)


def benchmark(trial, output):
    stack, = trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    lines = stack.read_text(errors='replace').splitlines()
    boundaries = {x['event']: x['time_monotonic'] for x in values(lines, 'V43_BLACKOUT_EVENT ')}
    start, end = boundaries['START'], boundaries['END']
    begin, finish = start - 5., end + .20
    frames = [f for f in jsonl(trial / 'observer_frames.jsonl')
              if begin <= f['monotonic_ns'] * 1e-9 <= finish]
    detections = [x for x in values(lines, 'V46_YOLO_ACCEPT ') if begin <= x['monotonic'] <= finish]
    probes = {method: VisibilityProbe(method) for method in METHODS}
    bridge = CvBridge()
    anchor = None
    current = 'LOST'
    target = 'lane2'
    examined = []
    missing = Counter()
    output.mkdir(parents=True, exist_ok=False)
    bag = (trial / 'input_bag/input_bag_0.db3').resolve()
    with sqlite3.connect(f'{bag.as_uri()}?mode=ro', uri=True) as db, (output / 'frames.jsonl').open('x') as log:
        cameras = message_ids(db, '/sotif/adaptive_gamma/enhanced_image_raw',
                              {f['stamp_ns'] for f in frames})
        yolo = message_ids(db, '/detections', {x['stamp_ns'] for x in detections})
        pending_seed = None
        last_camera_time = None
        for now, kind, data in transitions(trial, frames, detections, begin, finish):
            if kind == 'mode':
                current = data['current']
                continue
            if kind == 'lane_change':
                target, anchor, pending_seed = data['target'], None, None
                for probe in probes.values():
                    probe.reset()
                continue
            stamp = data['stamp_ns']
            if kind == 'detection':
                msg = read_message(db, yolo, stamp, DetectionArray)
                if msg is None:
                    missing['detection'] += 1
                    continue
                seed, centers = extract_pair(msg, target, bridge)
                if seed is not None and seed.valid_rows == 3 and len(centers) == 3 and (
                        max_difference(seed.centers, centers) <= CENTER_TOLERANCE_PX):
                    pending_seed = seed
                continue
            if not data['counters'].get('camera_frames'):
                continue
            candidate = next((x['candidate'] for x in data['searches'] if x['candidate']), None)
            # Original V4.9 accepted duals are a shared prior for subsequent
            # observations. None of the alternative methods accesses future frames.
            accepted = bool(data['counters'].get('search_lower_dual_accepted', 0)
                            or data['counters'].get('search_global_dual_accepted', 0))
            if pending_seed is not None:
                anchor, pending_seed = pending_seed, None
            if last_camera_time is not None and now - last_camera_time > .20:
                for probe in probes.values():
                    probe.reset()
            last_camera_time = now
            msg = read_message(db, cameras, stamp, Image)
            if msg is None:
                missing['camera'] += 1
                for probe in probes.values():
                    probe.reset()
                continue
            image = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            outputs = {}
            for method, probe in probes.items():
                tick = time.perf_counter_ns()
                outputs[method] = probe.run(
                    image, anchor, now, stamp, current == 'NORMAL' and not data['searches'])
                outputs[method]['duration_ms'] = (time.perf_counter_ns() - tick) * 1e-6
            if accepted and candidate is not None:
                anchor = LaneMeasure(**candidate)
            phase = 'pre' if now < start else 'blackout' if now < end else 'recovered'
            item = dict(stamp_ns=stamp, offset_s=now-start, phase=phase, original_state=current,
                        original_candidate=candidate is not None, original_accepted=accepted,
                        original_search=bool(data['searches']), methods=outputs)
            examined.append(item)
            log.write(json.dumps(item) + '\n')
    summary = dict(trial=str(trial), missing_inputs=missing, **report(examined))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(benchmark(args.trial, args.output), indent=2))


if __name__ == '__main__':
    main()

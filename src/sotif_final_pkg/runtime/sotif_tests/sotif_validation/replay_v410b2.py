"""Replay frame and accepted detection callbacks from existing OBSERVE trials."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

import cv2
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from interfaces_pkg.msg import DetectionArray

from lane_tracker_v47 import CapturedOutput, IgnoredOutput, Yolov8InfoExtractor
from core_v46 import H, ROI_START, LaneMeasure, polygon_to_measure
from partial_policy_v410b2 import PreparedPartial
from partial_policy_v410c import BilateralPartial
from summarize_observe import cdr_stamp, jsonl, latency, values, window


class SilentLogger:
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


def extract_pair(message, target, bridge):
    detections = [d for d in message.detections if d.class_name == target and len(d.mask.data) >= 3]
    if not detections:
        return None, ()
    detection = max(detections, key=lambda item: item.score)
    seed = polygon_to_measure([(v.x, v.y) for v in detection.mask.data],
                              (detection.mask.height, detection.mask.width))
    output = CapturedOutput()
    extractor = SimpleNamespace(target_lane=target, show_image=False, cv_bridge=bridge,
                                publisher=output, roi_image_publisher=IgnoredOutput(),
                                get_logger=SilentLogger)
    Yolov8InfoExtractor.yolov8_detections_callback(extractor, message)
    if output.lane is None:
        return seed, ()
    return seed, tuple(float(p.target_x) for p in output.lane.target_points)


def message_ids(db, topic, stamps):
    ids = defaultdict(list)
    for row_id, header in db.execute(
            'SELECT messages.id, substr(data,1,12) FROM messages JOIN topics '
            'ON topics.id = messages.topic_id WHERE name = ? ORDER BY messages.id', (topic,)):
        stamp = cdr_stamp(header)
        if stamp in stamps:
            ids[stamp].append(row_id)
    return ids


def read_message(db, ids, stamp, message_type):
    if not ids.get(stamp):
        return None
    if len(ids[stamp]) != 1:
        raise ValueError(f'Ambiguous {message_type.__name__} identity {stamp}')
    data, = db.execute('SELECT data FROM messages WHERE id = ?', (ids[stamp][0],)).fetchone()
    return deserialize_message(data, message_type)


def transitions(trial, frames, detections, begin, end):
    timeline = jsonl(trial / 'observer_events.jsonl')
    modes = [x for x in timeline if x['type'] == 'mode']
    initial = [dict(x, monotonic=begin) for x in modes if x['monotonic'] < begin][-1:]
    target_changes = [x for x in timeline if x['type'] == 'lane_change']
    initial += [dict(x, monotonic=begin) for x in target_changes if x['monotonic'] < begin][-1:]
    event_log = initial + [x for x in modes + target_changes if begin <= x['monotonic'] <= end]
    return sorted(
        [(x['monotonic'], x['type'], x) for x in event_log] +
        [(x['monotonic_ns'] / 1e9, 'camera', x) for x in frames] +
        [(x['monotonic'], 'detection', x) for x in detections],
        key=lambda item: item[0])


def evaluate(trial, out, version):
    case, = trial.glob('two_lap_*/CASE_6003')
    lines = (case / 'driving_stack.log').read_text(errors='replace').splitlines()
    gate = {x['event']: x for x in values(lines, 'V43_BLACKOUT_EVENT ')}
    start, end = (gate[event]['time_monotonic'] for event in ('START', 'END'))
    begin, finish = start - 5., end + .5
    all_frames = jsonl(trial / 'observer_frames.jsonl')
    frames = [x for x in all_frames if begin <= x['monotonic_ns'] * 1e-9 <= finish]
    detections = [x for x in values(lines, 'V46_YOLO_ACCEPT ') if begin <= x['monotonic'] <= finish]
    shadow = PreparedPartial() if version == 'b2' else BilateralPartial()
    bridge = CvBridge()
    state, target = 'LOST', 'lane2'
    poses = []
    camera_states, search_frames = Counter(), []
    joined_before, prepared_before = [], []
    history = []
    latencies = defaultdict(list)
    missing = Counter()
    bag = (trial / 'input_bag/input_bag_0.db3').resolve()
    with sqlite3.connect(f'{bag.as_uri()}?mode=ro', uri=True) as db, (
            out / 'frames.jsonl').open('x') as stream, (out / 'joins.jsonl').open('x') as joins:
        camera_ids = message_ids(db, '/sotif/adaptive_gamma/enhanced_image_raw',
                                 {x['stamp_ns'] for x in frames})
        detection_ids = message_ids(db, '/detections', {x['stamp_ns'] for x in detections})
        for now, kind, recorded in transitions(trial, frames, detections, begin, finish):
            if kind == 'mode':
                state = recorded['current']
                continue
            if kind == 'lane_change':
                target = recorded['target']
                shadow.reset()
                continue
            stamp = recorded['stamp_ns']
            if kind == 'detection':
                message = read_message(db, detection_ids, stamp, DetectionArray)
                if message is None:
                    missing[kind] += 1
                    shadow.invalidate('missing_detection_bag_record')
                    continue
                seed, centers = extract_pair(message, target, bridge)
                result = shadow.accept_detection(now, stamp, seed, centers)
                if now < start:
                    joined_before.append((now, result['reason']))
                joins.write(json.dumps(dict(now=now, stamp_ns=stamp, result=result)) + '\n')
                continue
            delta = recorded['counters']
            accepted = delta.get('search_lower_dual_accepted', 0) or delta.get('search_global_dual_accepted', 0)
            candidate = next((x['candidate'] for x in recorded['searches'] if x['candidate']), None)
            message = read_message(db, camera_ids, stamp, Image)
            image = bridge.imgmsg_to_cv2(message, desired_encoding='bgr8') if message is not None else None
            started = time.perf_counter()
            # A nearby timer transition represents the state on unsearched frames.
            # On a search frame V4.7 necessarily had already left its NORMAL gate.
            camera_state = 'LOST' if state == 'NORMAL' and recorded['searches'] else state
            if image is None:
                missing[kind] += 1
                result = shadow.invalidate('missing_camera_bag_record')
            elif delta.get('camera_frames'):
                kwargs = {'original_searched': bool(recorded['searches'])} if version == 'c' else {}
                result = shadow.observe_camera(now, stamp, image, camera_state,
                                               LaneMeasure(**candidate) if accepted else None, **kwargs)
            elif delta.get('out_of_order_frame') and stamp == shadow.last_frame_stamp:
                result = shadow.report('UNAVAILABLE', 'duplicate_camera')
            else:
                result = shadow.invalidate('invalid_or_reversed_camera')
            if result['state'] != 'SKIPPED':
                latencies[result['state']].append((time.perf_counter() - started) * 1000)
            offset = now - start
            if offset < 0 and result.get('ready'):
                prepared_before.append(offset)
            if start <= now < end:
                camera_states[result['state']] += 1
                if recorded['searches']:
                    search_frames.append((candidate is not None, result['state']))
            history.append(dict(offset_s=offset, stamp_ns=stamp, authoritative=camera_state,
                                original_search=bool(recorded['searches']), original_candidate=candidate is not None,
                                original_accepted=bool(accepted), **result))
            stream.write(json.dumps(history[-1]) + '\n')
            # Clean BEV tiles for an annotator. Predictions are logged elsewhere.
            if image is not None and (not poses or offset - poses[-1] >= .24):
                poses.append(offset)
                bev = cv2.warpPerspective(image, H, (640, 480))[ROI_START:]
                cv2.imwrite(str(out / f'raw_{stamp}.png'), bev)
    fields = ('offset_s', 'stamp_ns', 'authoritative', 'original_search', 'original_candidate',
              'original_accepted', 'state', 'reason', 'history', 'dual_age_s', 'source_dual_age_s')
    with (out / 'timeline.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(history)
    summary = dict(version=version, trial=str(trial), accepted_preblackout=len(joined_before),
                   preblackout_join_reasons=dict(Counter(reason for _, reason in joined_before)),
                   preblackout_ready_duals=len(prepared_before),
                   last_preblackout_ready_s=prepared_before[-1] if prepared_before else None,
                   blackout_camera_states=dict(camera_states), original_searches=len(search_frames),
                   original_no_candidates=sum(not present for present, _ in search_frames),
                   partial_on_no_candidate=sum(not present and result == 'PARTIAL_TRACKING'
                                               for present, result in search_frames),
                   unavailable_in_blackout=dict(Counter(x['reason'] for x in history
                       if 0 <= x['offset_s'] < end - start and x['state'] == 'UNAVAILABLE')),
                   reference_states=window(start, end, [x for x in jsonl(trial / 'observer_events.jsonl')
                                                         if x['type'] == 'mode']),
                   latency_ms={state: latency(items) for state, items in latencies.items()},
                   missing_bag_records=dict(missing), control_eligible=False,
                   replay_limitations=['accepted detection callback timestamps are recorded',
                       'missing/invalid detection callback times were not recorded by the historical observer',
                       'between observed mode transitions, offline replay uses the last reported mode'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--version', choices=('b2', 'c'), default='b2')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    print(json.dumps(evaluate(args.trial, args.output, args.version), indent=2))


if __name__ == '__main__':
    main()

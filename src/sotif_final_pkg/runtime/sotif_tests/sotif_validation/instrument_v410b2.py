"""Run V4.9 OBSERVE with V4.10-B2 shadow diagnostics on the same executor."""
from functools import wraps
import json
import os
from pathlib import Path
import sys
import time

import cv2
from rclpy.node import Node

import lane_tracker_v47 as observer
from input_integrity import stamp_ns
import lane_tracker_v46_visual as baseline
from partial_policy_v410b2 import PreparedPartial
from refined_search_v49 import search_global_refined, search_lower_refined


def main():
    directory = Path(os.environ['SOTIF_TRIAL_DIR'])
    baseline.HERE = directory
    original_subscribe = Node.create_subscription
    shadow = PreparedPartial()
    frame = None

    def trace_search(label, search):
        @wraps(search)
        def wrapped(*args, **kwargs):
            started = time.monotonic_ns()
            candidate = search(*args, **kwargs)
            frame['searches'].append(dict(
                source=label, duration_ms=(time.monotonic_ns() - started) / 1e6,
                candidate=vars(candidate) if candidate is not None else None,
                diagnostics=dict(kwargs.get('diagnostics') or {})))
            return candidate
        return wrapped

    with (directory / 'observer_frames.jsonl').open('x', buffering=1) as frame_log, (
            directory / 'shadow_detections.jsonl').open('x', buffering=1) as detection_log:

        def subscribe(node, msg_type, topic, original, qos, **kwargs):
            if original.__name__ == 'on_image':
                def on_image(msg):
                    nonlocal frame
                    started = time.monotonic_ns()
                    now = started / 1e9
                    stamp = stamp_ns(msg.header)
                    before = node.counts.copy()
                    frame = dict(stamp_ns=stamp, width=msg.width, height=msg.height, searches=[])
                    original(msg)
                    original_done = time.monotonic_ns()
                    counters = node.counts - before
                    state = node.state(now)
                    try:
                        if counters['camera_frames']:
                            image = node.cv.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                            accepted = node.search_anchor if (
                                counters['search_lower_dual_accepted'] or
                                counters['search_global_dual_accepted']) else None
                            result = shadow.observe_camera(now, stamp, image, state, accepted)
                        elif counters['out_of_order_frame'] and stamp == node.camera_frames.latest:
                            result = shadow.report('UNAVAILABLE', 'duplicate_camera')
                        else:
                            result = shadow.invalidate('invalid_or_reversed_camera')
                    except (ValueError, TypeError, cv2.error) as exc:
                        result = shadow.invalidate('shadow_error')
                        result['error'] = repr(exc)
                    finished = time.monotonic_ns()
                    frame.update(monotonic_ns=started, authoritative_state=state,
                                 counters=dict(counters), partial=result,
                                 duration_ms=(finished - started) / 1e6,
                                 original_duration_ms=(original_done - started) / 1e6,
                                 partial_duration_ms=(finished - original_done) / 1e6)
                    frame_log.write(json.dumps(frame) + '\n')
                    frame = None
                callback = on_image
            elif original.__name__ == 'on_detection':
                def on_detection(msg):
                    accepted = node.counts['normal_accepted']
                    missing = node.counts['yolo_target_missing']
                    invalid = sum(node.counts[key] for key in (
                        'seed_rejected', 'yolo_mask_exception', 'paired_extraction_error',
                        'normal_invalid_geometry', 'normal_placeholder_rejected'))
                    original(msg)
                    now = time.monotonic()
                    current_invalid = sum(node.counts[key] for key in (
                        'seed_rejected', 'yolo_mask_exception', 'paired_extraction_error',
                        'normal_invalid_geometry', 'normal_placeholder_rejected'))
                    if node.counts['normal_accepted'] != accepted:
                        started = time.monotonic_ns()
                        result = shadow.accept_detection(now, stamp_ns(msg.header), node.last_seed,
                                                         node.last_observation_points)
                        detection_log.write(json.dumps(dict(
                            stamp_ns=stamp_ns(msg.header), monotonic=now,
                            duration_ms=(time.monotonic_ns() - started) / 1e6, result=result)) + '\n')
                    elif node.counts['yolo_target_missing'] != missing or current_invalid != invalid:
                        result = shadow.invalidate('unusable_detection')
                        detection_log.write(json.dumps(dict(
                            stamp_ns=stamp_ns(msg.header), monotonic=now, result=result)) + '\n')
                callback = on_detection
            elif original.__name__ in ('on_target', 'on_clock'):
                def on_context(msg):
                    previous = (node.counts['lane_change'], node.counts['clock_rewind'])
                    original(msg)
                    if previous != (node.counts['lane_change'], node.counts['clock_rewind']):
                        shadow.reset()
                callback = on_context
            else:
                callback = original
            return original_subscribe(node, msg_type, topic, callback, qos, **kwargs)

        observer.search_lower_lane = trace_search('lower', search_lower_refined)
        observer.search_lower_reacquire = trace_search('global', search_global_refined)
        observer.search_bev_from_seed = trace_search('legacy', observer.search_bev_from_seed)
        Node.create_subscription = subscribe
        sys.argv.extend(['--event-log', str(directory / 'observer_events.jsonl')])
        try:
            observer.main()
        finally:
            Node.create_subscription = original_subscribe


if __name__ == '__main__':
    main()

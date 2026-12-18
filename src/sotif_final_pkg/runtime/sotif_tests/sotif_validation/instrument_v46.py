"""Run the protected observer with read-only callback and candidate instrumentation."""
from functools import wraps
import json
import os
from pathlib import Path
import sys
import time

from rclpy.node import Node
from sensor_msgs.msg import Image

SOURCE = Path(__file__).resolve().parents[1] / 'lane_tracking_v43_blackout'
sys.path.insert(0, str(SOURCE))
import lane_tracker_v46_visual as baseline


def main():
    output = Path(os.environ['SOTIF_TRIAL_DIR'])
    baseline.HERE = output
    observer = baseline
    version = os.environ.get('SOTIF_OBSERVER_VERSION', 'v46')
    if version in ('v47', 'v49'):
        import lane_tracker_v47 as observer
    if version == 'v49':
        from refined_search_v49 import search_global_refined, search_lower_refined
        observer.search_lower_lane = search_lower_refined
        observer.search_lower_reacquire = search_global_refined
    original_subscribe = Node.create_subscription

    with (output / 'observer_frames.jsonl').open('x', buffering=1) as log:
        frame = None

        def record_search(label, search):
            @wraps(search)
            def wrapped(*args, **kwargs):
                checked = []
                candidate_guard = kwargs.get('candidate_guard')
                if candidate_guard is not None and frame is not None:
                    def trace_guard(candidate):
                        allowed = candidate_guard(candidate)
                        checked.append({'allowed_by_guard': allowed, 'candidate': vars(candidate)})
                        return allowed
                    kwargs['candidate_guard'] = trace_guard
                started = time.monotonic_ns()
                candidate = search(*args, **kwargs)
                if frame is not None:
                    frame['searches'].append({
                        'source': label,
                        'duration_ms': (time.monotonic_ns() - started) / 1e6,
                        'candidate': vars(candidate) if candidate is not None else None,
                        'guard_candidates': checked,
                        'diagnostics': dict(kwargs.get('diagnostics') or {}),
                    })
                return candidate
            return wrapped

        def subscribe(node, msg_type, topic, callback, qos, **kwargs):
            if msg_type is Image and callback.__name__ == 'on_image':
                original = callback

                def callback(msg):
                    nonlocal frame
                    frame = {'stamp_ns': msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec,
                             'width': msg.width, 'height': msg.height, 'searches': []}
                    tracker = original.__self__
                    before = tracker.counts.copy()
                    started = time.monotonic_ns()
                    try:
                        return original(msg)
                    finally:
                        frame.update(monotonic_ns=started,
                                     duration_ms=(time.monotonic_ns() - started) / 1e6,
                                     counters=dict(tracker.counts - before))
                        log.write(json.dumps(frame) + '\n')
                        frame = None

            return original_subscribe(node, msg_type, topic, callback, qos, **kwargs)

        for label, name in [('lower', 'search_lower_lane'), ('global', 'search_lower_reacquire'),
                            ('legacy', 'search_bev_from_seed')]:
            setattr(observer, name, record_search(label, getattr(observer, name)))
        Node.create_subscription = subscribe
        sys.argv.extend(['--event-log', str(output / 'observer_events.jsonl')])
        try:
            observer.main()
        finally:
            Node.create_subscription = original_subscribe


if __name__ == '__main__':
    main()

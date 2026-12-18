"""Export accepted and pending candidate overlays tied to exact bag frames."""
import argparse
import json
from pathlib import Path
import sqlite3
import struct
import sys

import cv2
from cv_bridge import CvBridge
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from summarize_observe import cdr_stamp, jsonl, values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lane_tracking_v43_blackout'))
from core_v46 import H, ROWS, ROI_START


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    case, = args.trial.glob('two_lap_*/CASE_6003')
    lines = (case / 'driving_stack.log').read_text(errors='replace').splitlines()
    events = {e['event']: e['time_monotonic'] for e in values(lines, 'V43_BLACKOUT_EVENT ')}
    samples = {}
    for frame in jsonl(args.trial / 'observer_frames.jsonl'):
        now = frame['monotonic_ns'] / 1e9
        if not events['START'] <= now < events['END']:
            continue
        candidate = next((search['candidate'] for search in reversed(frame['searches'])
                          if search['candidate'] is not None), None)
        if candidate is None:
            continue
        count = frame['counters']
        name = None
        if count.get('search_accepted'):
            name = 'accepted'
        elif count.get('search_reacq_pending'):
            name = 'pending'
        if name is not None and name not in samples:
            samples[name] = frame, candidate
    assert {'accepted', 'pending'} <= samples.keys()
    path = (args.trial / 'input_bag/input_bag_0.db3').resolve()
    bridge = CvBridge()
    final = []
    with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
        for label, (frame, candidate) in samples.items():
            stamp = frame['stamp_ns']
            blob = struct.pack('<iI', *divmod(stamp, 10**9))
            data, = db.execute(
                'SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
                'WHERE name = ? AND substr(data,5,8) = ? LIMIT 1',
                ('/sotif/adaptive_gamma/enhanced_image_raw', blob)).fetchone()
            assert cdr_stamp(data[:12]) == stamp
            image = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding='bgr8')
            bev = cv2.warpPerspective(image, H, (640, 480))
            for key, color in [('lefts', (100, 245, 255)), ('rights', (100, 245, 255)),
                               ('centers', (150, 240, 100))]:
                pts = np.rint(np.column_stack((candidate[key], np.array(ROWS) + ROI_START))).astype(np.int32)
                cv2.polylines(bev, [pts], False, color, 2, cv2.LINE_AA)
            result = np.hstack((image, bev))
            cv2.rectangle(result, (0, 0), (1279, 49), (20, 20, 20), -1)
            cv2.putText(result, f'{label.upper()}    {candidate["kind"]}    source stamp {stamp} ns',
                        (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .68, (245, 245, 245), 1, cv2.LINE_AA)
            output = args.output / f'v49_candidate_{label}.png'
            if not cv2.imwrite(str(output), result):
                raise OSError(output)
            final.append(dict(image=output.name, status=label, frame=frame, candidate=candidate))
    (args.output / 'candidate_evidence.json').write_text(json.dumps(final, indent=2) + '\n')


if __name__ == '__main__':
    main()

"""Render OBSERVE camera evidence, annotated with the recorded observer state."""
import argparse
import json
from pathlib import Path
import sqlite3
import struct

import cv2
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from observe_gate import in_blackout
from summarize_observe import cdr_stamp, jsonl, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    case, = args.trial.glob('two_lap_*/CASE_6003')
    lines = (case / 'driving_stack.log').read_text(errors='replace').splitlines()
    boundary = {event['event']: event['time_monotonic']
                for event in values(lines, 'V43_BLACKOUT_EVENT ')}
    start, end = boundary['START'], boundary['END']
    frames = {f['stamp_ns']: f for f in jsonl(args.trial / 'observer_frames.jsonl')
              if in_blackout(f['monotonic_ns'] / 1e9, start, end)}
    transitions = [event for event in jsonl(args.trial / 'observer_events.jsonl') if event['type'] == 'mode']
    db = (args.trial / 'input_bag/input_bag_0.db3').resolve()
    output = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 480))
    if not output.isOpened():
        raise RuntimeError('could not open MP4 video writer')
    bridge = CvBridge()
    count = 0
    try:
        with sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True) as conn:
            stamps = [struct.pack('<iI', *divmod(stamp, 10**9)) for stamp in frames]
            rows = conn.execute(
                'SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
                'WHERE name = ? AND substr(data, 5, 8) IN (' + ','.join('?' for _ in stamps) +
                ') ORDER BY timestamp', ['/sotif/adaptive_gamma/enhanced_image_raw', *stamps])
            for data, in rows:
                stamp = cdr_stamp(data[:12])
                frame = frames[stamp]
                now = frame['monotonic_ns'] / 1e9
                mode = next((e['current'] for e in reversed(transitions) if e['monotonic'] <= now), 'UNKNOWN')
                msg = deserialize_message(data, Image)
                image = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8').copy()
                cv2.rectangle(image, (0, 0), (639, 39), (20, 20, 20), -1)
                text = f'CASE_6003 OBSERVE  {now - start:4.2f}s  {mode}'
                cv2.putText(image, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .61, (245, 245, 245), 1,
                            cv2.LINE_AA)
                output.write(image)
                count += 1
    finally:
        output.release()
    print(json.dumps({'written_frames': count, 'expected_frames': len(frames),
                      'video_rate_fps': 30, 'actual_blackout_s': end - start}))
    if count != len(frames):
        raise RuntimeError('some image frames were absent from the recording')


if __name__ == '__main__':
    main()

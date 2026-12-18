"""Export identical-frame evidence for independent annotation and replay."""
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

from summarize_observe import jsonl, values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lane_tracking_v43_blackout'))
from core_v46 import H, ROWS, ROI_START


def samples(trial):
    case, = trial.glob('two_lap_*/CASE_6003')
    lines = (case / 'driving_stack.log').read_text(errors='replace').splitlines()
    start, = [event['time_monotonic'] for event in values(lines, 'V43_BLACKOUT_EVENT ')
              if event['event'] == 'START']
    frames = [x for x in jsonl(trial / 'observer_frames.jsonl') if x['searches']]
    offsets = (.65, 1.30, 2.30, 3.70)
    selected = [min(frames, key=lambda x: abs(x['monotonic_ns'] / 1e9 - start - offset))
                for offset in offsets]
    return selected, start


def extract(trial, frames, output):
    bag = trial / 'input_bag/input_bag_0.db3'
    stamps = [f['stamp_ns'] for f in frames]
    blobs = [struct.pack('<iI', *divmod(stamp, 10**9)) for stamp in stamps]
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db:
        rows = db.execute(
            'SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
            'WHERE name = ? AND substr(data, 5, 8) IN (' + ','.join('?' for _ in blobs) + ')',
            ['/sotif/adaptive_gamma/enhanced_image_raw', *blobs])
        images = {}
        bridge = CvBridge()
        for data, in rows:
            image = deserialize_message(data, Image)
            stamp = image.header.stamp.sec * 10**9 + image.header.stamp.nanosec
            images[stamp] = bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
    for index, frame in enumerate(frames):
        stem = f'{trial.name}_{index + 1}'
        image = images[frame['stamp_ns']]
        roi = cv2.warpPerspective(image, H, (640, 480))[ROI_START:]
        cv2.imwrite(str(output / f'{stem}_camera.png'), image)
        cv2.imwrite(str(output / f'{stem}_bev.png'), roi)
        yield dict(name=stem, stamp_ns=frame['stamp_ns'], monotonic_ns=frame['monotonic_ns'])


def plot_grid(out, data):
    panels = []
    for item in data:
        roi = cv2.imread(str(out / (item['name'] + '_bev.png')))
        for x in range(40, 640, 40):
            cv2.line(roi, (x, 0), (x, 179), (90, 90, 90), 1)
            cv2.putText(roi, str(x), (x + 1, 174), cv2.FONT_HERSHEY_SIMPLEX, .29, (210, 210, 210))
        for y in ROWS:
            cv2.line(roi, (0, y), (639, y), (80, 75, 80), 1)
        cv2.putText(roi, item['name'], (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255))
        panels.append(roi)
    columns = 2
    cv2.imwrite(str(out / 'annotation_grid.png'),
                np.vstack([np.hstack(panels[i:i + columns]) for i in range(0, len(panels), columns)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    items = []
    for trial in sorted(args.baseline.glob('trial_*')):
        frames, start = samples(trial)
        for item in extract(trial, frames, args.output):
            item['blackout_offset_s'] = item['monotonic_ns'] / 1e9 - start
            items.append(item)
    (args.output / 'frames.json').write_text(json.dumps(items, indent=2) + '\n')
    plot_grid(args.output, items)


if __name__ == '__main__':
    main()

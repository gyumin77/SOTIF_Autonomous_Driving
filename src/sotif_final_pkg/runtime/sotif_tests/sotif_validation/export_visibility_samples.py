"""Export camera images and full BEV at fixed offsets without predictions."""
import argparse
import json
from pathlib import Path
import sqlite3

import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

from replay_v410b2 import message_ids, read_message
from core_v46 import H, ROI_START
from summarize_observe import jsonl, values

OFFSETS = (-2., -1.5, -1., -.75, -.5, -.25, 0., .25, .5, .75, 1., 2., 3.)


def export(trial, output):
    case, = trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    events = values(case.read_text(errors='replace').splitlines(), 'V43_BLACKOUT_EVENT ')
    start, = [x['time_monotonic'] for x in events if x['event'] == 'START']
    frames = [x for x in jsonl(trial / 'observer_frames.jsonl') if x['counters'].get('camera_frames')]
    offsets = {x['stamp_ns']: x['monotonic_ns'] / 1e9 - start for x in frames}
    chosen = [min(offsets, key=lambda stamp: abs(offsets[stamp] - relative)) for relative in OFFSETS]
    if len(set(chosen)) != len(chosen):
        raise ValueError('Sequence does not cover all planned offsets')
    bag = (trial / 'input_bag/input_bag_0.db3').resolve()
    bridge = CvBridge()
    records = []
    output.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(f'{bag.as_uri()}?mode=ro', uri=True) as db:
        ids = message_ids(db, '/sotif/adaptive_gamma/enhanced_image_raw', set(chosen))
        for index, (relative, stamp) in enumerate(zip(OFFSETS, chosen)):
            if abs(relative - offsets[stamp]) > .1:
                raise ValueError(f'No nearby camera sample at offset {relative}')
            frame = read_message(db, ids, stamp, Image)
            if frame is None:
                raise ValueError(f'Camera frame {stamp} missing from bag')
            image = bridge.imgmsg_to_cv2(frame, desired_encoding='bgr8')
            bev = cv2.warpPerspective(image, H, (640, 480))
            camera_name = f'{index:02d}_camera.png'
            bev_name = f'{index:02d}_full_bev.png'
            if not cv2.imwrite(str(output / camera_name), image) or not cv2.imwrite(str(output / bev_name), bev):
                raise RuntimeError(f'Write failed for camera frame {stamp}')
            records.append(dict(camera=camera_name, full_bev=bev_name, stamp_ns=stamp,
                                target_offset_s=relative, actual_offset_s=offsets[stamp],
                                lower_roi_start=ROI_START))
    (output / 'reference_images.json').write_text(json.dumps(records, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.trial, args.output)


if __name__ == '__main__':
    main()

"""Assess shadow recovery on the newly captured nominal target-absence interval."""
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
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from diagnose_d2_normal_geometry import fault_station
from d2_dual_shadow_v1 import DualShadow
from d2_restricted import audit_reference
from d2_ridge_shadow_v2 import RidgeShadow
from input_integrity import stamp_ns
from replay_v410b2 import extract_pair
from summarize_observe import cdr_stamp, latency

CAMERA = '/sotif/adaptive_gamma/enhanced_image_raw'


def observations(db, low, high):
    topic = dict(db.execute('SELECT name, id FROM topics'))
    result = []
    for name in (CAMERA, '/detections'):
        for identity, received, payload in db.execute(
                'SELECT id,timestamp,substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY id',
                (topic[name],)):
            stamp = cdr_stamp(payload)
            if stamp is not None and low <= stamp <= high:
                result.append((received, identity, name, stamp))
    return sorted(result)


def analyse(trial, output, ridge):
    nominal_fault_ns, _ = fault_station(trial)
    bag, = (trial/'input_bag').glob('*.db3')
    output.mkdir(parents=True, exist_ok=False)
    methods = {key: DualShadow(key=='kf') for key in ('measured','kf')}
    if ridge:
        methods['extended_ridge'] = RidgeShadow(False)
    counts = {key:Counter() for key in methods}
    selected = {key:{} for key in methods}
    timings = {key:[] for key in methods}
    mask_frames = {}
    receipt_frames = set()
    absence = False
    first_absence_stamp = None
    bridge = CvBridge()
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db, (output/'frames.jsonl').open('x') as file:
        events = observations(db, nominal_fault_ns-2_000_000_000, nominal_fault_ns+1_100_000_000)
        onset = events[0][0]
        missing = []
        for received, identity, channel, stamp in events:
            moment = (received-onset)*1e-9
            payload, = db.execute('SELECT data FROM messages WHERE id=?',(identity,)).fetchone()
            if channel == '/detections':
                msg = deserialize_message(payload, DetectionArray)
                seed, centers = extract_pair(msg,'lane2',bridge)
                absent = not any(d.class_name=='lane2' and len(d.mask.data)>=3 for d in msg.detections)
                if absent and first_absence_stamp is None:
                    first_absence_stamp = stamp
                absence = absent
                if stamp in receipt_frames:
                    for tracker in methods.values():
                        tracker.seed(seed,centers,moment,stamp)
                else:
                    mask_frames[stamp] = (seed, centers, moment)
                continue
            message = deserialize_message(payload,Image)
            if stamp_ns(message.header) != stamp:
                missing.append(stamp)
                continue
            receipt_frames.add(stamp)
            if stamp in mask_frames:
                seed, centers, actual = mask_frames.pop(stamp)
                if 0 <= moment-actual <= .10:
                    for tracker in methods.values():
                        tracker.seed(seed,centers,moment,stamp)
            image = bridge.imgmsg_to_cv2(message,desired_encoding='bgr8')
            details = {}
            for key, tracker in methods.items():
                start = time.perf_counter_ns()
                status, lane, diagnostic = tracker.check(image,moment,stamp)
                ms = (time.perf_counter_ns()-start)*1e-6
                if absence:
                    counts[key][status] += 1
                    if status != 'throttled':
                        timings[key].append(ms)
                    if status == 'measured_dual':
                        selected[key][stamp] = np.asarray([lane.lefts,lane.rights])
                details[key] = dict(status=status, geometry=asdict(lane) if lane else None,
                                    detail=diagnostic, processing_ms=ms)
            file.write(json.dumps(dict(stamp_ns=stamp, absence=absence, time_s=moment, methods=details))+'\n')
    scores = audit_reference(selected,trial)
    summary = dict(camera_stamp_errors=missing, first_absence_stamp=first_absence_stamp,
                   environmental_conditions=1, control_eligible=False, methods={
        key:dict(counts=counts[key], measured=len(selected[key]), projection=scores[key], processing_ms=latency(timings[key]))
        for key in methods})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--ridge', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    analyse(args.trial,args.output,args.ridge)

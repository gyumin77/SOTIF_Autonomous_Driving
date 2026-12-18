"""Compare a fixed horizon crop and luminance alternative on the recorded YOLO miss."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import time

import cv2
from cv_bridge import CvBridge
from interfaces_pkg.msg import Detection, DetectionArray, Mask, Point2D
from sensor_msgs.msg import Image
from ultralytics import YOLO

from diagnose_d2_normal_geometry import ROOT
from evaluate_projected_accuracy_v411 import distribution
from replay_v410b2 import extract_pair, message_ids, read_message
from summarize_observe import latency

CAMERA = '/sotif/adaptive_gamma/enhanced_image_raw'
CROP_TOP = 96
LUMINANCE_SCALE = .80


def diagnose(trial, independent, output):
    verified = [json.loads(line) for line in (independent/'paired_geometry.jsonl').read_text().splitlines()]
    selected = [row for row in verified if row['frame_paired']]
    model = YOLO(str(ROOT/'best.pt'))
    bridge = CvBridge()
    bag, = (trial/'input_bag').glob('*.db3')
    output.mkdir(parents=True, exist_ok=False)
    outcomes = defaultdict(Counter)
    errors = defaultdict(list)
    latencies = defaultdict(list)
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db, (output/'frames.jsonl').open('x') as file:
        stamps = {row['stamp_ns'] for row in selected}
        ids = message_ids(db,CAMERA,stamps)
        for sample in selected:
            stamp = sample['stamp_ns']
            msg = read_message(db,ids,stamp,Image)
            image = bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
            reference = sample['reference_visible_centers']
            category = sample['camera_geometry_classification']
            group = {'target_absent': 'miss', 'eligible_geometry': 'accepted'}.get(category, category)
            for method, candidate_image, shift in (
                    ('unchanged',image,0), ('crop_sky',image[CROP_TOP:,:],CROP_TOP),
                    ('dim_exposure',cv2.convertScaleAbs(image,alpha=LUMINANCE_SCALE),0)):
                t = time.perf_counter_ns()
                predicted, = model.predict(source=candidate_image, verbose=False, conf=.50, device='cpu')
                latencies[method].append((time.perf_counter_ns()-t)*1e-6)
                target = [i for i,c in enumerate(predicted.boxes.cls.cpu().tolist())
                          if predicted.names[int(c)]=='lane2']
                names = [predicted.names[int(c)] for c in predicted.boxes.cls.cpu().tolist()]
                lane = None
                score = None
                production = ()
                if target and predicted.masks is not None:
                    index = max(target,key=lambda i:float(predicted.boxes.conf[i]))
                    score = float(predicted.boxes.conf[index])
                    polygon = [Point2D(x=float(x),y=float(y)+shift) for x,y in predicted.masks.xy[index]]
                    detection = Detection(class_name='lane2', score=score,
                                          mask=Mask(width=640,height=480,data=polygon))
                    lane, production = extract_pair(DetectionArray(detections=[detection]),'lane2',bridge)
                key = f'{group}:{method}'
                outcomes[key]['frames'] += 1
                outcomes[key]['class_returned'] += bool(target)
                qualified = False
                if lane and lane.valid_rows==3:
                    outcomes[key]['valid_mask'] += 1
                    errors[key].extend(lane.centers[int(i)]-value for i,value in reference.items())
                    qualified = len(production)==3 and max(abs(a-b) for a,b in zip(lane.centers,production))<=35.
                    if qualified:
                        outcomes[key]['existing_geometry_gate'] += 1
                file.write(json.dumps(dict(stamp_ns=stamp, group=group, method=method, labels=names,
                    score=score, centers=lane.centers if lane else None,
                    left=lane.lefts if lane else None, right=lane.rights if lane else None,
                    valid_rows=lane.valid_rows if lane else 0, independent_center=reference,
                    production_centers=production, existing_geometry_gate=qualified))+'\n')
    summary = dict(confidence=.50, camera_geometry_changed=False, authoritative=False, outcomes=outcomes,
                   metrics={key:distribution(values) for key,values in errors.items()},
                   infer_ms={key:latency(values) for key,values in latencies.items()})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    diagnose(args.trial,args.reference,args.output)

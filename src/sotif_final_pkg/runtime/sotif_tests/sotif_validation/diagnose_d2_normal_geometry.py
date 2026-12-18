"""Score the exact accepted and rejected normal YOLO observations against evaluator pose."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3

import cv2
from cv_bridge import CvBridge
from interfaces_pkg.msg import DetectionArray
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from replay_v410b2 import extract_pair, message_ids, read_message
from core_v46 import H, ROI_START, ROWS
from evaluate_projected_accuracy_v411 import ROOT, camera_setup, distribution, p3d_series, reference
from input_integrity import stamp_ns


def fault_station(folder):
    result = json.loads((folder/'result.json').read_text())
    trigger = result['stop_trigger_wall_s']
    with (folder/'trajectory.csv').open() as file:
        odometry = list(csv.DictReader(file))
    if trigger is not None:
        closest = min(odometry, key=lambda row: abs(float(row['received_s'])-trigger))
    else:
        closest = min(odometry, key=lambda row: abs(float(row['forward_m'])-39.735684))
    return int(float(closest['sim_s'])*1e9), result


def mask_rows(detection):
    if detection is None:
        return None
    points = np.asarray([(v.x, v.y) for v in detection.mask.data], np.float32)
    if (points.ndim != 2 or not np.isfinite(points).all() or
            (detection.mask.height,detection.mask.width) != (480,640)):
        return None
    mask = np.zeros((480,640), np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
    warp = cv2.warpPerspective(mask,H,(640,480),flags=cv2.INTER_NEAREST)
    records = []
    for y in (row+ROI_START for row in ROWS):
        xs = np.flatnonzero(np.count_nonzero(warp[y-3:y+4],axis=0)>=2)
        if len(xs):
            records.append(dict(left=int(xs[0]), right=int(xs[-1]), xspan=int(xs[-1]-xs[0]),
                                center=float((xs[0]+xs[-1])/2.)))
        else:
            records.append(None)
    return records


def analyse(folder, output):
    stamp_at_fault, trial = fault_station(folder)
    model = json.loads((ROOT/'lane_monitor/data/vehicle_geometry.json').read_text())
    bounds = json.loads((ROOT/'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    contours = {side: np.asarray(bounds[name]['world_xy_m']) for side,name in (('left','center'),('right','outer'))}
    camera, intrinsic = camera_setup()
    bag, = (folder/'input_bag').glob('*.db3')
    poses, pose_stamps = p3d_series(bag,model)
    bridge = CvBridge()
    errors = defaultdict(list)
    counts = Counter()
    viewed = set()
    output.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db:
        detector_ids = db.execute("SELECT id FROM topics WHERE name = '/detections'").fetchone()
        if not detector_ids:
            raise ValueError('Bag contains no DetectionArray topic')
        dataset = []
        for wire, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY id', detector_ids):
            msg = deserialize_message(wire,DetectionArray)
            stamp = stamp_ns(msg.header)
            if stamp_at_fault-900_000_000 <= stamp <= stamp_at_fault+1_500_000_000:
                dataset.append((stamp,msg))
        camera_ids = message_ids(db,'/sotif/adaptive_gamma/enhanced_image_raw',{stamp for stamp,_ in dataset})
        with (output/'paired_geometry.jsonl').open('x') as stream:
            for stamp, msg in dataset:
                measured = [d for d in msg.detections if d.class_name=='lane2' and len(d.mask.data)>=3]
                detection = max(measured,key=lambda item:item.score,default=None)
                seed, centers = extract_pair(msg,'lane2',bridge)
                raw = mask_rows(detection)
                paired = read_message(db,camera_ids,stamp,Image)
                projected = reference(stamp,poses,pose_stamps,camera,intrinsic,contours)
                if detection is None:
                    classification = 'target_absent'
                elif seed is None or seed.valid_rows != 3:
                    classification = 'mask_not_three_valid_rows'
                elif len(centers) != 3:
                    classification = 'normal_planner_points_missing'
                elif max(abs(a-b) for a,b in zip(seed.centers,centers)) > 35.:
                    classification = 'normal_points_disagree_with_mask'
                else:
                    classification = 'eligible_geometry'
                counts[classification] += 1
                visible = {}
                if projected:
                    for i,(left,right) in enumerate(zip(projected['left'],projected['right'])):
                        if not (left and right and left['sensor_visible'] and right['sensor_visible']):
                            continue
                        world_x = (left['x']+right['x'])/2
                        visible[i] = world_x
                        if raw and raw[i] is not None:
                            errors[f'{classification}:mask'].append(raw[i]['center']-world_x)
                        if len(centers)==3:
                            errors[f'{classification}:planner'].append(centers[i]-world_x)
                item = dict(stamp_ns=stamp, relative_s=(stamp-stamp_at_fault)*1e-9,
                            frame_paired=paired is not None, projected=projected, target_count=len(measured),
                            camera_geometry_classification=classification, raw_mask_rows=raw,
                            target_score=detection.score if detection is not None else None,
                            mask_valid_rows=seed.valid_rows if seed is not None else 0,
                            production_centers=centers, reference_visible_centers=visible)
                stream.write(json.dumps(item)+'\n')
                if paired is not None and classification not in viewed and classification!='eligible_geometry':
                    viewed.add(classification)
                    image = bridge.imgmsg_to_cv2(paired,desired_encoding='bgr8')
                    cv2.imwrite(str(output/f'{classification}_{stamp}.png'),image)
    summary = dict(source=str(folder), event_sim_s=stamp_at_fault*1e-9, observed_result=trial['outcome'],
                   candidates=dict(counts), measurements={key:distribution(values) for key,values in errors.items()})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    analyse(args.trial,args.output)

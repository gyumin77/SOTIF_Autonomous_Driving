"""Pace independent YOLO views on recorded samples and score the existing deadlines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import time

import cv2
from cv_bridge import CvBridge
import torch
from interfaces_pkg.msg import Detection, DetectionArray, Mask, Point2D
from sensor_msgs.msg import Image
from ultralytics import YOLO

from d2_yolo_input_diagnostic import CAMERA, CROP_TOP, LUMINANCE_SCALE, ROOT
from replay_v410b2 import extract_pair, message_ids, read_message
from summarize_observe import latency

ALTERNATE_AGE_S = .20
PRIMARY_AGE_S = .35
PATH_GAP_S = .28
METHODS = ('normal', 'crop', 'dim')


def predict(model, method, image):
    shift = CROP_TOP if method=='crop' else 0
    view = (image[shift:,:] if shift else
            cv2.convertScaleAbs(image,alpha=LUMINANCE_SCALE) if method=='dim' else image)
    result, = model.predict(source=view,verbose=False,conf=.50,device='cpu')
    target = sorted((i for i,c in enumerate(result.boxes.cls.cpu().tolist()) if result.names[int(c)]=='lane2'),
                    key=lambda i:float(result.boxes.conf[i]), reverse=True)
    if not target or result.masks is None:
        return None
    index = target[0]
    points = [Point2D(x=float(x),y=float(y)+shift) for x,y in result.masks.xy[index]]
    detection = Detection(class_name='lane2',score=float(result.boxes.conf[index]),
                          mask=Mask(width=640,height=480,data=points))
    seed, centers = extract_pair(DetectionArray(detections=[detection]),'lane2',CvBridge())
    if seed and seed.valid_rows==3 and len(centers)==3 and max(abs(a-b) for a,b in zip(seed.centers,centers))<=35.:
        return centers
    return None


def work(model, method, image):
    centers = predict(model,method,image)
    return time.monotonic(),centers


def recorded(trial, reference):
    rows = [json.loads(line) for line in (reference/'paired_geometry.jsonl').read_text().splitlines()]
    stamps = {row['stamp_ns'] for row in rows}
    bag, = (trial/'input_bag').glob('*.db3')
    frames = []
    bridge = CvBridge()
    with sqlite3.connect(f'{bag.resolve().as_uri()}?mode=ro', uri=True) as db:
        ids = message_ids(db,CAMERA,stamps)
        for row in sorted(rows,key=lambda item:item['stamp_ns']):
            msg = read_message(db,ids,row['stamp_ns'],Image)
            if msg:
                frames.append((row,bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')))
    return frames


def replay(frames, models, pool):
    futures = {}
    start = time.monotonic()+.10
    records = []
    epoch_ns = frames[0][0]['stamp_ns']
    for sample,image in frames:
        arrival = start+(sample['stamp_ns']-epoch_ns)*1e-9
        time.sleep(max(0.,arrival-time.monotonic()))
        submitted = {}
        for method in METHODS:
            busy = futures.get(method)
            if busy is None or busy.done():
                futures[method] = pool.submit(work,models[method],method,image)
                submitted[method] = futures[method]
        records.append((sample,arrival,submitted))
    return records


def evaluate(records):
    rows = []
    for sample,arrival,submitted in records:
        evidence = {method:dict(age_s=completed-arrival,centers=centers)
                    for method,future in submitted.items() for completed,centers in (future.result(),)}
        primary = evidence.get('normal')
        selected = selected_age = None
        if primary and primary['centers'] is not None and primary['age_s']<=PRIMARY_AGE_S:
            selected, selected_age = 'normal', primary['age_s']
        elif primary and primary['age_s']<=ALTERNATE_AGE_S:
            alternates = [(max(primary['age_s'],event['age_s']),method)
                          for method,event in evidence.items() if method!='normal' and event['centers'] is not None]
            if alternates:
                age, method = min(alternates)
                if age<=ALTERNATE_AGE_S:
                    selected, selected_age = method, age
        rows.append(dict(stamp_ns=sample['stamp_ns'], capture_s=arrival,
                         original=sample['camera_geometry_classification'], received=evidence,
                         selected=selected, selected_age_s=selected_age))
    valid = [row['capture_s']+row['selected_age_s'] for row in rows if row['selected'] is not None]
    gaps = [b-a for a,b in zip(sorted(valid),sorted(valid)[1:])]
    method_latency={k:latency([row['received'][k]['age_s']*1000.
                               for row in rows if k in row['received']]) for k in METHODS}
    return rows,dict(frames=len(rows), alive=len(valid), expected_alt_age_s=ALTERNATE_AGE_S,
                     path_gap_s=PATH_GAP_S, maximum_observation_gap_s=max(gaps,default=None),
                     gaps_exceeding_path_lifetime=sum(gap>PATH_GAP_S for gap in gaps),
                     originally_absent=sum(row['original']=='target_absent' for row in rows),
                     alternate_observations=sum(row['selected'] in ('crop','dim') for row in rows),
                     method_latency_ms=method_latency, control_eligible=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    frames=recorded(args.trial,args.reference)
    args.output.mkdir(exist_ok=False,parents=True)
    models={method:YOLO(str(ROOT/'best.pt')) for method in METHODS}
    for method,model in models.items():
        predict(model,method,frames[0][1])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for method,model in models.items():
            pool.submit(predict,model,method,frames[0][1])
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows,summary=evaluate(replay(frames,models,pool))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (args.output/'frames.jsonl').open('x') as file:
        for row in rows:
            file.write(json.dumps(row)+'\n')
    print(json.dumps(summary),flush=True)

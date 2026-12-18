"""Audit the prior uncertain lane samples against independent native wheel links."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from audit_departure_bag import ROOT
from verify_departure_live_v411 import as_transform
from vehicle_geometry import inspect_vehicle


def audit(trial, evaluated):
    data = json.loads((ROOT/'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    shape = {key:np.asarray(b['world_xy_m'],np.float32) for key,b in data.items()}
    margin = max(b['uncertainty_m'] for b in data.values())
    geometry = inspect_vehicle(ROOT/'src/simulation_pkg/models/prius_hybrid/model.sdf')
    offsets = {i['link']:i['collision_pose'][:3] for i in geometry['collisions']
               if i['link'] in geometry['wheels'] and i['type']=='sphere'}
    result = json.loads((trial/'result.json').read_text())
    begin = result['fault_wall_s']
    end = begin+result['stop_time_s']+.5
    with evaluated.open() as stream:
        uncertain = {round(float(x['stamp_s']),6) for x in csv.DictReader(stream)
                     if x['selected_lane_reference']=='UNKNOWN' and begin<=float(x['received_s'])<=end}
    by_time = defaultdict(dict)
    with (trial/'native_poses.csv').open() as positions:
        for row in csv.reader(positions):
            if len(row)!=10:
                continue
            t=round(int(row[0])+int(row[1])/1e9,6)
            if t in uncertain:
                by_time[t][row[2]]=as_transform(row)
    bottleneck=Counter()
    metrics=[]
    for t, poses in sorted(by_time.items()):
        own = poses['ego_vehicle']
        for link,offset in offsets.items():
            x,y,_z,_w=own @ poses[f'ego_vehicle::{link}'] @ np.r_[offset,1.]
            distances = dict(outer=cv2.pointPolygonTest(shape['outer'],(x,y),True),
                             center=-cv2.pointPolygonTest(shape['center'],(x,y),True),
                             inner=-cv2.pointPolygonTest(shape['inner'],(x,y),True))
            key=min(('outer','center'),key=distances.get)
            if abs(distances[key])<=margin:
                bottleneck[(link,key)]+=1
                metrics.append(dict(stamp_s=t,wheel=link,boundary=key,
                                    signed_selected_lane_clearance_m=distances[key],
                                    signed_road_clearance_m=min(distances['outer'],distances['inner'])))
    return dict(uncertain_samples=len(uncertain),native_matches=len(by_time),
                original_margin_m=margin, classification='INCONCLUSIVE_SELECTED_LANE',
                limiting_wheels={f'{a}/{b}':n for (a,b),n in bottleneck.items()},
                selected_lane_range_m=[min(x['signed_selected_lane_clearance_m'] for x in metrics),
                                       max(x['signed_selected_lane_clearance_m'] for x in metrics)],
                minimum_road_clearance_m=min(x['signed_road_clearance_m'] for x in metrics),
                native_wheel_samples=metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('evaluation',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.trial,args.evaluation),indent=2))


if __name__=='__main__':
    main()

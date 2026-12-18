"""Evaluator-only projective lane reference from registered Gazebo map and pose."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from curve_search_v48 import VISIBLE
from core_v46 import H, H_INV, ROI_START, ROWS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'lane_monitor'))
from odometry import quaternion_matrix
from vehicle_geometry import parse_pose, pose_matrix

STATIC_MAE = 4.
STATIC_MAX = 8.


def camera_setup():
    car = ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf'
    model = ET.parse(car).getroot().find('model')
    link = model.find("link[@name='camera_frame']")
    sensor = link.find("sensor[@name='camera']")
    optical = pose_matrix(parse_pose(link.find('pose'))) @ pose_matrix(parse_pose(sensor.find('pose')))
    camera = sensor.find('camera')
    width, height = [int(camera.findtext(f'image/{p}')) for p in ('width','height')]
    f = width / (2 * math.tan(float(camera.findtext('horizontal_fov')) / 2))
    return optical, (f, (width + 1)/2, (height + 1)/2)


def fit_intersections(poly, camera, intrinsic, bev_row):
    f, cx, cy = intrinsic
    # Pull the evaluation row back to one line in world space by projecting
    # two rays through the road plane, then intersect the finite lane segments.
    row = np.array([[[-750., bev_row], [1400., bev_row]]], dtype=np.float32)
    sensor = cv2.perspectiveTransform(row, H_INV)[0]
    rays = np.column_stack((np.ones(2), (cx - sensor[:, 0]) / f, (cy - sensor[:, 1]) / f))
    emitted = rays @ camera[:3, :3].T
    ground = camera[:3, 3] + emitted * (-camera[2, 3] / emitted[:, 2])[:, None]
    tangent = ground[1, :2] - ground[0, :2]
    delta = poly - ground[0, :2]
    side = tangent[0] * delta[:, 1] - tangent[1] * delta[:, 0]
    roots = []
    for idx in np.flatnonzero((side < 0) != (np.roll(side, -1) < 0)):
        next_idx = (idx + 1) % len(poly)
        mix = side[idx] / (side[idx] - side[next_idx])
        point = poly[idx] + mix * (poly[next_idx] - poly[idx])
        local = (np.array([*point, 0., 1.]) @ np.linalg.inv(camera).T)[:3]
        if not .1 < local[0] < 25.:
            continue
        x_raw, y_raw = cx - f * local[1] / local[0], cy - f * local[2] / local[0]
        if not 0 <= y_raw < 480:
            continue
        xs = cv2.perspectiveTransform(np.array([[[x_raw, y_raw]]], np.float32), H)[0, 0]
        x = float(xs[0])
        px = int(round(x))
        visible = 0 <= px < 640 and bool(VISIBLE[bev_row, px]) and 0 <= x_raw < 640
        if abs(float(xs[1]) - bev_row) > 1.:
            continue
        roots.append(dict(x=x, sensor_visible=bool(visible), depth_m=float(local[0]), lateral_m=abs(float(local[1]))))
    return min(roots, key=lambda root: root['lateral_m'], default=None)


def world_camera(folder):
    groups = {}
    with (folder / 'native_poses.csv').open() as stream:
        for sec, ns, name, x, y, z, *q in csv.reader(stream):
            if name not in ('ego_vehicle', 'ego_vehicle::camera_frame'):
                continue
            t, _ = quaternion_matrix([float(value) for value in q])
            t[:3, 3] = list(map(float, (x,y,z)))
            groups.setdefault((sec, ns), {})[name] = t
    complete = [item for item in groups.values() if len(item) == 2]
    return complete[len(complete)//2]['ego_vehicle'] @ complete[len(complete)//2]['ego_vehicle::camera_frame']


def measure_static(snapshots, labels):
    _, intrinsic = camera_setup()
    data = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())
    lines = {side: np.asarray(data['boundaries'][name]['world_xy_m'])
             for side, name in (('left','center'), ('right','outer'))}
    results = []
    errors = []
    checked = set()
    for case, labels_by_side in labels.items():
        if not isinstance(labels_by_side, dict):
            continue
        camera = world_camera(snapshots / case)
        reference = {}
        for side, line in lines.items():
            reference[side] = []
            for row, label in zip(ROWS, labels_by_side[side]):
                estimate = fit_intersections(line, camera, intrinsic, row + ROI_START)
                if estimate is None:
                    reference[side].append(None)
                    continue
                reference[side].append(estimate)
                if label is not None and estimate['sensor_visible']:
                    errors.append(abs(estimate['x'] - label))
                    checked.add(case)
        results.append(dict(case=case, category=labels_by_side['category'], projection=reference))
    mae, worst = (float(np.mean(errors)), max(errors)) if errors else (None, None)
    classification = ('PASS' if len(errors) >= 8 and len(checked) >= 3
                      and mae <= STATIC_MAE and worst <= STATIC_MAX else 'INCONCLUSIVE')
    return dict(classification=classification, measured_visible_rows=len(errors),
                settings=dict(mae_threshold_px=STATIC_MAE, max_threshold_px=STATIC_MAX),
                checked_configurations=sorted(checked), mae_px=mae, max_px=worst, visible_errors_px=errors,
                references=results, eligible_dynamic_ground_truth=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', type=Path)
    parser.add_argument('labels', type=Path)
    args = parser.parse_args()
    print(json.dumps(measure_static(args.snapshots, json.loads(args.labels.read_text())), indent=2))


if __name__ == '__main__':
    main()

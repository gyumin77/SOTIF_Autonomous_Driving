"""Measure evaluator-only wheel clearances for completed physical D1 stops."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

from audit_departure_bag import ROOT
from vehicle_geometry import inspect_vehicle, world_geometry


def inspect_stop(path, geometry, contours):
    result = json.loads((path / 'result.json').read_text())
    if result['outcome'] != 'SAFE_STOP':
        return None
    fault = result['stop_trigger_wall_s']
    elapsed = result['stop']['stop_s']
    near = []
    with (path / 'trajectory.csv').open() as file:
        for row in csv.DictReader(file):
            wall = float(row['received_s'])
            if fault-.05 <= wall <= fault + elapsed + .50:
                wheels, _ = world_geometry(geometry, float(row['x_m']), float(row['y_m']),
                                           float(row['heading_rad']) + math.pi/2)
                position = {name: tuple(wheel['center']) for name, wheel in wheels.items()}
                outer = {n: cv2.pointPolygonTest(contours['outer'], point, True)
                         for n, point in position.items()}
                center = {n: -cv2.pointPolygonTest(contours['center'], point, True)
                          for n, point in position.items()}
                inner = {n: -cv2.pointPolygonTest(contours['inner'], point, True)
                         for n, point in position.items()}
                wheel = min(outer, key=outer.get)
                near.append(dict(wheel=wheel, outer_m=outer[wheel], sim_s=float(row['sim_s']),
                                 road_m=min(*outer.values(), *inner.values()),
                                 lane_m=min(*outer.values(), *center.values()),
                                 road=row['road'], lane=row['lane']))
    return dict(case_id=result['case_id'], input=str(path), evaluation_samples=len(near),
                min_signed_road_m=min(x['road_m'] for x in near),
                min_signed_lane_m=min(x['lane_m'] for x in near),
                measured_outer_range_m=[min(x['outer_m'] for x in near), max(x['outer_m'] for x in near)],
                limiting_outer_wheels=Counter(x['wheel'] for x in near),
                road_classifications=Counter(x['road'] for x in near),
                lane_classifications=Counter(x['lane'] for x in near), samples=near)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    boundaries = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    contours = {name: np.asarray(boundaries[name]['world_xy_m'], np.float32) for name in boundaries}
    geometry = inspect_vehicle(ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf')
    results = [report for path in args.evidence if (report := inspect_stop(path, geometry, contours))]
    args.output.write_text(json.dumps(dict(method='P3D + registered wheel geometry; evaluator only',
        margin_m=max(value['uncertainty_m'] for value in boundaries.values()), stops=results), indent=2)+'\n')


if __name__ == '__main__':
    main()

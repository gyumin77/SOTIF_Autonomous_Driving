"""Check saved map against independent painted landmarks in an overhead frame."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'lane_monitor'))
from vehicle_geometry import parse_pose, pose_matrix


def camera_from_world(world_path):
    ground = ET.parse(world_path).getroot()
    model = ground.find(".//model[@name='top_camera']")
    link = model.find('link')
    sensor = link.find('sensor')
    return pose_matrix(parse_pose(model.find('pose'))) @ pose_matrix(
        parse_pose(link.find('pose'))) @ pose_matrix(parse_pose(sensor.find('pose')))


def project(points, pose, k):
    points = np.column_stack((points, np.zeros(len(points)), np.ones(len(points))))
    local = (points @ np.linalg.inv(pose).T)[:, :3]
    return np.column_stack((k[2] - k[0] * local[:, 1] / local[:, 0],
                            k[5] - k[4] * local[:, 2] / local[:, 0]))


def crossings(poly, axis, fixed):
    ends = np.roll(poly, -1, axis=0)
    for a, b in zip(poly, ends):
        if (a[axis] <= fixed < b[axis]) or (b[axis] <= fixed < a[axis]):
            vector = a + (b - a) * ((fixed - a[axis]) / (b[axis] - a[axis]))
            yield vector[1-axis]


def score(folder, labels, output):
    map_path = ROOT / 'lane_monitor/data/lane_boundaries.json'
    boundaries = json.loads(map_path.read_text())['boundaries']
    camera = camera_from_world(ROOT / 'src/simulation_pkg/worlds/track.world')
    info = json.loads((folder / 'camera_info.json').read_text())
    map_points = {name: project(np.asarray(value['world_xy_m']), camera, info['k'])
                  for name, value in boundaries.items()}
    image = cv2.imread(str(folder / 'overhead.png'))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    measurements = []
    for sample in labels:
        boundary = sample['boundary']
        axis, fixed, lo, hi = (sample[key] for key in ('axis', 'fixed_px', 'min_px', 'max_px'))
        signal = (gray[lo:hi+1, fixed-1:fixed+2].mean(axis=1) if axis == 0
                  else gray[fixed-1:fixed+2, lo:hi+1].mean(axis=0))
        best = int(np.argmax(signal))
        if best == 0 or best == len(signal)-1 or signal[best] - np.median(signal) < 26:
            measurements.append(dict(**sample, classification='INCONCLUSIVE'))
            continue
        weights = np.maximum(signal[best-1:best+2] - np.median(signal), 0.)
        measured = float(lo + np.average(np.arange(best-1, best+2), weights=weights))
        mapped = [x for x in crossings(map_points[boundary], axis, fixed) if lo - 5 <= x <= hi + 5]
        error = min((abs(x - measured) for x in mapped), default=None)
        error_m = error * camera[2, 3] / info['k'][0] if error is not None else None
        measurements.append(dict(**sample, measured_px=measured, predicted_px=mapped,
                                 error_px=error, approximate_error_m=error_m,
                                 classification='PASS' if error_m is not None and error_m <= .25 else 'FAIL'))
        for mark, color in [(measured, (35, 205, 255)), *((x, (245, 140, 35)) for x in mapped)]:
            point = [fixed, int(round(mark))] if axis == 0 else [int(round(mark)), fixed]
            cv2.circle(image, tuple(point), 4, color, 1)
    cv2.imwrite(str(output / 'overhead_registration.png'), image)
    tested = [row for row in measurements if row['classification'] != 'INCONCLUSIVE']
    classification = ('PASS' if len(tested) >= 3 and all(x['classification'] == 'PASS' for x in tested)
                      else 'FAIL' if any(x['classification'] == 'FAIL' for x in tested) else 'INCONCLUSIVE')
    return dict(classification=classification, tested=len(tested), landmarks=measurements,
                approximate_m_per_px=float(camera[2, 3]/info['k'][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = score(args.capture, json.loads(args.labels.read_text()), args.output)
    (args.output / 'landmarks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

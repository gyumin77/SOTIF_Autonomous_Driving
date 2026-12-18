"""Recheck independently defined overhead landmarks during the dynamic fixture."""
import argparse
import csv
import json
from pathlib import Path

import cv2

from score_track_registration_v411 import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    camera_info = json.loads(args.calibration.read_text())
    marks = json.loads(args.labels.read_text())
    with (args.capture/'overhead_timestamps.csv').open() as stream:
        frames = list(csv.DictReader(stream))
    video = cv2.VideoCapture(str(args.capture/'overhead_trajectory.mp4'))
    reports = []
    for index in (len(frames)//5, len(frames)//2, 4*len(frames)//5):
        video.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok, image = video.read()
        if not ok:
            raise RuntimeError(f'Overhead frame {index} is missing')
        output = args.output/f'frame_{index:03d}'
        output.mkdir()
        cv2.imwrite(str(output/'overhead.png'), image)
        info = dict(camera_info,image_stamp_s=float(frames[index]['sim_s']))
        (output/'camera_info.json').write_text(json.dumps(info)+'\n')
        reports.append(dict(frame=index,sim_s=info['image_stamp_s'],**score(output,marks,output)))
    video.release()
    (args.output/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    print([(r['frame'],r['classification'],r['tested']) for r in reports])


if __name__ == '__main__':
    main()

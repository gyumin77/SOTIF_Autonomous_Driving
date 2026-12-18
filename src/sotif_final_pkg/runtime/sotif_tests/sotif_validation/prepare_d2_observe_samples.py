"""Select a fixed independent CASE_6003 holdout across blackout with no detector input."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lane_tracking_v43_blackout'))
from evaluate_projected_accuracy_v411 import ROOT, camera_setup, p3d_series, reference
from summarize_observe import jsonl, values


def prepare(trial, output):
    stack, = trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    boundary = {row['event']: row['time_monotonic'] for row in values(
        stack.read_text(errors='replace').splitlines(), 'V43_BLACKOUT_EVENT ')}
    frames = [row for row in jsonl(trial/'observer_frames.jsonl')
              if row['counters'].get('camera_frames')]
    bag, = (trial/'input_bag').glob('*.db3')
    camera, intrinsic = camera_setup()
    model = json.loads((ROOT/'lane_monitor/data/vehicle_geometry.json').read_text())
    bounds = json.loads((ROOT/'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    contours = {side: np.asarray(bounds[name]['world_xy_m']) for side,name in (('left','center'),('right','outer'))}
    poses, pose_stamps = p3d_series(bag,model)
    offsets = np.linspace(-.5,boundary['END']-boundary['START'],23)
    selection = {min(frames, key=lambda row: abs(row['monotonic_ns']*1e-9-boundary['START']-offset))['stamp_ns']
                 for offset in offsets}
    output.mkdir(parents=True, exist_ok=False)
    with (output/'paired_geometry.jsonl').open('x') as stream:
        for stamp in sorted(selection):
            projected = reference(stamp,poses,pose_stamps,camera,intrinsic,contours)
            visible = {}
            if projected:
                for i,(left,right) in enumerate(zip(projected['left'],projected['right'])):
                    if left and right and left['sensor_visible'] and right['sensor_visible']:
                        visible[i] = (left['x']+right['x'])/2
            item = dict(stamp_ns=stamp,frame_paired=True,camera_geometry_classification='fixed_holdout',
                        projected=projected,reference_visible_centers=visible)
            stream.write(json.dumps(item)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.trial,args.output)

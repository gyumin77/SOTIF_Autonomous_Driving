#!/usr/bin/env python3
"""Offline startup checks, makes no ROS connections or Gazebo changes."""
from pathlib import Path
import json
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
required = [
    HERE/'filter_camera.py', HERE/'run_three_laps.py', HERE/'stack_original.launch.py',
    HERE/'tracking_core.py', HERE/'effects.py', HERE/'effects_fast_v3.py',
    HERE/'cases_570.csv', HERE/'profile_final.json',
    ROOT/'src/camera_perception_pkg/camera_perception_pkg/yolov8_node.py',
    ROOT/'sotif_tests/driving_experiments/reference_trajectory_candidate.json',
    ROOT/'sotif_tests/driving_experiments/lane_gt.py',
    ROOT/'sotif_tests/driving_experiments/host_geometry.py',
    ROOT/'sotif_tests/driving_experiments/auto_3lap_core.py',
    ROOT/'lane_monitor/data/lane_boundaries.json',
    ROOT/'src/simulation_pkg/models/prius_hybrid/model.sdf',
    ROOT/'best.pt',
]
missing=[str(p) for p in required if not p.is_file()]
for p in HERE.glob('*.py'):
    compile(p.read_bytes(), str(p), 'exec')
if missing:
    print(json.dumps({'status':'MISSING_FILES','missing':missing}, ensure_ascii=False,indent=2))
    sys.exit(1)
plan=subprocess.run([sys.executable,str(HERE/'run_three_laps.py'), 'plan',
                     '--case-id','CASE_0799'],capture_output=True,text=True)
if plan.returncode != 0:
    sys.stderr.write(plan.stderr)
    sys.exit(plan.returncode)
print(json.dumps({'status':'PASS_STATIC','checked_files':len(required),
                  'plan':json.loads(plan.stdout),'live_gazebo_tested':False},
                 ensure_ascii=False,indent=2))

#!/usr/bin/env bash
set -e
cd "$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=96 ROS_LOCALHOST_ONLY=0 GAZEBO_MASTER_URI=http://127.0.0.1:11396
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec /usr/bin/python3 -u sotif_tests/camera_filter_r7_570/run_r7_2laps_3tries.py "$@"

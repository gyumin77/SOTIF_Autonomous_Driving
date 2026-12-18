#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
exec /usr/bin/python3 "$(dirname "$(readlink -f "$0")")/lane_monitor_node.py" "$@"

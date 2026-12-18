#!/usr/bin/env python3
"""Adaptive Gamma + CLAHE + copied camera-only LK/RANSAC lane tracking V3."""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parent.parent
TRACK=HERE/'tracking_v3'

def generate_launch_description():
    enhanced='/sotif/adaptive_gamma/enhanced_image_raw'
    return LaunchDescription([
      DeclareLaunchArgument('camera_topic',default_value='/sotif/camera/image_raw'),
      DeclareLaunchArgument('yolo_model',default_value=str(WORKSPACE/'best.pt')),
      ExecuteProcess(cmd=[sys.executable,'-u',str(HERE/'camera_adaptive_node.py'),
        '--input',LaunchConfiguration('camera_topic'),'--output',enhanced],output='screen'),
      Node(package='camera_perception_pkg',executable='yolov8_node',output='screen',
        parameters=[{'model':LaunchConfiguration('yolo_model')}],
        remappings=[('camera/image_raw',enhanced)]),
      Node(package='camera_perception_pkg',executable='lane_info_extractor_node',output='screen'),
      ExecuteProcess(cmd=[sys.executable,'-u',str(TRACK/'lane_tracking_bridge.py'),
        '--camera',enhanced],output='screen'),
      Node(package='decision_making_pkg',executable='path_planner_node',output='screen',
        parameters=[{'sub_lane_topic':'/sotif/lane_tracking_v3/filtered_lane_info'}]),
      Node(package='decision_making_pkg',executable='motion_planner_node',output='screen',
        parameters=[{'pub_topic':'/sotif/lane_tracking_v3/raw_motion_command'}]),
      ExecuteProcess(cmd=[sys.executable,'-u',str(TRACK/'watchdog_sender.py')],output='screen'),
    ])

#!/usr/bin/env python3
"""Adaptive Gamma + CLAHE ONLY (no prediction/tracking)."""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parent.parent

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
      Node(package='decision_making_pkg',executable='path_planner_node',output='screen'),
      Node(package='decision_making_pkg',executable='motion_planner_node',output='screen'),
      Node(package='simulation_pkg',executable='sim_simulation_sender_node',output='screen'),
    ])

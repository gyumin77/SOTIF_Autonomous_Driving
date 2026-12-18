#!/usr/bin/env python3
"""Controlled V4.7 observer input blackout. Original C baseline CONTROLS vehicle.

Only the observer's copies of YOLO detections and LaneInfo are gated. This is
NOT a test of vehicle behavior under YOLO failure; it tests observer reacquisition.
"""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
HERE = Path(__file__).resolve().parent
WS=HERE.parent.parent
ADAPT=WS/'sotif_tests/adaptive_gamma_v3'


def generate_launch_description():
    enhanced='/sotif/adaptive_gamma/enhanced_image_raw'
    return LaunchDescription([
       DeclareLaunchArgument('camera_topic',default_value='/sotif/camera/image_raw'),
       DeclareLaunchArgument('yolo_model',default_value=str(WS/'best.pt')),
       DeclareLaunchArgument('blackout_s',default_value='4.0'),
       DeclareLaunchArgument('trigger_after_normal',default_value='25'),
       ExecuteProcess(cmd=[sys.executable,'-u',str(ADAPT/'camera_adaptive_node.py'),
         '--input',LaunchConfiguration('camera_topic'),'--output',enhanced],output='screen'),
       Node(package='camera_perception_pkg',executable='yolov8_node',output='screen',
         parameters=[{'model':LaunchConfiguration('yolo_model')}],remappings=[('camera/image_raw',enhanced)]),
       Node(package='camera_perception_pkg',executable='lane_info_extractor_node',output='screen'),
       Node(package='decision_making_pkg',executable='path_planner_node',output='screen'),
       Node(package='decision_making_pkg',executable='motion_planner_node',output='screen'),
       Node(package='simulation_pkg',executable='sim_simulation_sender_node',output='screen'),
       ExecuteProcess(cmd=[sys.executable, '-u', str(HERE / 'instrument_v46.py'),
         '--mode', 'observe', '--camera', enhanced, '--blackout-s',
         LaunchConfiguration('blackout_s'), '--trigger-after-normal',
         LaunchConfiguration('trigger_after_normal')], output='screen'),
    ])

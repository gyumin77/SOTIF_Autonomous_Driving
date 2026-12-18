#!/usr/bin/env python3
"""Original autonomous driving stack; ONLY substitute the camera input topic.

Do not launch driving_sim.launch.py here: it kills existing Gazebo processes.
No V6.x YOLO worker, guard, hold-age gate, speculative controller or clock changes.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    camera = LaunchConfiguration('camera_topic')
    model = LaunchConfiguration('yolo_model')
    return LaunchDescription([
        DeclareLaunchArgument('camera_topic', default_value='/sotif/camera/image_raw'),
        DeclareLaunchArgument('yolo_model', default_value='/home/user/AI_driving/best.pt'),
        Node(package='camera_perception_pkg', executable='yolov8_node', output='screen',
             parameters=[{'model': model}],
             remappings=[('camera/image_raw', camera)]),
        Node(package='camera_perception_pkg', executable='lane_info_extractor_node', output='screen'),
        Node(package='decision_making_pkg', executable='path_planner_node', output='screen'),
        Node(package='decision_making_pkg', executable='motion_planner_node', output='screen'),
        Node(package='simulation_pkg', executable='sim_simulation_sender_node', output='screen'),
    ])

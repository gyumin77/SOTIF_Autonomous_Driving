"""Low-speed Gazebo-only ASSIST launch. The external model hosts the actuator guard."""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAM = '/sotif/adaptive_gamma/enhanced_image_raw'


def generate_launch_description():
    return LaunchDescription([
        ExecuteProcess(cmd=[sys.executable, '-B', str(ROOT / 'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py'),
                            '--input', '/camera/image_raw', '--output', CAM], output='screen'),
        Node(package='camera_perception_pkg', executable='yolov8_node',
             parameters=[{'model': str(ROOT/'best.pt'), 'device': 'cpu'}],
             remappings=[('camera/image_raw', CAM)], output='screen'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(HERE/'conservative_assist_v2.py')], output='screen'),
    ])

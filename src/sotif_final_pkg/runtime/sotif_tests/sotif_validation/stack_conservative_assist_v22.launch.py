"""Receipt-enabled original YOLO with D1 V2.2 steering headroom supervision."""
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMERA = '/sotif/adaptive_gamma/enhanced_image_raw'


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_input', default_value='/camera/image_raw'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(ROOT / 'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py'),
                            '--input', LaunchConfiguration('camera_input'), '--output', CAMERA], output='screen'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(HERE / 'yolo_receipt_v21.py'), '--ros-args',
                            '-p', f'model:={ROOT / "best.pt"}', '-p', 'device:=cpu',
                            '-r', f'camera/image_raw:={CAMERA}'], output='screen'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(HERE / 'conservative_assist_v22.py')], output='screen'),
    ])

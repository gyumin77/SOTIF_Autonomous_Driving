"""Receipt-enabled original YOLO with D2 R2 fixed Gamma with nominal spline planning."""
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
        ExecuteProcess(cmd=[sys.executable, '-B', str(ROOT / 'sotif_tests/gamma_only_ablation/camera_recovery_node.py'),
                            '--input', LaunchConfiguration('camera_input'), '--output', CAMERA], output='screen'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(HERE / 'yolo_receipt_v21.py'), '--ros-args',
                            '-p', f'model:={ROOT / "best.pt"}', '-p', 'device:=cpu',
                            '-r', f'camera/image_raw:={CAMERA}'], output='screen'),
        ExecuteProcess(cmd=[sys.executable, '-B', str(HERE / 'conservative_d2_r1.py')], output='screen'),
    ])

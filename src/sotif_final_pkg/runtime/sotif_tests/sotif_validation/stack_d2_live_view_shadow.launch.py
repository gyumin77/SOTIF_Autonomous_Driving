"""R1 keeps nominal authority while a separate process diagnoses alternate views."""
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = Path(__file__).resolve().parent


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_input',default_value='/camera/image_raw'),
        DeclareLaunchArgument('shadow_output'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(HERE/'stack_d2_nominal_r1.launch.py')),
                                 launch_arguments={'camera_input':LaunchConfiguration('camera_input')}.items()),
        ExecuteProcess(cmd=[sys.executable,'-B',str(HERE/'d2_live_view_shadow.py'),
                            LaunchConfiguration('shadow_output')],output='screen'),
    ])

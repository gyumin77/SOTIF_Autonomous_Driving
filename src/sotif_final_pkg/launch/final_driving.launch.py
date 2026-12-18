"""Start the preserved Gazebo-only R7 supervisor and its ROS2 nodes."""
import os
from datetime import datetime
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

def start(context):
    get = lambda n: LaunchConfiguration(n).perform(context)
    runtime = Path(get_package_share_directory('sotif_final_pkg')) / 'runtime'
    stack = runtime/'sotif_tests/camera_filter_r7_570/r7_batch_stack.py'
    case = get('case_id')
    target = get('output_dir')
    out = Path(target).expanduser().resolve() if target else Path.home()/'sotif_final_runs'/(case+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    # SOTIF packaging fix: isolated Gazebo and existing CUDA environment
    env = {
        'ROS_DOMAIN_ID': '96',
        'ROS_LOCALHOST_ONLY': '0',
        'GAZEBO_MASTER_URI': 'http://127.0.0.1:11396',
    }
    if not get('yolo_python') and not os.environ.get('R7_YOLO_PYTHON'):
        for candidate in (
            Path.home() / 'AI_driving_final/.venv-gpu/bin/python',
            Path.home() / 'AI_driving/.venv-gpu/bin/python',
        ):
            if candidate.is_file():
                env['R7_YOLO_PYTHON'] = str(candidate)
                break
    if get('yolo_python'):
        env['R7_YOLO_PYTHON'] = str(Path(get('yolo_python')).expanduser().absolute())
    cmd = ['/usr/bin/python3','-B','-u',str(stack),'--case-id',case,
           '--model',str(runtime/'best.pt'),'--device',get('device'),
           '--threshold',get('threshold'),'--output-dir',str(out)]
    if get('r7_control').lower() == 'true':
        cmd.append('--r7-control')
    elif get('r7_control').lower() != 'false':
        raise RuntimeError('r7_control must be true or false')
    return [ExecuteProcess(cmd=cmd, cwd=str(runtime), additional_env=env,
                           output='screen', sigterm_timeout='45', sigkill_timeout='10')]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('case_id',default_value='RAW'),
        DeclareLaunchArgument('device',default_value='cuda:0'),
        DeclareLaunchArgument('threshold',default_value='0.5'),
        DeclareLaunchArgument('r7_control',default_value='true'),
        DeclareLaunchArgument('yolo_python',default_value=''),
        DeclareLaunchArgument('output_dir',default_value=''),
        OpaqueFunction(function=start),
    ])

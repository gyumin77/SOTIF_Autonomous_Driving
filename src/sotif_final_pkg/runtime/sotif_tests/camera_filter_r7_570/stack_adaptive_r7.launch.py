"""Attach adaptive preprocessing + original-math R7 controller to existing filter."""
import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def stack(context):
    out = os.environ.get('R7_BATCH_STACK_OUTPUT')
    if not out:
        raise RuntimeError('Use run_r7_570.py to allocate isolated logs')
    case = os.environ['R7_BATCH_CASE']
    camera = LaunchConfiguration('camera_input').perform(context)
    if camera != '/sotif/camera/image_raw':
        raise RuntimeError('Expected existing case-filter output, got '+camera)
    model = LaunchConfiguration('model').perform(context)
    cmd = ['/usr/bin/python3','-B','-u',str(HERE/'r7_batch_stack.py'),
           '--external-filter','--camera-input',camera,'--case-id',case,
           '--output-dir',out,'--model',model,'--device',os.environ.get('R7_BATCH_DEVICE','auto')]
    if os.environ.get('R7_BATCH_CONTROL') == '1':
        cmd += ['--r7-control']
    proc = ExecuteProcess(cmd=cmd,output='screen',sigterm_timeout='45',sigkill_timeout='10')
    return [RegisterEventHandler(OnProcessExit(target_action=proc,on_exit=[EmitEvent(event=Shutdown(reason='R7 stack exited'))])),proc]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_input',default_value='/sotif/camera/image_raw'),
        DeclareLaunchArgument('model',default_value=str(ROOT/'best.pt')),
        OpaqueFunction(function=stack),
    ])

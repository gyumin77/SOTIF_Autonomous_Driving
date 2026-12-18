"""Repeat the R1 nominal trial with exact-stamp camera and odometry evidence."""
import argparse
import shutil
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import d1_environment as env
from run_d2_nominal_r1 import LOCK

TOPICS = ('/sotif/adaptive_gamma/enhanced_image_raw', '/detections', '/odom', '/clock')


def capture(output, plugin, case, limit):
    output.mkdir(parents=True, exist_ok=False)
    model = output/'prius_d2_r1.sdf'
    shutil.copy2(plugin, model)
    runtime = recorder = shadow = gui = None
    try:
        runtime, child_env = env.start(output, model)

        gui_env = child_env.copy()

        # Remove OpenCV-specific Qt environment.
        for key in (
            'QT_PLUGIN_PATH',
            'QT_QPA_PLATFORM_PLUGIN_PATH',
            'QT_QPA_FONTDIR',
            'QT_QPA_PLATFORM'
        ):
            gui_env.pop(key, None)

        # Use system Qt5 instead of OpenCV Qt.
        plugins = sorted(
            Path('/usr/lib').glob(
                '*/qt5/plugins/platforms/libqxcb.so'
            )
        )

        if not plugins:
            raise RuntimeError('System Qt xcb plugin not found')

        gui_env['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(
            plugins[0].parent
        )

        gui_env['QT_PLUGIN_PATH'] = str(
            plugins[0].parent.parent
        )

        gui_env['QT_QPA_PLATFORM'] = 'xcb'

        # Restore Gazebo resource and shader paths.
        resources = [
            str(p) for p in (
                Path('/usr/share/gazebo-11'),
                Path('/usr/share/gazebo'),
                env.ROOT/'src/simulation_pkg'
            ) if p.is_dir()
        ]

        gui_env['GAZEBO_RESOURCE_PATH'] = ':'.join(
            resources + [
                gui_env.get('GAZEBO_RESOURCE_PATH','')
            ]
        )

        gui_env['GAZEBO_MODEL_PATH'] = ':'.join([
            str(env.ROOT/'src/simulation_pkg/models'),
            gui_env.get('GAZEBO_MODEL_PATH','')
        ])

        print(
            'GUI Qt:',
            gui_env['QT_QPA_PLATFORM_PLUGIN_PATH'],
            flush=True
        )

        print(
            'GUI resources:',
            gui_env['GAZEBO_RESOURCE_PATH'],
            flush=True
        )


        with (output/'gazebo_gui.log').open('x') as out:
            gui = subprocess.Popen(
                ['gzclient', '--verbose'],
                env=gui_env,
                cwd=env.ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True
            )


        ros_bag = ['ros2', 'bag', 'record', '-o', str(output/'input_bag'), *TOPICS]
        env.persist(output/'rosbag_command.json', ros_bag)
        with (output/'rosbag.log').open('x') as out:
            recorder = subprocess.Popen(ros_bag, env=child_env, cwd=env.ROOT, stdout=out,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+8.
        while not (output/'input_bag').exists() and recorder.poll() is None and time.monotonic()<deadline:
            time.sleep(.05)
        if not (output/'input_bag').exists() or recorder.poll() is not None:
            raise RuntimeError('Rosbag recorder failed to initialize')
        shadow_command = [
            sys.executable,
            '-B',
            '-u',
            str(env.HERE/'d2_r7/r7_shadow.py'),
            '--log',
            str(output/'r7_shadow.jsonl')
        ]

        env.persist(
            output/'shadow_command.json',
            shadow_command
        )

        with (output/'shadow_process.log').open('x') as out:

            shadow = subprocess.Popen(
                shadow_command,
                env=child_env,
                cwd=env.ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True
            )

        deadline = time.monotonic()+15.

        while (
            not (output/'r7_shadow.jsonl').exists()
            and shadow.poll() is None
            and time.monotonic()<deadline
        ):
            time.sleep(.1)

        if (
            shadow.poll() is not None
            or not (output/'r7_shadow.jsonl').exists()
        ):
            raise RuntimeError(
                'R7 shadow initialization failed'
            )

        command = [sys.executable, '-B', '-u', str(env.HERE/'run_d2_nominal_r1.py'), str(output),
                   '--inner', '--case', case, '--limit', str(limit)]
        env.persist(output/'inner_command.json', command)
        with (output/'trial.log').open('x') as out:
            subprocess.run(command, env=child_env, cwd=env.ROOT, stdout=out, stderr=subprocess.STDOUT,
                           check=True, timeout=limit+90.)
    finally:
        env.stop(shadow)
        env.stop(recorder)
        env.stop(gui)
        env.stop(runtime)
        env.clean_owned(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--case', default='CASE_1996')
    parser.add_argument('--limit', type=float, default=110.)
    args = parser.parse_args()
    with LOCK.open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture(args.output.resolve(), args.model.resolve(strict=True), args.case, args.limit)

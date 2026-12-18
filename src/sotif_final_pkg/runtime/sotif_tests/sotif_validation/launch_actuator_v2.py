"""Start and own a separate Gazebo/DDS instance for the versioned actuator tests."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from run_actuator_v2 import ROOT, FAULTS

SERVER_PORT = 11399
PLUGINS = ('libgazebo_ros_init.so', 'libgazebo_ros_factory.so')


def generate_sdf(target, plugin):
    source = ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf'
    parsed = ET.parse(source)
    model = parsed.find('model')
    drive = model.find("plugin[@filename='libgazebo_ros_ackermann_drive.so']")
    ros = drive.find('ros')
    if ros is None:
        ros = ET.SubElement(drive, 'ros')
    ET.SubElement(ros, 'remapping').text = 'cmd_vel:=/sotif/assist_v2/actuator_internal'
    ET.SubElement(model, 'plugin', name='sotif_actuator_guard_v2', filename=str(plugin.resolve()))
    parsed.write(target, encoding='unicode')


def stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=8.)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=6.)


def start(out, model):
    env = dict(os.environ, ROS_DOMAIN_ID='99', ROS_LOCALHOST_ONLY='0',
               GAZEBO_MASTER_URI=f'http://127.0.0.1:{SERVER_PORT}', ROS_LOG_DIR=str(out/'ros'),
               GAZEBO_MODEL_PATH=str(ROOT/'src/simulation_pkg/models') + ':' +
               os.environ.get('GAZEBO_MODEL_PATH', ''))
    with socket.socket() as check:
        check.settimeout(.2)
        if check.connect_ex(('127.0.0.1', SERVER_PORT)) == 0:
            raise RuntimeError('Dedicated experimental master 11399 already in use')
    world = ROOT / 'src/simulation_pkg/worlds/track.world'
    cmd = ['gzserver', '--pause', str(world)]
    for plugin in PLUGINS:
        cmd += ['-s', plugin]
    with (out / 'gazebo.log').open('x') as log:
        server = subprocess.Popen(cmd, env=env, cwd=ROOT, start_new_session=True,
                                  stdout=log, stderr=subprocess.STDOUT)
    spawn = ['ros2', 'run', 'gazebo_ros', 'spawn_entity.py', '-file', str(model),
             '-entity', 'ego_vehicle', '-x', '-2.535', '-y', '-22.704',
             '-z', '.015', '-Y', '1.56369', '-timeout', '20']
    (out/'launch_commands.json').write_text(json.dumps([cmd, spawn], indent=2)+'\n')
    try:
        with (out / 'spawn.log').open('x') as log:
            subprocess.run(spawn, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=30.)
        return server, env
    except BaseException:
        stop(server)
        raise


def case(output, model, speed, fault, native):
    output.mkdir()
    server = None
    try:
        server, env = start(output, model)
        args = [sys.executable, '-B', '-u', str(Path(__file__).with_name('run_actuator_v2.py')),
                'guarded', str(output/'evidence'), '--speed', str(speed), '--fault', fault]
        if native:
            args += ['--native', str(native)]
        with (output/'test.log').open('x') as log:
            subprocess.run(args, cwd=ROOT, env=env, check=True, timeout=40.,
                           stdout=log, stderr=subprocess.STDOUT)
        result = json.loads((output/'evidence/result.json').read_text())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result = dict(classification='INVALID_SETUP', reason=str(exc), fault=fault, speed_request_mps=speed)
    finally:
        stop(server)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plugin', type=Path, required=True)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--speeds', type=float, choices=(.4,.8), nargs='+', default=(.4,.8))
    parser.add_argument('--faults', choices=FAULTS, nargs='+', default=FAULTS)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = out/'prius_guarded_v2.sdf'
    generate_sdf(model, args.plugin)
    cases = [(speed, fault) for speed in args.speeds for fault in args.faults]
    with (out/'trials.jsonl').open('x', buffering=1) as log:
        for index, (speed, fault) in enumerate(cases, 1):
            result = case(out/f'{index:02d}_{speed}_{fault}', model, speed, fault, args.native)
            log.write(json.dumps(result)+'\n')
            print(json.dumps(result), flush=True)
            time.sleep(.3)


if __name__ == '__main__':
    main()

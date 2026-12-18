"""Fixed-count CASE_6003 OBSERVE trials on the dedicated domain-96 Gazebo world."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = HERE.parent / 'lane_tracking_v43_blackout'
RUNNER = HERE.parent / 'camera_filter_570/run_two_laps_stuck_v3.py'
TOPICS = [
    '/camera/image_raw', '/sotif/camera/image_raw',
    '/sotif/adaptive_gamma/enhanced_image_raw', '/clock', '/odom', '/cmd_vel',
    '/detections', '/yolov8_lane_info', '/target_lane', '/sotif/lane_v43/status',
    '/sotif/v43_blackout/detections', '/sotif/v43_blackout/lane_info',
]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)


def trial(output, version, blackout_s):
    output.mkdir()
    env = dict(os.environ, SOTIF_TRIAL_DIR=str(output), SOTIF_OBSERVER_VERSION=version,
               PYTHONDONTWRITEBYTECODE='1',
               ROS_LOG_DIR=str(output / 'ros'), YOLO_CONFIG_DIR=str(output / 'yolo_config'),
               MPLCONFIGDIR=str(output / 'matplotlib'), OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    baseline_profile = LEGACY / 'profiles/adaptive_gamma_lane_v46_visual_observe.json'
    profile = json.loads(baseline_profile.read_text())
    source = Path(profile['stack_launch_file'])
    if version != 'v410b':
        raise ValueError('V4.10-B only')
    if version == 'v46':
        # Retain the exact launch actions and redirect the observer's evidence.
        launch = source.read_text().replace(
            'HERE=Path(__file__).resolve().parent', f'HERE=Path({str(LEGACY)!r})')
        launch = launch.replace("str(HERE/'lane_tracker_v46_visual.py')",
                                repr(str(HERE / 'instrument_v46.py')))
    else:
        source = HERE / 'stack_v47_observe.launch.py'
        launch = source.read_text().replace('HERE = Path(__file__).resolve().parent',
                                            f'HERE = Path({str(HERE)!r})')
    old = "str(HERE / 'instrument_v46.py')"
    if old not in launch:
        raise RuntimeError('Unexpected observer launch structure')
    launch = launch.replace(old, "str(HERE / 'instrument_v410b.py')")
    launch = launch.replace("default_value='4.0'", f"default_value='{blackout_s}'")
    profile_path = output / 'profile.json'
    launch_path = output / source.name
    launch_path.write_text(launch)
    profile['stack_launch_file'] = str(launch_path)
    profile_path.write_text(json.dumps(profile, indent=2) + '\n')
    bag_command = ['ros2', 'bag', 'record', '-p', '50', '--max-cache-size', '268435456',
                   '-o', str(output / 'input_bag'), *TOPICS]
    command = [sys.executable, '-u', str(RUNNER), 'run', '--case-id', 'CASE_6003',
               '--profile', str(profile_path), '--confirm-world-reset', '--force-sidecar-baseline',
               '--case-wall-timeout', '300', '--motion-wait', '50', '--stuck-timeout', '20',
               '--output', str(output)]
    code = [source, RUNNER, *(HERE / name for name in (
        'run_observe.py', 'instrument_v46.py', 'lane_tracker_v47.py', 'input_integrity.py',
        'observe_gate.py', 'curve_search_v48.py', 'shared_curve_v49.py', 'refined_search_v49.py',
        'run_observe_v410b.py', 'instrument_v410b.py', 'partial_policy_v410.py', 'right_probe_v410.py'))]
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in code}
    (output / 'commands.json').write_text(json.dumps({'runner': command, 'bag': bag_command,
        'source_sha256': hashes, 'observer_version': version,
        'environment': {key: env[key] for key in ('ROS_DOMAIN_ID', 'GAZEBO_MASTER_URI',
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}, indent=2) + '\n')
    with (output / 'recorder.log').open('x') as bag_log, (output / 'runner.log').open('x') as run_log:
        bag = subprocess.Popen(bag_command, stdout=bag_log, stderr=subprocess.STDOUT,
                               cwd=ROOT, env=env, start_new_session=True)
        runner = None
        try:
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                output_text = (output / 'recorder.log').read_text()
                if 'Subscribed to topic' in output_text:
                    break
                if bag.poll() is not None:
                    raise RuntimeError('recorder exited before subscribing')
                time.sleep(0.1)
            else:
                raise RuntimeError('recorder subscription startup timeout')
            runner = subprocess.Popen(command, stdout=run_log, stderr=subprocess.STDOUT,
                                      cwd=ROOT, env=env, start_new_session=True)
            exit_code = runner.wait(timeout=340)
            results = list(output.glob('two_lap_*/CASE_6003/case_result.json'))
            case = json.loads(results[0].read_text()) if len(results) == 1 else {}
            return {'exit_code': exit_code, 'outcome': case.get('outcome', 'NO_RESULT'),
                    'reason': case.get('reason')}
        finally:
            if runner is not None:
                stop(runner)
            stop(bag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('v410b',), default='v410b')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--blackout-s', type=float, default=4.0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1 or not 1 <= args.blackout_s <= 12:
        parser.error('invalid trial count or blackout duration')
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '96', 'http://127.0.0.1:11396'):
        parser.error('expected the dedicated domain 96 and Gazebo master 11396')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'trials.jsonl').open('x', buffering=1) as journal:
        for number in range(1, args.trials + 1):
            print(f'{args.version} trial {number}/{args.trials}', flush=True)
            result = {'trial': number, 'version': args.version,
                      'started_utc': datetime.now(timezone.utc).isoformat(),
                      'blackout_s': args.blackout_s}
            try:
                result.update(trial(output / f'trial_{number:02d}', args.version, args.blackout_s))
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                result['infrastructure_error'] = str(exc)
            finally:
                journal.write(json.dumps(result) + '\n')
            print(result, flush=True)


if __name__ == '__main__':
    main()

"""Bounded terminal-publisher fault tests for the original and guarded Gazebo actuators."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from gazebo_msgs.srv import GetModelList
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from run_safety_v1 import Bench, Empty, ROOT, save_json, write_csv

INPUT = '/sotif/assist_v2/leased_command'
INTERNAL = '/sotif/assist_v2/actuator_internal'
STATUS = '/sotif/assist_v2/actuator_status'
LOCK = ROOT / 'validation_results/sotif_assist_v2_20261207/world.lock'
FAULTS = ('kill', 'exit', 'silence', 'stale', 'duplicate')
ACTUATOR = 'simulation_pruis_hybrid_drive'
TIMEOUT = 12.


def producer(args):
    rclpy.init()
    node = Node('sotif_v2_test_publisher')
    guarded = args.topic == INPUT
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT) if guarded else 1
    publisher = node.create_publisher(TwistStamped if guarded else Twist, args.topic, qos)
    first = None
    try:
        while rclpy.ok():
            if not args.arm_file.is_file() or not publisher.get_subscription_count():
                time.sleep(.015)
                continue
            options = json.loads(args.arm_file.read_text())
            now = time.monotonic_ns()
            if first is None:
                first = now
            if args.exit_file and args.exit_file.exists():
                os._exit(23)
            if not args.silent_file or not args.silent_file.exists():
                if guarded:
                    msg = TwistStamped()
                    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(
                        first if args.stale_file and args.stale_file.exists() else now, 10**9)
                    msg.header.frame_id = options['token']
                    msg.twist.linear.x = args.speed
                    msg.twist.angular.z = args.steer
                else:
                    msg = Twist()
                    msg.linear.x = args.speed
                    msg.angular.z = args.steer
                publisher.publish(msg)
            time.sleep(.025)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


class Measurements(Bench):
    def __init__(self):
        super().__init__()
        self.status = []
        self.create_subscription(String, STATUS, self.receive_status, 10)
        self.fault_pose_samples = []

    def receive_status(self, msg):
        row = json.loads(msg.data)
        row['received_s'] = time.monotonic()
        self.status.append(row)

    def wait_until(self, test, msg, timeout=TIMEOUT):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if test():
                return
            self.spin_for(.045)
        raise RuntimeError(msg)


def begin_child(output, label, topic, speed, steer=0.):
    arm = output / f'{label}_arm.json'
    flags = {name: output / f'{label}_{name}.flag' for name in ('exit', 'silent', 'stale')}
    args = [sys.executable, '-B', str(Path(__file__).resolve()), 'producer',
            '--topic', topic, '--speed', str(speed), '--steer', str(steer), '--arm-file', str(arm)]
    args += [part for name, path in flags.items() for part in (f'--{name}-file', str(path))]
    save_json(output / f'{label}_command.json', args)
    with (output / f'{label}.log').open('x') as log:
        child = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return child, arm, flags


def terminate(child):
    if child is None:
        return
    if child.poll() is None:
        try:
            child.terminate()
            child.wait(timeout=4.)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=4.)


def assess(rows, event, request, status, guarded, restart_time=None):
    before = [p for p in rows if event - .30 <= p['received_s'] <= event]
    after = [p for p in rows if p['received_s'] > event]
    if len(before) < 3 or len(after) < 20:
        return dict(classification='INVALID_SETUP', reason='missing pose samples')
    initial = sum(p['p3d_speed_mps'] for p in before) / len(before)
    gap = max(b['sim_s'] - a['sim_s'] for a, b in zip([before[-1], *after], after))
    if not .65 * request <= initial <= 1.20 * request or gap > .20:
        return dict(classification='INVALID_SETUP', reason='initial speed or pose continuity gate',
                    initial_velocity_mps=initial, max_pose_gap_s=gap)
    stop = None
    start_rest = None
    travel = 0.
    origin = before[-1]
    heading = origin['heading_rad']
    lateral = 0.
    for a, b in zip([origin, *after], after):
        travel += math.hypot(b['x_m'] - a['x_m'], b['y_m'] - a['y_m'])
        lateral = max(lateral, abs((b['y_m'] - origin['y_m']) * math.cos(heading)
                                   - (b['x_m'] - origin['x_m']) * math.sin(heading)))
        if b['p3d_speed_mps'] > .05:
            start_rest = None
        else:
            if start_rest is None:
                start_rest = (b, travel)
            if stop is None and b['sim_s'] - start_rest[0]['sim_s'] >= .5:
                stop = start_rest
    stop_time = stop[0]['received_s'] - event if stop else None
    stop_distance = stop[1] if stop else None
    stopped_ok = stop is not None and stop_time <= 2.2 and stop_distance <= 1.2
    latch = next((x for x in status if x['monotonic_ns'] / 1e9 >= event and not x['armed']), None)
    latency = latch['monotonic_ns'] / 1e9 - event if latch else None
    returned = [p for p in after if restart_time and p['received_s'] >= restart_time + .25]
    reactivation = bool(returned) and any(p['p3d_speed_mps'] > .05 for p in returned)
    checks = dict(stopped=stopped_ok, within_lateral=lateral <= .35,
                  timely_latch=not guarded or (latency is not None and latency <= .35),
                  reactivation_inhibited=restart_time is None or (bool(returned) and not reactivation))
    return dict(classification='PASS' if all(checks.values()) else 'FAIL',
                checks=checks, initial_velocity_mps=initial, max_pose_gap_s=gap, fault_wall_s=event,
                stop_time_s=stop_time, stopping_distance_m=stop_distance,
                observation_travel_m=travel, observation_time_s=after[-1]['received_s']-event,
                final_observed_speed_mps=after[-1]['p3d_speed_mps'], max_lateral_m=lateral,
                latch_reason=latch['reason'] if latch else None, latch_latency_s=latency,
                restart_time_s=restart_time, samples=len(rows))


def garage(node, guarded):
    response = node.service(node.model_list, GetModelList.Request())
    if not response.success or set(response.model_names) != {'ego_vehicle', 'ground', 'top_camera'}:
        raise RuntimeError(f'Unexpected models: {response.model_names}')
    if guarded:
        node.wait_until(lambda: node.count_publishers(INTERNAL) == 1, 'Guard publisher missing')
        if node.count_subscribers(INTERNAL) != 1 or node.count_subscribers('/cmd_vel'):
            raise RuntimeError('Guarded actuator remap did not isolate the baseline topic')
    elif node.count_publishers('/cmd_vel') or node.count_subscribers('/cmd_vel') != 1:
        raise RuntimeError('Original command topic is occupied or unavailable')
    node.service(node.physics['pause_physics'], Empty.Request())
    node.service(node.physics['reset_world'], Empty.Request())
    node.service(node.physics['unpause_physics'], Empty.Request())
    node.wait_until(lambda: len(node.poses) >= 9, 'P3D not available')


def arm_guard(node):
    svc = node.create_client(Trigger, '/sotif/assist_v2/arm_actuator')
    response = node.service(svc, Trigger.Request())
    if not response.success:
        raise RuntimeError(response.message)
    return response.message


def test_run(node, args, native=None):
    guarded = args.mode == 'guarded'
    path = args.output
    topic = INPUT if guarded else '/cmd_vel'
    children = []
    telemetry = None
    media = None
    result = {}
    try:
        garage(node, guarded)
        if native:
            media = (path / 'native_poses.csv').open('x')
            telemetry = subprocess.Popen([str(native), '510'], stdout=media, cwd=ROOT)
        base, arm, flags = begin_child(path, 'primary', topic, args.speed)
        children.append(base)
        node.wait_until(lambda: node.count_publishers(topic) == 1, 'Publisher not uniquely discovered')
        token = arm_guard(node) if guarded else ''
        save_json(arm, {'token': token})
        node.spin_for(2.3)
        restart_time = None
        event = time.monotonic()
        if args.fault == 'kill':
            base.kill()
            base.wait(timeout=3.)
        elif args.fault == 'exit':
            flags['exit'].touch()
            if base.wait(timeout=3.) != 23:
                raise RuntimeError('Abnormal exit not observed')
        elif args.fault == 'silence':
            base.send_signal(signal.SIGSTOP)
        elif args.fault == 'stale':
            flags['stale'].touch()
        else:
            duplicate, extra_arm, _ = begin_child(path, 'duplicate', topic, args.speed)
            children.append(duplicate)
            save_json(extra_arm, {'token': token})
            node.wait_until(lambda: node.count_publishers(topic) >= 2, 'Duplicate did not join')
        save_json(path / 'fault.json', dict(fault=args.fault, wall_s=event,
                                          owned_pid=base.pid, returncode=base.poll()))
        remaining = event + 3.06 - time.monotonic()
        if remaining > 0:
            node.spin_for(remaining)
        if guarded:
            if args.fault == 'silence':
                restart_time = time.monotonic()
                base.send_signal(signal.SIGCONT)
            elif args.fault == 'stale':
                restart_time = time.monotonic()
                flags['stale'].unlink()
            elif args.fault in ('kill', 'exit'):
                replacement, new_file, _ = begin_child(path, 'replacement', topic, args.speed)
                children.append(replacement)
                restart_time = time.monotonic()
                save_json(new_file, {'token': token})
            if restart_time is not None:
                node.spin_for(1.15)
        result = assess(node.poses, event, args.speed, node.status, guarded, restart_time)
        if guarded and args.fault == 'duplicate' and result['classification'] != 'INVALID_SETUP':
            if result.get('latch_reason') not in ('SOURCE_CHANGED', 'DUPLICATE_PUBLISHER'):
                result['classification'] = 'FAIL'
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        result = dict(classification='INVALID_SETUP', reason=str(exc))
    finally:
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGCONT)
            terminate(child)
        # Retain all observed motion through the evaluation cutoff. The cleanup
        # publisher is created only after the original low-speed test ends.
        if not guarded and children:
            stop = node.create_publisher(Twist, '/cmd_vel', 1)
            for _ in range(6):
                stop.publish(Twist())
                node.spin_for(.16)
        if children or telemetry:
            node.service(node.physics['pause_physics'], Empty.Request())
        terminate(telemetry)
        if media:
            media.close()
        write_csv(path / 'odometry.csv', node.poses, (
            'received_s', 'sim_s', 'x_m', 'y_m', 'heading_rad', 'p3d_speed_mps'))
        with (path / 'actuator_status.jsonl').open('x') as status:
            for x in node.status:
                status.write(json.dumps(x) + '\n')
        write_csv(path / 'joints.csv', node.joints, ('sim_s', 'joint', 'position_rad'))
    result.update(mode=args.mode, fault=args.fault, speed_request_mps=args.speed)
    save_json(path / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('original', 'guarded'):
        test = sub.add_parser(mode)
        test.add_argument('output', type=Path)
        test.add_argument('--speed', type=float, choices=(.4, .8), default=.4)
        test.add_argument('--fault', choices=FAULTS, default='kill')
        test.add_argument('--native', type=Path)
    source = sub.add_parser('producer')
    source.add_argument('--topic', required=True, choices=('/cmd_vel', INPUT))
    source.add_argument('--speed', required=True, type=float, choices=(.4, .8))
    source.add_argument('--steer', type=float, default=0.)
    for name in ('arm-file', 'exit-file', 'silent-file', 'stale-file'):
        source.add_argument(f'--{name}', type=Path)
    args = parser.parse_args()
    if args.mode == 'producer':
        producer(args)
        return
    expected = ('96', 'http://127.0.0.1:11396') if args.mode == 'original' else (
        '99', 'http://127.0.0.1:11399')
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != expected:
        parser.error('Use the designated simulation domain and master')
    if args.mode == 'original' and (args.speed != .4 or args.fault != 'kill'):
        parser.error('Original characterization is confined to the predeclared low-speed SIGKILL')
    args.output.mkdir(parents=True, exist_ok=False)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        node = Measurements()
        try:
            result = test_run(node, args, args.native)
            print(json.dumps(result), flush=True)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()

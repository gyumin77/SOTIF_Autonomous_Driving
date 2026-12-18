"""Run the latched command safety bench on the dedicated Gazebo vehicle."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from gazebo_msgs.srv import GetModelList
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Empty

from safety_supervisor_v1 import PERIOD, SafetySupervisor

ROOT = Path(__file__).resolve().parents[2]
TOPIC = '/sotif/safety_v1/intents'
EXPECTED = {'lost': ('LOST', .15), 'perception': ('PERCEPTION_TIMEOUT', .45),
            'path': ('PATH_TIMEOUT', .60), 'command': ('COMMAND_TIMEOUT', .35),
            'publisher': ('COMMAND_TIMEOUT', .35)}
sys.path.insert(0, str(ROOT / 'lane_monitor'))
from odometry import convert_pose


def save_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def source(args):
    """A separate upstream process. This source has no subscriptions."""
    rclpy.init()
    node = Node('sotif_safety_intent_injector')
    pub = node.create_publisher(String, args.topic, 16)
    path_time = None
    sequence = int(args.begin * 10**6)

    def send(kind, **fields):
        pub.publish(String(data=json.dumps(dict(kind=kind, epoch=args.epoch, **fields))))

    try:
        while rclpy.ok() and (now := time.monotonic()) < args.end:
            if now < args.begin or pub.get_subscription_count() != 1:
                time.sleep(.01)
                continue
            injected = args.fault_at <= now < args.fault_at + 2.35
            if injected and args.fault == 'publisher':
                save_json(args.event, dict(actual_fault_s=now, intentional_exit_code=23))
                os._exit(23)
            if injected and not args.event.exists():
                save_json(args.event, dict(actual_fault_s=now, fault=args.fault))
            if not injected or args.fault != 'perception':
                send('perception', observed_at=now,
                     mode='LOST' if injected and args.fault == 'lost' else 'NORMAL')
            if path_time is None or (now - path_time >= .10 and (not injected or args.fault != 'path')):
                sequence += 1
                path_time = now
                send('path', lease=dict(sequence=sequence, observed_at=now, valid_until=now + .45))
            if not injected or args.fault != 'command':
                send('command', lease=dict(path_sequence=sequence, issued_at=now,
                                           speed=args.speed, steering=args.steer))
            time.sleep(.025)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


class Bench(Node):
    def __init__(self):
        super().__init__('sotif_safety_v1_actuator')
        self.guard = SafetySupervisor()
        self.geometry = json.loads((ROOT / 'lane_monitor/data/vehicle_geometry.json').read_text())
        self.actuator = None
        self.commands = []
        self.poses = []
        self.joints = []
        self.intents = None
        self.intake = []
        self.create_subscription(Odometry, '/odom', self.measure, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.joint_state, qos_profile_sensor_data)
        self.create_timer(PERIOD, self.publish)
        self.model_list = self.create_client(GetModelList, '/get_model_list')
        self.physics = {name: self.create_client(Empty, '/' + name)
                         for name in ('pause_physics', 'reset_world', 'unpause_physics')}

    def spin_for(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.012)

    def service(self, client, request):
        if not client.wait_for_service(timeout_sec=4):
            raise RuntimeError(f'Unavailable service: {client.srv_name}')
        future = client.call_async(request)
        deadline = time.monotonic() + 5.
        while not future.done() and time.monotonic() < deadline:
            self.spin_for(.02)
        if not future.done() or future.exception():
            raise RuntimeError(f'Failed service call: {client.srv_name}')
        return future.result()

    def preflight(self):
        self.spin_for(.7)
        result = self.service(self.model_list, GetModelList.Request())
        if not result.success or set(result.model_names) != {'ego_vehicle', 'ground', 'top_camera'}:
            raise RuntimeError(f'Unexpected models {result.model_names}')
        endpoints = self.get_subscriptions_info_by_topic('/cmd_vel')
        if len(endpoints) != 1 or endpoints[0].node_name != 'simulation_pruis_hybrid_drive':
            raise RuntimeError('Unexpected /cmd_vel actuator subscription')
        if self.get_publishers_info_by_topic('/cmd_vel'):
            raise RuntimeError('Another /cmd_vel publisher owns the actuator')
        self.actuator = self.create_publisher(Twist, '/cmd_vel', 1)
        self.spin_for(.25)
        self.check_exclusive()

    def check_exclusive(self):
        owners = self.get_publishers_info_by_topic('/cmd_vel')
        if len(owners) != 1 or owners[0].node_name != self.get_name():
            raise RuntimeError('Lost exclusive actuator publisher')

    def receive(self, message):
        now = time.monotonic()
        try:
            wire = json.loads(message.data)
            if type(wire) is not dict:
                raise ValueError('expected dictionary')
            self.intake.append(dict(wall_s=now, kind=wire.get('kind'), epoch=wire.get('epoch')))
            self.guard.offer(wire, now)
        except (ValueError, TypeError):
            self.guard.stop('INVALID_INPUT', now)

    def publish(self):
        if self.actuator is None:
            return
        now = time.monotonic()
        out = self.guard.tick(now)
        msg = Twist()
        msg.linear.x = out.speed
        msg.angular.z = out.steer
        self.actuator.publish(msg)
        self.commands.append(dict(wall_s=now, speed=out.speed, steering=out.steer,
                                  armed=self.guard.armed, reason=out.reason))

    def measure(self, msg):
        if (msg.header.frame_id, msg.child_frame_id) != ('world', 'base_link'):
            return
        recv = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.poses and stamp <= self.poses[-1]['sim_s']:
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            pose, _ = convert_pose(self.geometry, 'world', 'base_link', [p.x, p.y, p.z],
                                   [q.x, q.y, q.z, q.w])
        except ValueError:
            return
        angle = math.atan2(-pose[1, 1], -pose[0, 1])
        v = msg.twist.twist.linear
        self.poses.append(dict(received_s=recv, sim_s=stamp, x_m=float(pose[0, 3]),
                               y_m=float(pose[1, 3]), heading_rad=angle,
                               p3d_speed_mps=math.hypot(v.x, v.y)))

    def joint_state(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        for index, name in enumerate(msg.name):
            if 'steer' in name and index < len(msg.position):
                self.joints.append(dict(sim_s=stamp, joint=name, position_rad=msg.position[index]))

    def shutdown_vehicle(self):
        self.guard.stop('BENCH_END', time.monotonic())
        self.spin_for(1.05)
        self.service(self.physics['pause_physics'], Empty.Request())


def write_csv(path, rows, fields):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(poses, commands, event, speed, fault, restarted, inputs_returned):
    before = [p for p in poses if event - .32 <= p['received_s'] <= event]
    after = [p for p in poses if p['received_s'] > event]
    if len(before) < 3 or len(after) < 12:
        return dict(classification='INVALID_SETUP', reason='insufficient valid P3D samples')
    initial = sum(p['p3d_speed_mps'] for p in before) / len(before)
    if not .65 * speed <= initial <= 1.20 * speed:
        return dict(classification='INVALID_SETUP', reason='initial speed outside envelope',
                    initial_velocity_mps=initial)
    anchor = before[-1]
    expected, latency_limit = EXPECTED[fault]
    response = next((x for x in commands if x['wall_s'] >= event and not x['armed']), None)
    at_rest = None
    rest = None
    distance = 0.
    stop_distance = None
    lateral = 0.
    positions = [anchor, *after]
    max_gap = max(x['sim_s'] - y['sim_s'] for y, x in zip(positions, positions[1:]))
    for previous, pose in zip(positions, positions[1:]):
        distance += math.hypot(pose['x_m'] - previous['x_m'], pose['y_m'] - previous['y_m'])
        lateral = max(lateral, abs(
            -(pose['x_m'] - anchor['x_m']) * math.sin(anchor['heading_rad'])
            + (pose['y_m'] - anchor['y_m']) * math.cos(anchor['heading_rad'])))
        if pose['p3d_speed_mps'] > .05:
            at_rest = None
            continue
        if at_rest is None:
            at_rest, first_distance = pose, distance
        if rest is None and pose['sim_s'] - at_rest['sim_s'] >= .5:
            rest, stop_distance = at_rest, first_distance
    resumed = [x for x in commands if x['wall_s'] >= event + 2.35]
    residual_poses = [p for p in after if p['received_s'] >= event + 2.35]
    residual = None
    if len(residual_poses) > 1:
        first = residual_poses[0]
        residual = max(math.hypot(x['x_m'] - first['x_m'], x['y_m'] - first['y_m'])
                       for x in residual_poses)
    response_s = response['wall_s'] - event if response else None
    stop_s = rest['received_s'] - event if rest else None
    slow = [p['p3d_speed_mps'] for p in after]
    peak_decel = max((a - b) / (y['sim_s'] - x['sim_s'])
                     for a, b, x, y in zip(slow, slow[1:], after, after[1:]))
    tests = dict(
        response=response_s is not None and response_s <= latency_limit,
        reason=response is not None and response['reason'] == expected,
        stopped=stop_s is not None and stop_s <= 2.2 and stop_distance <= 1.2,
        lateral=lateral <= .35,
        continued_inhibit=bool(resumed and all(x['speed'] == 0 and x['steering'] == 0 for x in resumed)),
        residual=residual is not None and residual <= .05,
        producer_restart=fault != 'publisher' or restarted,
        resumed_inputs_observed=inputs_returned,
    )
    classification = 'INVALID_SETUP' if max_gap > .2 else 'PASS' if all(tests.values()) else 'FAIL'
    return dict(classification=classification, tests=tests, fault_wall_s=event,
                initial_velocity_mps=initial, response_s=response_s, stop_time_s=stop_s,
                stopping_distance_m=stop_distance, lateral_displacement_m=lateral,
                peak_sampled_deceleration_mps2=peak_decel, post_recovery_residual_m=residual,
                max_p3d_gap_sim_s=max_gap, response_reason=response['reason'] if response else None,
                resumed_inputs_denied=tests['continued_inhibit'])


def start_source(folder, begin, fault_at, end, speed, steer, fault, epoch, label, topic):
    cmd = [sys.executable, '-B', str(Path(__file__).resolve()), 'producer',
           '--begin', str(begin), '--end', str(end), '--fault-at', str(fault_at),
           '--speed', str(speed), '--steer', str(steer), '--fault', fault,
           '--epoch', str(epoch), '--topic', topic, '--event', str(folder / f'{label}_event.json')]
    save_json(folder / f'{label}_command.json', cmd)
    with (folder / f'{label}.log').open('x') as stream:
        return subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)


def trial(node, root, speed, fault, epoch, steer):
    root.mkdir()
    node.guard = SafetySupervisor()
    node.commands.clear()
    node.intake.clear()
    topic = f'{TOPIC}/{root.parent.name}_{epoch}'
    node.intents = node.create_subscription(String, topic, node.receive, 32)
    node.poses.clear()
    node.joints.clear()
    processes = []
    try:
        node.check_exclusive()
        node.service(node.physics['pause_physics'], Empty.Request())
        node.service(node.physics['reset_world'], Empty.Request())
        node.service(node.physics['unpause_physics'], Empty.Request())
        begin = time.monotonic() + 2.
        fault_at, end = begin + 2., begin + 5.4
        processes.append(start_source(root, begin, fault_at, end, speed, steer, fault, epoch, 'producer', topic))
        while time.monotonic() < begin - .18 and not node.get_publishers_info_by_topic(topic):
            node.spin_for(.05)
        if len(node.get_publishers_info_by_topic(topic)) != 1:
            raise RuntimeError('Test intent publisher discovery failed')
        if not node.guard.arm(epoch, begin - .005):
            raise RuntimeError('Explicit arm rejected')
        restarted = False
        while time.monotonic() < end:
            node.spin_for(.055)
            node.check_exclusive()
            if (fault == 'publisher' and not restarted and time.monotonic() >= fault_at + 2.20
                    and processes[0].poll() == 23):
                processes.append(start_source(root, fault_at + 2.35, end + 1., end, speed,
                                              steer, 'none', epoch, 'restarted', topic))
                restarted = True
        event_file = root / 'producer_event.json'
        if not event_file.is_file():
            raise RuntimeError('Missing injected fault event')
        event = json.loads(event_file.read_text())['actual_fault_s']
        if restarted:
            restarted = processes[0].poll() == 23 and len(processes) == 2
        inputs_returned = any(x['wall_s'] >= event + 2.40 and x['kind'] == 'command'
                              and x['epoch'] == epoch for x in node.intake)
        result = evaluate(node.poses, node.commands, event, speed, fault, restarted, inputs_returned)
    except (OSError, RuntimeError) as exc:
        result = dict(classification='INVALID_SETUP', reason=str(exc))
    finally:
        for child in processes:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=4)
        node.shutdown_vehicle()
        node.destroy_subscription(node.intents)
        node.intents = None
        write_csv(root / 'input_events.csv', node.intake, ('wall_s', 'kind', 'epoch'))
        write_csv(root / 'odometry.csv', node.poses,
                  ('received_s', 'sim_s', 'x_m', 'y_m', 'heading_rad', 'p3d_speed_mps'))
        write_csv(root / 'commands.csv', node.commands, ('wall_s', 'speed', 'steering', 'armed', 'reason'))
        write_csv(root / 'joints.csv', node.joints, ('sim_s', 'joint', 'position_rad'))
    result.update(speed_request_mps=speed, steering_request_rad=steer, fault=fault)
    save_json(root / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    run = sub.add_parser('run')
    run.add_argument('output', type=Path)
    run.add_argument('--speeds', nargs='+', choices=(.4, .8), type=float, default=(.4, .8))
    run.add_argument('--faults', nargs='+', choices=tuple(EXPECTED), default=tuple(EXPECTED))
    producer = sub.add_parser('producer')
    for name in ('begin', 'end', 'fault-at', 'speed', 'steer'):
        producer.add_argument('--' + name, required=True, type=float)
    producer.add_argument('--fault', required=True, choices=(*EXPECTED, 'none'))
    producer.add_argument('--topic', required=True)
    producer.add_argument('--event', type=Path, required=True)
    producer.add_argument('--epoch', type=int, required=True)
    args = parser.parse_args()
    if args.mode == 'producer':
        source(args)
        return
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '96', 'http://127.0.0.1:11396'):
        parser.error('Dedicated simulation domain and master are required')
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [(speed, fault) for speed in args.speeds for fault in args.faults]
    save_json(args.output / 'matrix.json', cases)
    with (ROOT / 'validation_results/sotif_v411_20261207/world.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        node = Bench()
        try:
            node.preflight()
            with (args.output / 'trials.jsonl').open('x', buffering=1) as journal:
                for index, (speed, fault) in enumerate(cases, 1):
                    result = trial(node, args.output / f'{index:02d}_{speed:.1f}_{fault}',
                                   speed, fault, index, .035 if fault == 'lost' else 0.)
                    journal.write(json.dumps(result) + '\n')
                    print(json.dumps(result), flush=True)
        finally:
            if node.actuator is not None:
                node.shutdown_vehicle()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()

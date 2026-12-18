"""Exercise prolonged latched stop and explicit recovery in the same Gazebo epoch."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

import rclpy
from std_msgs.msg import String

from run_safety_v1 import Bench, ROOT, TOPIC, Empty, evaluate, save_json, start_source, write_csv


def until(node, deadline):
    while time.monotonic() < deadline:
        node.spin_for(.035)
        node.check_exclusive()


def trial(node, output):
    speed = .80
    topic = f'{TOPIC}/{output.name}_recovery'
    node.intents = node.create_subscription(String,
                                            topic, node.receive, 32)
    children = []
    result = {}
    try:
        for action in ('pause_physics', 'reset_world', 'unpause_physics'):
            node.service(node.physics[action], Empty.Request())
        begin = time.monotonic() + 2.25
        first_fault = begin + 2.
        original_end = first_fault + 6.1
        recovery = first_fault + 7.
        second_fault = recovery + 2.
        end = second_fault + 3.45
        children.append(start_source(output, begin, first_fault, original_end,
                                     speed, 0., 'lost', 1, 'original', topic))
        until(node, begin - .05)
        if len(node.get_publishers_info_by_topic(topic)) != 1 or not node.guard.arm(1, time.monotonic()):
            raise RuntimeError('Initial request source absent or arm rejected')
        until(node, original_end + .15)
        children[0].wait(timeout=2)
        children.append(start_source(output, recovery, second_fault, end, speed,
                                     0., 'lost', 2, 'replacement', topic))
        until(node, recovery - .015)
        if len(node.get_publishers_info_by_topic(topic)) != 1:
            raise RuntimeError('Recovery publisher did not discover')
        arm_time = time.monotonic()
        if not node.guard.arm(2, arm_time):
            raise RuntimeError('New explicit arm rejected')
        until(node, end)
        faults = [json.loads((output / f'{label}_event.json').read_text())['actual_fault_s']
                  for label in ('original', 'replacement')]
        hold = [p for p in node.poses if faults[0] + 2.35 <= p['received_s'] < arm_time]
        held_commands = [p for p in node.commands if faults[0] + 2.35 <= p['wall_s'] < arm_time]
        if not hold or not held_commands:
            raise RuntimeError('Missing held-stop evidence')
        point = hold[0]
        displacement = max(math.hypot(p['x_m'] - point['x_m'], p['y_m'] - point['y_m']) for p in hold)
        residual = max(p['p3d_speed_mps'] for p in hold)
        cut = lambda xs, key: [p for p in xs if p[key] >= arm_time]
        returned = any(row['wall_s'] >= faults[1] + 2.40 and row['kind'] == 'command'
                       for row in node.intake)
        second = evaluate(cut(node.poses, 'received_s'), cut(node.commands, 'wall_s'),
                          faults[1], speed, 'lost', restarted=False, inputs_returned=returned)
        original_returned = any(faults[0] + 2.40 <= row['wall_s'] < arm_time
                                and row['kind'] == 'command' for row in node.intake)
        criteria = dict(zero_during_hold=all(p['speed'] == 0 for p in held_commands),
                        original_returned_inhibited=original_returned and residual <= .05,
                        displacement=displacement <= .05, second_stop=second['classification'] == 'PASS')
        result = dict(classification='PASS' if all(criteria.values()) else 'FAIL', criteria=criteria,
                      first_fault_wall_s=faults[0], hold_before_arm_s=arm_time - faults[0],
                      residual_hold_velocity_mps=residual, residual_hold_distance_m=displacement,
                      recovery_arm_wall_s=arm_time, second_stop=second)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result = dict(classification='INVALID_SETUP', reason=str(exc))
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=4)
        node.shutdown_vehicle()
        write_csv(output / 'odometry.csv', node.poses,
                  ('received_s', 'sim_s', 'x_m', 'y_m', 'heading_rad', 'p3d_speed_mps'))
        write_csv(output / 'commands.csv', node.commands, ('wall_s', 'speed', 'steering', 'armed', 'reason'))
        write_csv(output / 'input_events.csv', node.intake, ('wall_s', 'kind', 'epoch'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '96', 'http://127.0.0.1:11396'):
        parser.error('Dedicated simulation domain and master are required')
    args.output.mkdir(parents=True, exist_ok=False)
    with (ROOT / 'validation_results/sotif_v411_20261207/world.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        node = Bench()
        try:
            node.preflight()
            result = trial(node, args.output)
            save_json(args.output / 'result.json', result)
            print(json.dumps(result), flush=True)
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()

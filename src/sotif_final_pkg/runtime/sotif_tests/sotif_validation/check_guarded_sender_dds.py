"""End-to-end DDS test for the bench command path. Publishes no actuator commands."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from geometry_msgs.msg import Twist
import rclpy
from std_msgs.msg import String


def main():
    unique = '/sotif/watchdog_check_' + uuid.uuid4().hex
    parent = Path(__file__).resolve().parent
    child = subprocess.Popen([sys.executable, '-B', str(parent / 'guarded_sender_bench.py'),
        '--ros-args', '-r', f'/sotif/v47/bench/cmd_vel:={unique}/output',
        '-r', f'/sotif/v47/bench/request:={unique}/request'])
    rclpy.init()
    node = rclpy.create_node('sotif_watchdog_check')
    published = node.create_publisher(String, unique + '/request', 10)
    seen = []

    def receive(msg):
        seen.append((time.monotonic(), msg.linear.x, msg.angular.z))

    node.create_subscription(Twist, unique + '/output', receive, 10)

    def spin_until(predicate, timeout):
        end = time.monotonic() + timeout
        while not predicate() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.025)
        return predicate()

    def send(path_sequence, observed_at, mode='NORMAL'):
        now = time.monotonic()
        msg = String()
        msg.data = json.dumps({'mode': mode, 'path': {'sequence': path_sequence,
            'observed_at': observed_at, 'valid_until': observed_at + 0.44},
            'command': {'path_sequence': path_sequence, 'issued_at': now, 'speed': .5, 'steering': .1}})
        published.publish(msg)
        return now

    try:
        assert spin_until(lambda: published.get_subscription_count() == 1 and bool(seen), 5.)
        observed = time.monotonic()
        send(1, observed)
        assert spin_until(lambda: seen[-1][1:] == (.5, .1), .18)
        renew_at = observed + .12
        for _ in range(3):
            spin_until(lambda: time.monotonic() >= renew_at, .14)
            send(1, observed)
            renew_at += .11
        assert spin_until(lambda: seen[-1][1:] == (0., 0.), .2)
        first_zero = seen[-1][0]
        assert first_zero - observed < .53
        send(2, time.monotonic())
        assert spin_until(lambda: seen[-1][1:] == (.5, .1), .18)
        assert spin_until(lambda: seen[-1][1:] == (0., 0.), .27)
        send(3, time.monotonic())
        assert spin_until(lambda: seen[-1][1:] == (.5, .1), .18)
        loss = send(3, time.monotonic(), 'LOST')
        assert spin_until(lambda: seen[-1][1:] == (0., 0.), .12)
        print(json.dumps({'passed': True, 'watchdog_samples': len(seen),
            'path_zero_after_s': first_zero - observed,
            'lost_zero_after_s': seen[-1][0] - loss, 'samples': seen}))
    finally:
        node.destroy_node()
        rclpy.shutdown()
        child.send_signal(signal.SIGINT)
        assert child.wait(timeout=5) == 0


if __name__ == '__main__':
    main()

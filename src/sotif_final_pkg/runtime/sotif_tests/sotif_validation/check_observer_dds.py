"""Run V4.7 observer input regressions in isolated localhost domain 97."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

import rclpy
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from interfaces_pkg.msg import DetectionArray, LaneInfo
from sensor_msgs.msg import Image
from std_msgs.msg import String

from replay_geometry_bag import prior


CAMERA = '/sotif/input_check/camera'


def detection_fixture(trial):
    selection = json.loads((trial.parent.parent / 'v46_bag_samples/frames.json').read_text())
    first_stamp = next(f['stamp_ns'] for f in selection if f['name'] == trial.name + '_1')
    _, stamp = prior(trial, first_stamp)
    bag = (trial / 'input_bag/input_bag_0.db3').resolve()
    with sqlite3.connect(f'{bag.as_uri()}?mode=ro', uri=True) as db:
        for data, in db.execute(
                'SELECT data FROM messages JOIN topics ON topics.id = messages.topic_id '
                'WHERE name = ?', ('/sotif/v43_blackout/detections',)):
            msg = deserialize_message(data, DetectionArray)
            if msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec == stamp:
                return msg
    raise ValueError('fixture is missing the selected pre-blackout stamp')


def set_stamp(header, stamp):
    header.stamp.sec, header.stamp.nanosec = divmod(stamp, 10**9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('ROS_LOCALHOST_ONLY')) != ('97', '1'):
        parser.error('offline synthetic publisher requires localhost-only domain 97')
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = detection_fixture(args.trial.resolve())
    stamp = fixture.header.stamp.sec * 10**9 + fixture.header.stamp.nanosec
    observer = Path(__file__).with_name('instrument_v46.py')
    env = dict(os.environ, SOTIF_OBSERVER_VERSION='v47', SOTIF_TRIAL_DIR=str(args.output.resolve()),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    worker_log = (args.output / 'observer.log').open('x')
    worker = subprocess.Popen([sys.executable, '-B', str(observer), '--camera', CAMERA],
                              env=env, stdout=worker_log, stderr=subprocess.STDOUT)
    rclpy.init()
    node = rclpy.create_node('sotif_observer_input_check')
    cameras = node.create_publisher(Image, CAMERA, 10)
    detections = node.create_publisher(DetectionArray, '/detections', 10)
    clock = node.create_publisher(Clock, '/clock', 10)
    orphan = node.create_publisher(LaneInfo, '/yolov8_lane_info', 10)
    statuses = []
    node.create_subscription(String, '/sotif/lane_v43/status',
                             lambda msg: statuses.append(json.loads(msg.data)), 10)

    def wait_for(condition, timeout=5.):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.02)
        assert condition(), statuses[-1] if statuses else 'no observer status'

    def status(field, default=0):
        return statuses[-1].get(field, default) if statuses else default

    try:
        wait_for(lambda: all(pub.get_subscription_count() == 1
                             for pub in (cameras, detections, clock, orphan)))
        tick = Clock()
        tick.clock = fixture.header.stamp
        good = Image(width=640, height=480, encoding='bgr8', step=1920,
                     data=bytes(640 * 480 * 3))
        set_stamp(good.header, stamp)
        # Allow best-effort clock discovery and prove the checker received a
        # clock sample before exercising rewind behavior.
        for _ in range(5):
            clock.publish(tick)
            rclpy.spin_once(node, timeout_sec=.05)
        late_camera = deepcopy(good)
        set_stamp(late_camera.header, stamp - 700_000_000)
        cameras.publish(late_camera)
        wait_for(lambda: status('stale_camera_frame') == 1)
        cameras.publish(good)
        wait_for(lambda: status('camera_frames') == 1)
        detections.publish(fixture)
        wait_for(lambda: status('normal_accepted') == 1)
        detections.publish(fixture)
        stale = deepcopy(fixture)
        set_stamp(stale.header, stamp - 600_000_000)
        detections.publish(stale)
        orphan.publish(LaneInfo())
        bad = Image(width=320, height=480, encoding='bgr8', step=960,
                    data=bytes(320 * 480 * 3))
        set_stamp(bad.header, stamp + 30_000_000)
        cameras.publish(bad)
        wait_for(lambda: status('invalid_camera_metadata') == 1)
        wait_for(lambda: status('reason') == 'camera_stale')
        assert status('normal_accepted') == 1 and status('camera_frames') == 1
        assert status('stale_or_duplicate_detection') >= 1
        rewind = Clock()
        rewind.clock.sec, rewind.clock.nanosec = divmod(stamp - 1_000_000_000, 10**9)
        for _ in range(5):
            clock.publish(rewind)
            rclpy.spin_once(node, timeout_sec=.05)
        wait_for(lambda: status('clock_rewind') == 1)
        cameras.publish(good)
        wait_for(lambda: status('stale_camera_frame') == 2)
        assert status('mode') == 'LOST' and status('normal_accepted') == 1
        (args.output / 'status.json').write_text(json.dumps(statuses, indent=2) + '\n')
        print('PASS: exact-one paired acceptance, duplicate/stale filtering, invalid image, clock rewind')
    finally:
        node.destroy_node()
        rclpy.shutdown()
        worker.send_signal(signal.SIGINT)
        worker.wait(timeout=10)
        worker_log.close()


if __name__ == '__main__':
    main()

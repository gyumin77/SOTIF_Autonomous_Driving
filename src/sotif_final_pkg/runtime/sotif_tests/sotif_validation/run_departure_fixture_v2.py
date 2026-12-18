"""Independent dynamic road-crossing fixture and overhead evidence capture."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from launch_actuator_v2 import generate_sdf, start, stop
from run_actuator_v2 import (INPUT, Empty, Measurements, arm_guard, assess, begin_child, garage,
                             save_json, terminate, write_csv)


class Fixture(Measurements):
    def __init__(self, path):
        super().__init__()
        self.bridge = CvBridge()
        self.samples = []
        self.frames = 0
        self.writer = cv2.VideoWriter(str(path/'overhead_trajectory.mp4'),
                                      cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
        if not self.writer.isOpened():
            raise RuntimeError('Could not create overhead video')
        self.create_subscription(Image, '/top_camera/image_raw', self.image, qos_profile_sensor_data)

    def image(self, msg):
        self.frames += 1
        if self.frames % 3 == 0:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
            self.writer.write(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
            self.samples.append(dict(frame=len(self.samples), sim_s=stamp, received_s=time.monotonic()))


def run(path, native, route):
    rclpy.init()
    node = Fixture(path)
    publisher = telemetry = media = None
    try:
        garage(node, True)
        if route == 'crossing':
            node.service(node.physics['pause_physics'], Empty.Request())
            subprocess.run(['gz', 'model', '-m', 'ego_vehicle', '-x', '-5.8', '-y', '-22.9',
                            '-z', '.011641', '-R', '0', '-P', '0', '-Y', '2.90'],
                           timeout=5, check=True, capture_output=True)
            node.poses.clear()
            node.service(node.physics['unpause_physics'], Empty.Request())
        node.spin_for(.35)
        media = (path/'native_poses.csv').open('x')
        telemetry = subprocess.Popen([str(native), '1150'], stdout=media)
        publisher, enable, flags = begin_child(path, 'crossing', INPUT, .8)
        node.wait_until(lambda: node.count_publishers(INPUT) == 1, 'Fixture publisher not discovered')
        save_json(enable, {'token': arm_guard(node)})
        node.spin_for(15. if route == 'crossing' else 2.3)
        event = time.monotonic()
        flags['silent'].touch()
        node.spin_for(3.)
        result = assess(node.poses, event, .8, node.status, True)
        result['fixture'] = route
        save_json(path/'result.json', result)
        print(result, flush=True)
    finally:
        terminate(publisher)
        node.service(node.physics['pause_physics'], Empty.Request())
        terminate(telemetry)
        if media:
            media.close()
        node.writer.release()
        write_csv(path/'odometry.csv', node.poses, (
            'received_s','sim_s','x_m','y_m','heading_rad','p3d_speed_mps'))
        write_csv(path/'overhead_timestamps.csv', node.samples, ('frame','sim_s','received_s'))
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--plugin', required=True, type=Path)
    p.add_argument('--native', required=True, type=Path)
    p.add_argument('--route', choices=('crossing', 'in-lane'), default='crossing')
    p.add_argument('--child', action='store_true')
    args = p.parse_args()
    if args.child:
        run(args.output, args.native, args.route)
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output/'prius_guarded_v2.sdf'
    generate_sdf(model, args.plugin)
    server = None
    try:
        server, env = start(args.output, model)
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                        str(args.output), '--plugin', str(args.plugin), '--native', str(args.native),
                        '--route', args.route, '--child'], env=env, check=True, timeout=40.)
    finally:
        stop(server)


if __name__ == '__main__':
    main()

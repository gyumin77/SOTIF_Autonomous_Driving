"""Collect independent Gazebo pose and overhead imagery for static departure checks."""
import argparse
from collections import defaultdict
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetModelList
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Empty

from audit_departure_bag import ROOT, classify
from alignment_diagnostics import pose_error
from odometry import convert_pose, quaternion_matrix
from vehicle_geometry import inspect_vehicle, world_geometry

CASES = (
    ('in_lane', -2.60, -22.70, 1.563693, 0, 0),
    ('partial_lane', -2.60, -21.30, 1.563693, 2, 0),
    ('adjacent_lane', -2.60, -19.70, 1.563693, 4, 0),
    ('outside_road', -2.60, -26.50, 1.563693, 4, 4),
    ('orientation_check', 0., 0., -.72, 4, 4),
)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Capture(Node):
    def __init__(self):
        super().__init__('sotif_independent_departure_v411')
        self.geometry = inspect_vehicle(ROOT / 'src/simulation_pkg/models/prius_hybrid/model.sdf')
        self.poses = []
        self.image = self.front = self.camera_info = None
        self.create_subscription(Odometry, '/odom', self.on_pose, qos_profile_sensor_data)
        self.create_subscription(Image, '/top_camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self.on_front, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/top_camera/camera_info', self.on_camera_info, qos_profile_sensor_data)
        self.physics = {name: self.create_client(Empty, '/' + name)
                        for name in ('pause_physics', 'reset_world', 'unpause_physics')}
        self.models = self.create_client(GetModelList, '/get_model_list')

    def on_pose(self, msg):
        if (msg.header.frame_id, msg.child_frame_id) != ('world', 'base_link'):
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            transform, _ = convert_pose(self.geometry, 'world', 'base_link', [p.x, p.y, p.z],
                                        [q.x, q.y, q.z, q.w])
        except ValueError:
            return
        self.poses.append((seconds(msg.header.stamp), transform))

    def on_image(self, msg):
        self.image = msg

    def on_front(self, msg):
        self.front = msg

    def on_camera_info(self, msg):
        self.camera_info = msg

    def request(self, client, msg):
        if not client.wait_for_service(timeout_sec=4):
            raise RuntimeError('Missing physics service: ' + client.srv_name)
        future = client.call_async(msg)
        deadline = time.monotonic() + 5.
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.025)
        if not future.done() or future.exception():
            raise RuntimeError('Physics service failed: ' + client.srv_name)
        return future.result()

    def action(self, name):
        self.request(self.physics[name], Empty.Request())

    def preflight(self):
        result = self.request(self.models, GetModelList.Request())
        if not result.success or set(result.model_names) != {'ego_vehicle', 'ground', 'top_camera'}:
            raise RuntimeError('Unexpected simulator models')
        if self.get_publishers_info_by_topic('/cmd_vel'):
            raise RuntimeError('Existing command publisher on simulator')


def as_transform(row):
    _, _, _, x, y, z, qx, qy, qz, qw = row
    matrix, _ = quaternion_matrix([float(qx), float(qy), float(qz), float(qw)])
    matrix[:3, 3] = [float(x), float(y), float(z)]
    return matrix


def evaluate(reference, p3d, geometry, contour, margin):
    batches = defaultdict(dict)
    for row in csv.reader(reference.splitlines()):
        if len(row) == 10:
            sec, ns, name = row[:3]
            batches[int(sec) + int(ns) * 1e-9][name] = as_transform(row)
    states = []
    frame_matches = []
    gaps = []
    for start, poses in sorted(batches.items()):
        native = poses['ego_vehicle'] @ poses['ego_vehicle::chassis']
        nearest_t, nearest = min(p3d, key=lambda sample: abs(sample[0] - start))
        gaps.append(abs(nearest_t - start))
        if gaps[-1] > .03:
            continue
        nominal, _ = world_geometry(geometry, 0., 0., 0., nearest)
        physical = {}
        contact_heights = {}
        for name, model in geometry['wheels'].items():
            link = poses['ego_vehicle'] @ poses[f'ego_vehicle::{name}']
            col = next(item for item in geometry['collisions']
                       if item['link'] == name and item['type'] == 'sphere')
            center = link @ np.r_[col['collision_pose'][:3], 1.]
            physical[name] = {'center': center[:2].tolist()}
            contact_heights[name] = float(center[2] - model['collision_radius_m'])
        error = pose_error(nearest, native)
        error['stamp_skew_s'] = gaps[-1]
        error['maximum_wheel_xy_difference_m'] = max(
            math.dist(physical[k]['center'], nominal[k]['center']) for k in nominal)
        frame_matches.append(error)
        states.append(dict(selected_lane=classify(physical, (contour['outer'], contour['center']), margin),
                           whole_road=classify(physical, (contour['outer'], contour['inner']), margin),
                           wheel_sphere_lowest_z_m=contact_heights))
    if not states:
        raise RuntimeError('No synchronized independent pose batches')
    return frame_matches, states, max(gaps)


def capture(node, binary, folder, case, contour, margin):
    name, x, y, yaw, expected_lane, expected_road = case
    folder.mkdir()
    node.action('pause_physics')
    node.action('reset_world')
    command = ['gz', 'model', '-m', 'ego_vehicle', '-x', str(x), '-y', str(y), '-z', '.011641',
               '-R', '0', '-P', '0', '-Y', str(yaw)]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=8)
    node.poses.clear()
    node.image = node.front = None
    node.action('unpause_physics')
    time.sleep(.20)
    with (folder / 'native_poses.csv').open('x') as stream:
        with subprocess.Popen([str(binary), '24'], stdout=stream, stderr=subprocess.PIPE, text=True) as native:
            deadline = time.monotonic() + 8
            while native.poll() is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.03)
            if native.poll() is None:
                native.terminate()
                native.wait(timeout=2)
                raise RuntimeError('Native pose collector timed out')
            if native.returncode:
                raise RuntimeError(native.stderr.read())
    if node.image is None or node.front is None or not node.poses or node.camera_info is None:
        raise RuntimeError('Incomplete top/front camera or P3D capture')
    ros_pose = [(stamp, matrix.tolist()) for stamp, matrix in node.poses]
    (folder / 'p3d_chassis.json').write_text(json.dumps(ros_pose) + '\n')
    bridge = CvBridge()
    for label, frame in (('overhead', node.image), ('front', node.front)):
        if not cv2.imwrite(str(folder / f'{label}.png'), bridge.imgmsg_to_cv2(frame, desired_encoding='bgr8')):
            raise RuntimeError('Failed to save camera frame')
    (folder / 'camera_info.json').write_text(json.dumps(dict(
        k=list(node.camera_info.k), image_stamp_s=seconds(node.image.header.stamp),
        width=node.image.width, height=node.image.height), indent=2) + '\n')
    errors, states, max_unfiltered_skew = evaluate((folder / 'native_poses.csv').read_text(),
                                                  node.poses, node.geometry, contour, margin)
    lane_correct = [sum(v == 'OUTSIDE' for v in state['selected_lane'].values()) == expected_lane
                    for state in states]
    road_correct = [sum(v == 'OUTSIDE' for v in state['whole_road'].values()) == expected_road
                    for state in states]
    summary = dict(case=name, requested_pose=[x, y, yaw],
                   expected_lane_out=expected_lane, expected_road_out=expected_road,
                   matched_pairs=len(errors), max_unfiltered_skew_s=max_unfiltered_skew,
                   largest_chassis_position_error_m=max(t['position_error_m'] for t in errors),
                   largest_chassis_attitude_error_rad=max(t['rotation_error_rad'] for t in errors),
                   largest_wheel_xy_error_m=max(t['maximum_wheel_xy_difference_m'] for t in errors),
                   lane_count_matches=sum(lane_correct), road_count_matches=sum(road_correct),
                   native_wheels=states, pose_checks=errors)
    (folder / 'result.json').write_text(json.dumps(summary, indent=2) + '\n')
    return {key: value for key, value in summary.items() if key not in ('native_wheels', 'pose_checks')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native-tool', type=Path, required=True)
    args = parser.parse_args()
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '96', 'http://127.0.0.1:11396'):
        parser.error('Requires dedicated Gazebo domain and master')
    args.output.mkdir(parents=True, exist_ok=False)
    lane_map = json.loads((ROOT / 'lane_monitor/data/lane_boundaries.json').read_text())
    contour = {k: np.asarray(b['world_xy_m'], np.float32) for k, b in lane_map['boundaries'].items()}
    margin = max(b['uncertainty_m'] for b in lane_map['boundaries'].values())
    done = []
    with (ROOT / 'validation_results/sotif_v411_20261207/world.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        node = Capture()
        node.preflight()
        try:
            for case in CASES:
                folder = args.output / case[0]
                try:
                    result = capture(node, args.native_tool.resolve(), folder, case, contour, margin)
                except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
                    result = dict(case=case[0], classification='INVALID_SETUP', reason=str(exc))
                done.append(result)
                print(json.dumps(result), flush=True)
        finally:
            node.action('pause_physics')
            node.action('reset_world')
            node.destroy_node()
            rclpy.shutdown()
    (args.output / 'summary.json').write_text(json.dumps(done, indent=2) + '\n')


if __name__ == '__main__':
    main()

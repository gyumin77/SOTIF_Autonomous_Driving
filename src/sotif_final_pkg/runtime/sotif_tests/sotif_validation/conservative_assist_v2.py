"""Gazebo-only low-speed YOLO authority and stopping integration."""
from collections import Counter, OrderedDict
import json
import os
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from interfaces_pkg.msg import DetectionArray
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from assist_policy_v2 import ConservativeAssist, Mode
from input_integrity import FrameOrder, frame_age_valid, image_metadata_valid, stamp_ns
from replay_v410b2 import extract_pair
from run_actuator_v2 import INPUT

IMAGE = '/sotif/adaptive_gamma/enhanced_image_raw'
ARM = '/sotif/assist_v2/arm_controller'
ARM_ACTUATOR = '/sotif/assist_v2/arm_actuator'
STATE = '/sotif/assist_v2/controller_status'
FAULT = '/sotif/assist_v2/test_fault'


class Assist(Node):
    def __init__(self):
        super().__init__('sotif_conservative_assist_v2')
        self.policy = ConservativeAssist()
        self.bridge = CvBridge()
        self.clock_ns = None
        self.frames = OrderedDict()
        self.frame_order = FrameOrder()
        self.fault = 'none'
        self.detection_counts = Counter()
        self.token = None
        self.arm_future = None
        self.leased = self.create_publisher(TwistStamped, INPUT, qos_profile_sensor_data)
        self.status = self.create_publisher(String, STATE, 5)
        self.guard_arm = self.create_client(Trigger, ARM_ACTUATOR)
        self.create_service(Trigger, ARM, self.arm)
        self.create_subscription(DetectionArray, '/detections', self.detection, 1)
        self.camera_subscription = self.create_subscription(Image, IMAGE, self.camera, qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', self.clock, qos_profile_sensor_data)
        self.create_subscription(String, FAULT, self.inject, 5)
        self.create_timer(.025, self.tick)

    def inject(self, msg):
        if msg.data in ('none', 'perception', 'path', 'command'):
            self.fault = msg.data

    def camera(self, msg):
        if image_metadata_valid(msg):
            self.frames[stamp_ns(msg.header)] = time.monotonic()
            while len(self.frames) > 18:
                self.frames.popitem(last=False)

    def clock(self, msg):
        latest = msg.clock.sec * 10**9 + msg.clock.nanosec
        if self.clock_ns is not None and latest < self.clock_ns:
            self.frames.clear()
            self.frame_order = FrameOrder()
            self.policy.reset_sensor_epoch(time.monotonic())
        self.clock_ns = latest

    def detection(self, msg):
        now = time.monotonic()
        stamp = stamp_ns(msg.header)
        received = self.frames.get(stamp)
        if self.fault == 'perception':
            self.detection_counts['injected_loss'] += 1
            return
        if self.clock_ns is None or received is None:
            self.detection_counts['no_exact_camera_or_clock'] += 1
            return
        if not 0 <= now-received <= .35 or not frame_age_valid(stamp, self.clock_ns, 350_000_000):
            self.detection_counts['stale_camera_or_source'] += 1
            return
        if not self.frame_order.take(stamp):
            self.detection_counts['duplicate_or_reversed'] += 1
            return
        try:
            mask, centers = extract_pair(msg, 'lane2', self.bridge)
        except (cv2.error, TypeError, ValueError):
            self.detection_counts['invalid_detection'] += 1
            return
        if (mask is not None and mask.valid_rows == 3 and len(centers) == 3
                and max(abs(a-b) for a,b in zip(mask.centers, centers)) <= 35.
                and self.policy.observe(stamp, now, centers, path=self.fault != 'path')):
            self.detection_counts['accepted'] += 1
        else:
            self.detection_counts['unqualified_geometry'] += 1

    def arm(self, request, response):
        if self.arm_future is None and self.policy.can_arm(time.monotonic()) and self.guard_arm.service_is_ready():
            self.arm_future = self.guard_arm.call_async(Trigger.Request())
            response.success = True
            response.message = 'actuator arming requested'
        else:
            response.message = 'requires fresh qualified YOLO, held stop and actuator availability'
        return response

    def tick(self):
        now = time.monotonic()
        if self.arm_future is not None and self.arm_future.done():
            reply = self.arm_future.result()
            self.arm_future = None
            if reply.success and self.policy.arm(now):
                self.token = reply.message
        mode, output = self.policy.tick(now, commands=self.fault != 'command')
        if self.token is not None and (self.policy.guard.armed or mode == Mode.STOPPING):
            if self.fault != 'command':
                msg = TwistStamped()
                msg.header.frame_id = self.token
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(time.monotonic_ns(), 10**9)
                msg.twist.linear.x = output.speed
                msg.twist.angular.z = output.steer
                self.leased.publish(msg)
        elif not self.policy.guard.armed:
            self.token = None
        plan = self.policy.plan
        data = dict(wall_s=now, mode=mode.value, reason=output.reason, speed=output.speed,
                    steering=output.steer, fault=self.fault, source='YOLO' if self.policy.guard.armed else None,
                    plan_stamp_ns=plan.stamp if plan else None, arm_epoch=self.policy.guard.epoch,
                    observation_counts=dict(self.detection_counts))
        self.status.publish(String(data=json.dumps(data)))


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '99', 'http://127.0.0.1:11399'):
        raise SystemExit('Simulation ASSIST requires the isolated experimental Gazebo')
    rclpy.init()
    node = Assist()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

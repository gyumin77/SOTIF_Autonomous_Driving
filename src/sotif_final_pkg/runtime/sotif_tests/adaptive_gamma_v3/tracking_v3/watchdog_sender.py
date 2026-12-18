#!/usr/bin/env python3
"""Subclass original sender to zero /cmd_vel if the bridge stops publishing.

Uses original SendSignal mapping. This process replaces, not duplicates, the
original sender in the isolated comparison launch. Gazebo simulation only.
"""
import time
import rclpy
from geometry_msgs.msg import Twist
from simulation_pkg.simulation_sender_node import MotorControlNode


class WatchdogSender(MotorControlNode):
    def __init__(self):
        self.last_received = None
        self.last_stale_warning = 0.0
        super().__init__(sub_topic='/sotif/lane_tracking_v3/safe_motion_command',
                         pub_topic='/cmd_vel')
        self.watchdog_timeout_s = 0.3
        self.get_logger().info('Safe sender: original mapping + 0.3 s command watchdog')

    def data_callback(self, motor):
        self.last_received = time.monotonic()
        super().data_callback(motor)

    def send_cmd_vel(self):
        now = time.monotonic()
        if self.last_received is None or now-self.last_received > self.watchdog_timeout_s:
            self.velocity = Twist()
            if now-self.last_stale_warning > 5:
                self.get_logger().warning('Safe command stale: zero /cmd_vel')
                self.last_stale_warning = now
        super().send_cmd_vel()


def main():
    rclpy.init()
    node = WatchdogSender()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.velocity = Twist()
            node.publisher.publish(node.velocity)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

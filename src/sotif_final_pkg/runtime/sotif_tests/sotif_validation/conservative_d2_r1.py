"""Gazebo-only D2 R1, retaining the frame receipts and actuator lease of V2.1."""
import os

import rclpy

from d2_nominal_r1 import NominalRecovery
from conservative_assist_v21 import ReceiptAssist


class NominalReceiptAssist(ReceiptAssist):
    def __init__(self):
        super().__init__()
        self.policy = NominalRecovery()


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '99', 'http://127.0.0.1:11399'):
        raise SystemExit('D2 R1 requires the isolated Gazebo environment')
    rclpy.init()
    node = NominalReceiptAssist()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

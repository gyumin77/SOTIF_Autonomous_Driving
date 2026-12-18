"""Gazebo-only D1 V2.2, retaining the frame receipts and actuator lease of V2.1."""
import os

import rclpy

from assist_policy_v22 import ReserveAssist
from conservative_assist_v21 import ReceiptAssist


class ReserveReceiptAssist(ReceiptAssist):
    def __init__(self):
        super().__init__()
        self.policy = ReserveAssist()


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '99', 'http://127.0.0.1:11399'):
        raise SystemExit('D1 V2.2 requires the isolated Gazebo environment')
    rclpy.init()
    node = ReserveReceiptAssist()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

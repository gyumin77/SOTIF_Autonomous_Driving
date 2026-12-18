"""Production YOLO with a compact exact-frame receipt for Gazebo ASSIST."""
import os

from camera_perception_pkg.yolov8_node import Yolov8Node
import rclpy
from std_msgs.msg import Header

from input_integrity import image_metadata_valid

RECEIPT = '/sotif/assist_v2/yolo_frame_receipt'


class ReceiptedYolo(Yolov8Node):
    def __init__(self):
        super().__init__()
        self.receipts = self.create_publisher(Header, RECEIPT, 20)

    def image_cb(self, msg):
        if self.enable and image_metadata_valid(msg):
            # A matching DetectionArray is still required. Failed inference
            # or a dropped image produces no accepted lane observation.
            self.receipts.publish(msg.header)
            super().image_cb(msg)


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '99', 'http://127.0.0.1:11399'):
        raise SystemExit('Receipted YOLO is for the isolated Gazebo ASSIST tests')
    rclpy.init()
    node = ReceiptedYolo()
    node.trigger_configure()
    node.trigger_activate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

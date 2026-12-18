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
            self.receipts.publish(msg.header)
            super().image_cb(msg)

def main():
    if (__import__('os').environ.get('ROS_DOMAIN_ID'), __import__('os').environ.get('GAZEBO_MASTER_URI')) != ('96', 'http://127.0.0.1:11396'):
        raise SystemExit('Manual R7 YOLO requires domain 96 and port 11396')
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

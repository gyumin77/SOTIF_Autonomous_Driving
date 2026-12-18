#!/usr/bin/env python3
"""Run the uploaded original YOLO lifecycle with a strict manual-Gazebo scope."""
import os
import rclpy
from rclpy.lifecycle import TransitionCallbackReturn
from r7_original_yolo import Yolov8Node

def main():
    if (os.getenv('ROS_DOMAIN_ID'),os.getenv('GAZEBO_MASTER_URI')) != ('96','http://127.0.0.1:11396'):
        raise SystemExit('Manual Gazebo domain 96 and port 11396 required')
    rclpy.init()
    node = Yolov8Node()
    try:
        if node.trigger_configure() != TransitionCallbackReturn.SUCCESS:
            raise RuntimeError('YOLO configure failed')
        if node.trigger_activate() != TransitionCallbackReturn.SUCCESS:
            raise RuntimeError('YOLO activate failed')
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()

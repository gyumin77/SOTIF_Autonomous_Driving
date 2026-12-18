"""Pair exact-stamp compact image receipts with the production detections."""
from collections import OrderedDict
import os
import time

import rclpy
from std_msgs.msg import Header

from conservative_assist_v2 import Assist
from input_integrity import stamp_ns
from yolo_receipt_v21 import RECEIPT

PAIR_WAIT = .10


class ReceiptAssist(Assist):
    def __init__(self):
        super().__init__()
        self.destroy_subscription(self.camera_subscription)
        self.pending_frames = OrderedDict()
        self.create_subscription(Header, RECEIPT, self.receipt, 20)

    def receipt(self, header):
        stamp = stamp_ns(header)
        now = time.monotonic()
        if stamp not in self.frames:
            self.frames[stamp] = now
        while len(self.frames) > 18:
            self.frames.popitem(last=False)
        record = self.pending_frames.pop(stamp, None)
        if record is not None:
            if 0 <= now - record[0] <= PAIR_WAIT:
                super().detection(record[1])
            else:
                self.detection_counts['expired_exact_pair'] += 1

    def detection(self, msg):
        if self.fault == 'perception':
            super().detection(msg)
            return
        stamp = stamp_ns(msg.header)
        now = time.monotonic()
        while self.pending_frames and now - next(iter(self.pending_frames.values()))[0] > PAIR_WAIT:
            self.pending_frames.popitem(last=False)
            self.detection_counts['expired_exact_pair'] += 1
        if stamp in self.frames:
            super().detection(msg)
        elif stamp > 0 and stamp not in self.pending_frames:
            self.pending_frames[stamp] = (now, msg)

    def clock(self, msg):
        previous = self.clock_ns
        super().clock(msg)
        if previous is not None and self.clock_ns < previous:
            self.pending_frames.clear()


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '99', 'http://127.0.0.1:11399'):
        raise SystemExit('Receipted ASSIST requires the isolated experimental Gazebo')
    rclpy.init()
    node = ReceiptAssist()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

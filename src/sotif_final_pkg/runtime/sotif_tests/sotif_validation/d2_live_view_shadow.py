"""Diagnostic-only alternate YOLO views, aligned to the live primary frame receipt."""
import argparse
from collections import deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from interfaces_pkg.msg import DetectionArray
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Header
import torch
from ultralytics import YOLO

from benchmark_d2_parallel_views import work, ALTERNATE_AGE_S
from conservative_assist_v2 import IMAGE
from d2_yolo_input_diagnostic import ROOT
from input_integrity import image_metadata_valid, stamp_ns
from yolo_receipt_v21 import RECEIPT


class ViewShadow(Node):
    def __init__(self, file):
        super().__init__('sotif_d2_view_shadow')
        self.file = file
        self.camera = OrderedDict()
        self.pending = {}
        self.busy = {}
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.models = {mode:YOLO(str(ROOT/'best.pt')) for mode in ('crop','dim')}
        self.bridge = CvBridge()
        self.clock = None
        self.clock_samples = deque(maxlen=100)
        self.create_subscription(Image, IMAGE, self.image, qos_profile_sensor_data)
        self.create_subscription(Header, RECEIPT, self.primary_receipt, 20)
        self.create_subscription(DetectionArray, '/detections', self.detection, 5)
        self.create_subscription(Clock, '/clock', self.sim_time, qos_profile_sensor_data)
        self.create_timer(.015, self.tick)

    def sim_time(self, msg):
        now = msg.clock.sec*1_000_000_000+msg.clock.nanosec
        if self.clock is not None and now < self.clock:
            self.camera.clear()
            self.pending.clear()
            self.clock_samples.clear()
        self.clock = now
        self.clock_samples.append((time.monotonic(), now))

    def image(self, message):
        if not image_metadata_valid(message):
            return
        stamp = stamp_ns(message.header)
        self.camera.setdefault(stamp,(time.monotonic(),message))
        if len(self.camera)>8:
            self.camera.popitem(last=False)
        if stamp in self.pending:
            self.start(stamp)

    def primary_receipt(self, header):
        stamp=stamp_ns(header)
        if stamp <= 0 or stamp in self.pending:
            return
        self.pending[stamp]=dict(receipt=time.monotonic(), futures={}, started=False, primary=None)
        self.start(stamp)

    def start(self, stamp):
        job = self.pending[stamp]
        if job['started'] or stamp not in self.camera:
            return
        job['started'] = True
        received,msg = self.camera[stamp]
        job['camera_at'] = received
        if time.monotonic()-received > ALTERNATE_AGE_S:
            return
        available=[mode for mode in self.models if mode not in self.busy or self.busy[mode].done()]
        if not available:
            return
        image = self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
        for mode in available:
            future=self.pool.submit(work,self.models[mode],mode,image)
            job['futures'][mode]=self.busy[mode]=future

    def detection(self, message):
        stamp=stamp_ns(message.header)
        if stamp in self.pending:
            # Presence is independent of the camera-only auxiliary outputs.
            self.pending[stamp]['primary']=any(row.class_name=='lane2' and len(row.mask.data)>=3
                                               for row in message.detections)
            self.pending[stamp]['primary_at']=time.monotonic()

    def tick(self):
        now=time.monotonic()
        for stamp,job in list(self.pending.items()):
            if now-job['receipt']<.42:
                continue
            self.pending.pop(stamp)
            capture=job.get('camera_at')
            alternate={}
            for mode,future in job['futures'].items():
                if not future.done():
                    continue
                if error := future.exception():
                    alternate[mode]=dict(error=str(error))
                    continue
                finished,centers=future.result()
                accepted_wall = max(finished,job.get('primary_at',float('inf')))
                age = accepted_wall-capture
                at_selection = next((clk for at,clk in reversed(self.clock_samples) if at<=accepted_wall),None)
                source_age = (at_selection-stamp)*1e-9 if at_selection is not None else None
                alternate[mode]=dict(centers=centers, finished_ms=(finished-capture)*1000.,
                    available_ms=age*1000. if age!=float('inf') else None,
                    source_age_ms=source_age*1000. if source_age is not None else None,
                    role_ready=(job['primary'] is False and centers is not None and 0<=age<=ALTERNATE_AGE_S
                                and source_age is not None and 0<=source_age<=ALTERNATE_AGE_S))
            self.file.write(json.dumps(dict(stamp_ns=stamp,paired_camera=capture is not None,
                              original_target_present=job['primary'],alternate=alternate))+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if (os.environ.get('ROS_DOMAIN_ID'),os.environ.get('GAZEBO_MASTER_URI')) != ('99','http://127.0.0.1:11399'):
        raise SystemExit('Requires the isolated Gazebo environment')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rclpy.init()
    with args.output.open('x',buffering=1) as file:
        node=ViewShadow(file)
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.pool.shutdown()
            node.destroy_node()
            rclpy.try_shutdown()

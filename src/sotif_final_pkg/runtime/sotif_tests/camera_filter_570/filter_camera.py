#!/usr/bin/env python3
"""SOTIF camera-only filter for ROS 2 Humble.

Original /camera/image_raw (RELIABLE, 30 Hz) --> optional image effects -->
/sotif/camera/image_raw (RELIABLE, KEEP_LAST=1). No YOLO, no controller,
no 200 ms *held-detection* gate. Frame capture timestamps are preserved.

This is a simulation filter; original camera and vehicle are left untouched.
"""
from __future__ import annotations

import argparse
from array import array
import csv
from pathlib import Path
import time

from effects_fast_v3 import (
    brightness_lut, brightness_only, brightness_only_bytes,
    apply_environment_fast, extract_rgb_fast,
)


def find_case(case_id: str, csv_path: Path) -> dict:
    with csv_path.open('r', encoding='utf-8', newline='') as fd:
        rows = [r for r in csv.DictReader(fd) if r['case_id'] == case_id]
    if len(rows) != 1:
        raise ValueError(f'Expected one entry for {case_id}, found {len(rows)}')
    row = rows[0]
    if row['shadow_side'] != 'none':
        raise ValueError('This final pipeline intentionally excludes shadow-mask cases')
    row['brightness_pct'] = int(row['brightness_pct'])
    row['glare_alpha'] = float(row['glare_alpha'])
    row['occlusion_pct'] = None
    row['contrast_retention_pct'] = None
    return row


def transform_payload(source, case, lut=None, *, bypass=False):
    """Return byte-identical output to prior validated V4/V5 pixel effects.

    'bypass' intentionally avoids new payload serialization / transforms.
    Non-bypass strips row padding, keeps RGB8/BGR8 encoding and frame stamp.
    No expensive Python per-pixel loops or ROS Image -> cv_bridge conversion.
    """
    if bypass:
        return source.data
    if lut is not None:
        return brightness_only_bytes(source, lut)
    image = extract_rgb_fast(source)
    result = apply_environment_fast(image, case)
    if source.encoding == 'bgr8':
        return result[:, :, ::-1].tobytes()
    return result.tobytes()


def build_image(source, payload):
    from sensor_msgs.msg import Image
    dest = Image()
    dest.header = source.header
    dest.height = source.height
    dest.width = source.width
    dest.encoding = source.encoding
    dest.is_bigendian = source.is_bigendian
    dest.step = 3 * int(source.width)
    # ROS Humble uint8[] serialization: array('B') avoids a slow element-by-element
    # bytes -> Python integer sequence conversion (~65 ms in V3).
    dest.data = array('B', payload)
    return dest


def stamp_ns(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--cases', type=Path, default=Path(__file__).with_name('cases_570.csv'))
    parser.add_argument('--bypass', action='store_true', help='Forward Image unmodified for A/B testing')
    args = parser.parse_args()
    case = find_case(args.case_id, args.cases)

    # Import ROS only after the CLI is parsed, so offline tests do not need ROS.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, HistoryPolicy, DurabilityPolicy, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header

    qos_image = QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )
    qos_header = QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=5,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )

    class FilterNode(Node):
        def __init__(self):
            super().__init__('sotif_filter_only')
            self.publisher = self.create_publisher(Image, '/sotif/camera/image_raw', qos_image)
            self.small_header = self.create_publisher(Header, '/sotif/camera/frame_header', qos_header)
            self.sub = self.create_subscription(Image, '/camera/image_raw', self.on_image, qos_image)
            self.lut = brightness_lut(str(case['brightness_pct'])) if (not args.bypass and brightness_only(case)) else None
            self.count_in = self.count_out = self.count_bad = 0
            self.time_sum_ms = self.time_max_ms = 0.0
            self.last_input_wall_ns = None
            self.last_header_ns = None
            self.input_gap_wall = 0
            self.input_gap_sim = 0
            self.window_start = time.monotonic()
            self.window_rx = self.window_tx = 0
            self.warn_count = 0
            self.timer = self.create_timer(5.0, self.report)
            self.get_logger().info(
                f'FILTER_ONLY START case={case["case_id"]} brightness={case["brightness_pct"]}% '
                f'color={case["color"]} glare={case["glare_row"]}/{case["glare_side"]}/{case["glare_alpha"]} '
                'input=/camera/image_raw RELIABLE depth1 -> /sotif/camera/image_raw RELIABLE depth1 '
                f'bypass={args.bypass}')

        def on_image(self, message):
            started = time.monotonic_ns()
            self.count_in += 1
            self.window_rx += 1
            sn = stamp_ns(message)
            if self.last_header_ns is not None and sn > self.last_header_ns:
                if (sn - self.last_header_ns) > 200_000_000:
                    self.input_gap_sim += 1
            if self.last_input_wall_ns is not None and started - self.last_input_wall_ns > 200_000_000:
                self.input_gap_wall += 1
            self.last_header_ns = sn
            self.last_input_wall_ns = started
            try:
                if args.bypass:
                    self.publisher.publish(message)
                else:
                    payload = transform_payload(message, case, self.lut)
                    self.publisher.publish(build_image(message, payload))
                # The runner tracks fps via small headers; it never subscribes
                # to a duplicate 640x480x3 image payload.
                self.small_header.publish(message.header)
                self.count_out += 1
                self.window_tx += 1
            except (ValueError, RuntimeError, TypeError) as ex:
                self.count_bad += 1
                if self.warn_count < 5:
                    self.get_logger().error(f'FILTER_REJECT {type(ex).__name__}: {ex}')
                    self.warn_count += 1
            finally:
                elapsed_ms = (time.monotonic_ns() - started) / 1e6
                self.time_sum_ms += elapsed_ms
                self.time_max_ms = max(self.time_max_ms, elapsed_ms)

        def report(self):
            now = time.monotonic()
            elapsed = max(0.001, now - self.window_start)
            self.get_logger().info(
                f'FILTER_FPS input={self.window_rx/elapsed:.2f} output={self.window_tx/elapsed:.2f} '
                f'input_total={self.count_in} output_total={self.count_out} rejected={self.count_bad} '
                f'avg_callback_ms={self.time_sum_ms/max(self.count_in,1):.2f} '
                f'max_callback_ms={self.time_max_ms:.2f} '
                f'upstream_wall_gaps_gt200ms={self.input_gap_wall} '
                f'upstream_stamp_gaps_gt200ms={self.input_gap_sim}')
            self.window_rx = self.window_tx = 0
            self.window_start = now

    rclpy.init()
    node = None
    try:
        node = FilterNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.report()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

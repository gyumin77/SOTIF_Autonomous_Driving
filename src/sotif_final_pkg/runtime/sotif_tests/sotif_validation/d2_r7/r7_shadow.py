"""Camera-only R7 shadow evaluation. No actuator publisher."""

import os
import sys
import json
import time
import argparse

from pathlib import Path
from collections import OrderedDict

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from interfaces_pkg.msg import DetectionArray
from cv_bridge import CvBridge

import r7_core as core

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)

from d2_nominal_r1 import production_steering

CAMERA = "/sotif/adaptive_gamma/enhanced_image_raw"

HORIZON = 800000000
MAX_GAP = 100000000
CACHE_AGE = 2000000000
ANCHOR_INTERVAL = 1200000000


def stamp_ns(msg):
    return (
        msg.header.stamp.sec * 10**9
        + msg.header.stamp.nanosec
    )


class Track:

    def __init__(self, stamp, path, image):

        self.anchor = stamp
        self.last = stamp
        self.path = path.copy()
        self.previous = image
        self.T = np.eye(3)
        self.active = True

    def reject(self, stamp, reason):

        self.active = False

        return {
            "event": "REJECT",
            "anchor": self.anchor,
            "stamp": stamp,
            "age_s": (stamp-self.anchor)/1e9,
            "reason": reason
        }

    def step(self, stamp, image):

        started = time.perf_counter()

        if not self.active or stamp <= self.last:
            return None

        if stamp-self.anchor > HORIZON:
            return self.reject(stamp, "HORIZON_END")

        if stamp-self.last > MAX_GAP:
            return self.reject(stamp, "FRAME_GAP")

        step = core.estimate(self.previous, image)

        if step is None:
            return self.reject(stamp, "MOTION_REJECTED")

        T = step @ self.T

        if abs(T[2,2]) < 1e-9:
            return self.reject(stamp, "INVALID_MATRIX")

        T /= T[2,2]

        h = np.column_stack([
            self.path,
            np.ones(len(self.path))
        ]) @ T.T

        if np.any(np.abs(h[:,2]) < 1e-9):
            return self.reject(stamp, "INVALID_PROJECTION")

        moved = h[:,:2] / h[:,2,None]

        if not np.all(np.isfinite(moved)):
            return self.reject(stamp, "NONFINITE_PATH")

        targets = core.targets(moved)

        if targets is None:
            return self.reject(stamp, "TARGETS_INVALID")

        original = np.interp(
            [320,380,440],
            moved[:,1],
            self.path[:,1]
        )

        self.T = T
        self.previous = image
        self.last = stamp

        return {
            "event": "PREDICTION",
            "anchor": self.anchor,
            "stamp": stamp,
            "age_s": (stamp-self.anchor)/1e9,
            "targets": targets.tolist(),
            "original_rows": original.tolist(),
            "upper_used": bool(np.any(original < 300)),
            "steering": float(
                production_steering(tuple(targets))
            ),
            "compute_ms": (
                time.perf_counter()-started
            )*1000
        }


class Shadow(Node):

    def __init__(self, log):

        super().__init__("r7_lane_shadow")

        self.bridge = CvBridge()
        self.frames = OrderedDict()
        self.pending = {}
        self.track = None
        self.last_anchor = None
        self.log = log

        self.create_subscription(
            Image,
            CAMERA,
            self.on_image,
            qos_profile_sensor_data
        )

        self.create_subscription(
            DetectionArray,
            "/detections",
            self.on_detection,
            5
        )

    def emit(self, data):

        if data is None:
            return

        data["wall_s"] = time.monotonic()

        if self.frames:
            data["latest_image_stamp"] = next(
                reversed(self.frames)
            )

        self.log.write(json.dumps(data)+"\n")
        self.log.flush()

    def advance(self, stamp, image):

        if self.track is not None:
            self.emit(self.track.step(stamp, image))

    def try_anchor(self):

        if not self.frames:
            return

        latest = next(reversed(self.frames))

        for stamp in sorted(list(self.pending)):

            if stamp > latest:
                continue

            path = self.pending.pop(stamp)

            if (
                self.last_anchor is not None
                and stamp-self.last_anchor < ANCHOR_INTERVAL
            ):
                continue

            if stamp not in self.frames:
                self.emit({
                    "event": "ANCHOR_MISSING",
                    "stamp": stamp
                })
                continue

            if latest-stamp >= HORIZON:
                self.emit({
                    "event": "ANCHOR_TOO_OLD",
                    "stamp": stamp
                })
                continue

            self.track = Track(
                stamp, path, self.frames[stamp]
            )

            self.last_anchor = stamp

            self.emit({
                "event": "ANCHOR",
                "stamp": stamp,
                "points": len(path),
                "upper_points": int(
                    np.sum(path[:,1]<300)
                ),
                "receipt_lag_ms": (latest-stamp)/1e6,
                "targets": core.targets(path).tolist()
            })

            # Catch up from the actual YOLO source image.
            for s,image in self.frames.items():
                if s > stamp:
                    self.advance(s,image)

                if not self.track.active:
                    break

    def on_image(self, msg):

        stamp = stamp_ns(msg)

        if self.frames:

            previous = next(reversed(self.frames))

            if stamp < previous-500000000:

                self.frames.clear()
                self.pending.clear()
                self.track = None
                self.last_anchor = None

                self.emit({"event": "CLOCK_RESET"})

            elif stamp <= previous:
                return

        bgr = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding="bgr8"
        )

        if bgr.shape[:2] != (480,640):
            self.emit({
                "event": "IMAGE_SIZE_REJECT",
                "stamp": stamp
            })
            self.track = None
            self.frames.clear()
            self.pending.clear()
            return

        bev = cv2.warpPerspective(
            bgr, core.H, (640,480)
        )

        image = core.gray(bev)

        self.frames[stamp] = image

        while self.frames:

            oldest = next(iter(self.frames))

            if stamp-oldest <= CACHE_AGE:
                break

            self.frames.popitem(last=False)

        self.advance(stamp,image)
        self.try_anchor()

    def on_detection(self, msg):

        stamp = stamp_ns(msg)

        if (
            self.last_anchor is not None
            and stamp-self.last_anchor < ANCHOR_INTERVAL
        ):
            return

        path = core.lane_path(msg)

        if path is None or not core.anchor_support(path):
            return

        self.pending[stamp] = path

        while len(self.pending)>10:
            del self.pending[min(self.pending)]

        self.try_anchor()


def smoke_test():

    source = Path(__file__).with_name(
        "moving_test_v6.py"
    )

    code = source.read_text()

    prefix = code.split(
        "for number,start in enumerate(STARTS,1):"
    )[0]

    ns = {
        "__file__": str(source),
        "__name__": "r7_smoke"
    }

    exec(compile(prefix,str(source),"exec"),ns)

    anchor = 70634000000

    frames = ns["frames"]
    path = ns["detections"][anchor]

    track = Track(
        anchor,path,core.gray(frames[anchor])
    )

    valid = 1
    upper = 0
    compute = []

    for stamp in sorted(frames):

        if not anchor < stamp <= anchor+HORIZON:
            continue

        result = track.step(
            stamp,core.gray(frames[stamp])
        )

        if result is None:
            continue

        if result["event"] == "REJECT":
            print(result)
            break

        valid += 1
        upper += result["upper_used"]
        compute.append(result["compute_ms"])

    print("\n===== R7 SHADOW SMOKE TEST =====")
    print("Valid frames:",valid)
    print("Upper ROI used:",upper)

    if compute:
        print("Compute mean ms:",np.mean(compute))
        print("Compute P95 ms:",np.percentile(compute,95))
        print("Compute max ms:",max(compute))

    print(
        "Replay check:",
        "PASS" if (valid,upper)==(25,2)
        else "CHECK"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",action="store_true"
    )

    parser.add_argument(
        "--log",type=Path
    )

    args = parser.parse_args()

    if args.smoke:
        smoke_test()
        return

    if args.log is None:
        parser.error("--log required")

    if (
        os.environ.get("ROS_DOMAIN_ID"),
        os.environ.get("GAZEBO_MASTER_URI")
    ) != ("99","http://127.0.0.1:11399"):

        raise SystemExit(
            "Isolated Gazebo environment required"
        )

    args.log.parent.mkdir(
        parents=True,exist_ok=True
    )

    rclpy.init(args=[])

    with args.log.open("x") as log:

        node = Shadow(log)

        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

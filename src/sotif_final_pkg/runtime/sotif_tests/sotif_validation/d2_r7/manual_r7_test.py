import os
import sys
import time
import signal
import subprocess

from pathlib import Path
from datetime import datetime

import rclpy
from rclpy.signals import SignalHandlerOptions

import r7_shadow as r7

ROOT = Path(__file__).resolve().parents[3]

BASELINE = ROOT / "sotif_tests/manual_driving/drive.sh"

OUT = (
    ROOT / "validation_results/sotif_d2_r7_manual"
    / ("manual_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
)

OUT.mkdir(parents=True, exist_ok=False)

running = True
driver = None
probe = None
shadow = None


def stop_handler(signum, frame):
    global running
    running = False


signal.signal(signal.SIGINT, stop_handler)
signal.signal(signal.SIGTERM, stop_handler)


def discover_detector(node):

    found = set()

    for topic, types in node.get_topic_names_and_types():

        if "interfaces_pkg/msg/DetectionArray" not in types:
            continue

        for publisher in node.get_publishers_info_by_topic(topic):

            try:
                subscriptions = (
                    node.get_subscriber_names_and_types_by_node(
                        publisher.node_name,
                        publisher.node_namespace
                    )
                )
            except Exception:
                continue

            for image_topic, image_types in subscriptions:

                if "sensor_msgs/msg/Image" in image_types:

                    found.add((topic, image_topic))

    return sorted(found)


try:

    if (
        os.environ.get("ROS_DOMAIN_ID"),
        os.environ.get("GAZEBO_MASTER_URI")
    ) != ("96", "http://127.0.0.1:11396"):

        raise RuntimeError("Incorrect simulator environment")

    if not BASELINE.is_file():
        raise RuntimeError("Baseline launcher not found")

    rclpy.init(
        args=[],
        signal_handler_options=SignalHandlerOptions.NO
    )

    probe = rclpy.create_node("r7_manual_preflight")

    for _ in range(15):
        rclpy.spin_once(probe, timeout_sec=0.1)

    if probe.get_publishers_info_by_topic("/cmd_vel"):
        raise RuntimeError(
            "Existing /cmd_vel publisher detected. "
            "Stop the previous driving session first."
        )

    if not probe.get_publishers_info_by_topic("/camera/image_raw"):
        raise RuntimeError("Gazebo front camera not available")

    print("\n===== START BASELINE DRIVING =====", flush=True)

    driver = subprocess.Popen(
        ["bash", str(BASELINE)],
        cwd=ROOT,
        start_new_session=True
    )

    print("Waiting for YOLO interfaces...", flush=True)

    deadline = time.monotonic() + 45

    selected = None

    while running and time.monotonic() < deadline:

        if driver.poll() is not None:
            raise RuntimeError("Baseline launcher exited")

        rclpy.spin_once(probe, timeout_sec=0.1)

        candidates = discover_detector(probe)

        if len(candidates) == 1:
            selected = candidates[0]
            break

    if not running:
        raise KeyboardInterrupt

    if selected is None:

        print("Detected interfaces:", candidates)
        print("Available topics:", probe.get_topic_names_and_types())

        raise RuntimeError(
            "No unique public YOLO detection/image interface"
        )

    detection_topic, camera_topic = selected

    print("\n===== R7 LIVE TEST =====")
    print("Camera:", camera_topic)
    print("Detection:", detection_topic)
    print("Tracking horizon: 0.8 seconds")
    print("Mode: SHADOW")
    print("Output:", OUT, flush=True)

    r7.CAMERA = camera_topic

    class ManualShadow(r7.Shadow):

        def create_subscription(self, msg_type, topic, *args, **kwargs):

            if topic == "/detections":
                topic = detection_topic

            return super().create_subscription(
                msg_type, topic, *args, **kwargs
            )

        def emit(self, data):

            super().emit(data)

            if data is None:
                return

            event = data.get("event")

            if event == "ANCHOR":

                print(
                    "[R7] PATH SAVED",
                    "points=", data["points"],
                    "upper=", data["upper_points"],
                    flush=True
                )

            elif event == "PREDICTION":

                print(
                    "[R7]",
                    f"age={data['age_s']:.3f}s",
                    f"steering={data['steering']:.4f}",
                    f"upper={data['upper_used']}",
                    f"compute={data['compute_ms']:.1f}ms",
                    flush=True
                )

            elif event == "REJECT":

                print(
                    "[R7] TRACK END:",
                    data["reason"],
                    flush=True
                )

    probe.destroy_node()
    probe = None

    with (OUT / "r7_shadow.jsonl").open("x") as log:

        shadow = ManualShadow(log)

        while running:

            if driver.poll() is not None:
                print("Baseline driving exited")
                break

            rclpy.spin_once(shadow, timeout_sec=0.1)

        shadow.destroy_node()
        shadow = None

except KeyboardInterrupt:
    pass

finally:

    print("\n===== STOPPING DRIVING =====", flush=True)

    if driver is not None and driver.poll() is None:

        os.killpg(driver.pid, signal.SIGINT)

        try:
            driver.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(
                "Baseline shutdown not confirmed. "
                "Check the vehicle and launcher processes."
            )

    if shadow is not None:
        shadow.destroy_node()

    if probe is not None:
        probe.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()

    print("R7 log:", OUT / "r7_shadow.jsonl")
    print("Gazebo was not terminated.")

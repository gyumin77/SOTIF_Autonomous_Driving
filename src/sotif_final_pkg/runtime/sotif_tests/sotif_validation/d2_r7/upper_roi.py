import cv2
import numpy as np
import rosbag2_py
import yaml

from pathlib import Path
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

BAG = Path(
    "validation_results/sotif_recovery_20261208/"
    "d2_r1_geometry_capture/input_bag"
)

FAIL_STAMP = 70767000000
TARGET = "lane2"

OUT = Path("validation_results/sotif_d2_r7_manual")
OUT.mkdir(parents=True, exist_ok=True)

metadata = yaml.safe_load(
    (BAG / "metadata.yaml").read_text()
)

storage_id = metadata[
    "rosbag2_bagfile_information"
]["storage_identifier"]

reader = rosbag2_py.SequentialReader()

reader.open(
    rosbag2_py.StorageOptions(
        uri=str(BAG),
        storage_id=storage_id
    ),
    rosbag2_py.ConverterOptions("", "")
)

topics = {
    t.name: t.type
    for t in reader.get_all_topics_and_types()
}

detection_topics = [
    name for name, typ in topics.items()
    if typ.endswith("/DetectionArray")
]

print("Detection topics:", detection_topics)

if len(detection_topics) != 1:
    raise RuntimeError("Check detection topics")

topic = detection_topics[0]
msg_type = get_message(topics[topic])

reader.set_filter(
    rosbag2_py.StorageFilter(topics=[topic])
)

last_msg = None
last_stamp = -1

while reader.has_next():

    name, data, timestamp = reader.read_next()
    msg = deserialize_message(data, msg_type)

    stamp = (
        msg.header.stamp.sec * 10**9
        + msg.header.stamp.nanosec
    )

    if not last_stamp < stamp < FAIL_STAMP:
        continue

    candidates = [
        d for d in msg.detections
        if d.class_name == TARGET and len(d.mask.data) >= 3
    ]

    if candidates:
        last_msg = msg
        last_stamp = stamp

if last_msg is None:
    raise RuntimeError("No preceding lane2 mask")

mask = np.zeros((480, 640), np.uint8)

for d in last_msg.detections:

    if d.class_name != TARGET:
        continue

    if len(d.mask.data) < 3:
        continue

    if (d.mask.width, d.mask.height) != (640, 480):
        raise RuntimeError("Unexpected mask resolution")

    points = np.array(
        [[int(p.x), int(p.y)] for p in d.mask.data],
        dtype=np.int32
    )

    cv2.polylines(mask, [points], True, 255, 1)

src = np.float32([
    [238, 260], [415, 260],
    [575, 475], [92, 475]
])

dst = np.float32([
    [192, 0], [448, 0],
    [448, 480], [192, 480]
])

H = cv2.getPerspectiveTransform(src, dst)

bev = cv2.warpPerspective(
    mask, H, (640, 480),
    flags=cv2.INTER_NEAREST
)

display = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR)

upper_rows = [40, 80, 120, 160, 200, 240, 280]
lower_rows = [320, 380, 440]

upper_points = []
lower_points = []

for y in upper_rows + lower_rows:

    color = (0, 255, 255) if y < 300 else (0, 255, 0)

    xs = np.flatnonzero(bev[y] > 0)

    groups = np.split(
        xs,
        np.where(np.diff(xs) > 1)[0] + 1
    )

    edges = [
        float(np.mean(g))
        for g in groups if len(g)
    ]

    if len(edges) != 2:
        print(f"y={y}: REJECTED, edges={len(edges)}")
        continue

    left, right = edges
    center = round((left + right) / 2)

    cv2.line(
        display, (int(left), y),
        (int(right), y), color, 1
    )

    cv2.circle(display, (center, y), 5, color, -1)

    point = (center, y)

    if y < 300:
        upper_points.append(point)
    else:
        lower_points.append(point)

    print(f"y={y}: center={center}, width={right-left:.1f}")

cv2.line(display, (0, 300), (639, 300),
         (0, 0, 255), 2)

cv2.imwrite(str(OUT / "last_detected_bev.png"), bev)
cv2.imwrite(str(OUT / "upper_roi_centers.png"), display)

print("\nLast detection stamp:", last_stamp)
print("Time before failure:", (FAIL_STAMP-last_stamp)/1e9)
print("Upper points:", upper_points)
print("Lower points:", lower_points)
print("Upper observations:", len(upper_points), "/ 7")

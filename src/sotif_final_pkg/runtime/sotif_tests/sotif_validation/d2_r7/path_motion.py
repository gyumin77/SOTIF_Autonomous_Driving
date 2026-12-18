import cv2
import numpy as np
import rosbag2_py

from pathlib import Path
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.serialization import deserialize_message

BAG = Path(
    "validation_results/sotif_recovery_20261208/"
    "d2_r1_geometry_capture/input_bag"
)

OUT = Path("validation_results/sotif_d2_r7_manual")

TOPIC = "/sotif/adaptive_gamma/enhanced_image_raw"

saved = np.load(OUT / "stored_lane_path.npz")

path = saved["centers"].astype(np.float32)
anchor_stamp = int(saved["stamp_ns"])

src = np.float32([
    [238, 260], [415, 260],
    [575, 475], [92, 475]
])

dst = np.float32([
    [192, 0], [448, 0],
    [448, 480], [192, 480]
])

H = cv2.getPerspectiveTransform(src, dst)

reader = rosbag2_py.SequentialReader()

reader.open(
    rosbag2_py.StorageOptions(
        uri=str(BAG), storage_id="sqlite3"
    ),
    rosbag2_py.ConverterOptions("", "")
)

reader.set_filter(
    rosbag2_py.StorageFilter(topics=[TOPIC])
)

bridge = CvBridge()
frames = {}

while reader.has_next():

    _, raw, _ = reader.read_next()
    msg = deserialize_message(raw, Image)

    stamp = (
        msg.header.stamp.sec * 10**9
        + msg.header.stamp.nanosec
    )

    dt = (stamp - anchor_stamp) / 1e9

    if dt < 0:
        continue

    if dt > 0.85:
        break

    img = bridge.imgmsg_to_cv2(
        msg, desired_encoding="bgr8"
    )

    if img.shape[:2] != (480, 640):
        raise RuntimeError("Invalid image resolution")

    frames[stamp] = cv2.warpPerspective(
        img, H, (640, 480)
    )

if anchor_stamp not in frames:
    raise RuntimeError("Exact anchor image not found")

anchor = frames[anchor_stamp]

gray0 = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)

# Restrict motion tracking to the calibrated road region.
valid = np.zeros((480, 640), np.uint8)

cv2.fillConvexPoly(
    valid, src.astype(np.int32), 255
)

valid = cv2.warpPerspective(
    valid, H, (640, 480),
    flags=cv2.INTER_NEAREST
)

valid = cv2.erode(
    valid, np.ones((9, 9), np.uint8)
)

valid[:20] = 0
valid[440:] = 0

p0 = cv2.goodFeaturesToTrack(
    gray0,
    maxCorners=400,
    qualityLevel=0.005,
    minDistance=5,
    mask=valid
)

if p0 is None or len(p0) < 12:
    raise RuntimeError("Insufficient motion features")

print("Anchor stamp:", anchor_stamp)
print("Stored path points:", len(path))
print("Motion features:", len(p0))
print("Captured frames:", len(frames))

panels = []

for requested in [0, 0.133, 0.2, 0.4, 0.6, 0.8]:

    stamp = min(
        frames,
        key=lambda s: abs(
            (s-anchor_stamp)/1e9-requested
        )
    )

    dt = (stamp-anchor_stamp)/1e9

    if abs(dt-requested) > 0.05:
        print("Unavailable time:", requested)
        continue

    frame = frames[stamp]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    display = frame.copy()

    if stamp == anchor_stamp:
        M = np.array([
            [1., 0., 0.],
            [0., 1., 0.]
        ])

    else:
        p1, status1, _ = cv2.calcOpticalFlowPyrLK(
            gray0, gray, p0, None,
            winSize=(31, 31),
            maxLevel=3
        )

        if p1 is None:
            print(f"t={dt:.3f}: NO FLOW")
            continue

        back, status2, _ = cv2.calcOpticalFlowPyrLK(
            gray, gray0, p1, None,
            winSize=(31, 31),
            maxLevel=3
        )

        if back is None:
            continue

        fb = np.linalg.norm(
            (back-p0).reshape(-1, 2), axis=1
        )

        good = (
            (status1.ravel() == 1)
            & (status2.ravel() == 1)
            & (fb < 1.5)
        )

        a = p0.reshape(-1, 2)[good]
        b = p1.reshape(-1, 2)[good]

        if len(a) < 12:
            print(f"t={dt:.3f}: TOO FEW MATCHES")
            continue

        M, inliers = cv2.estimateAffinePartial2D(
            a, b,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5
        )

        if M is None or inliers is None:
            continue

        keep = inliers.ravel().astype(bool)
        ratio = float(np.mean(keep))

        if keep.sum() < 12 or ratio < 0.6:
            print(f"t={dt:.3f}: UNRELIABLE MOTION")
            continue

        if np.ptp(a[keep, 1]) < 100:
            print(f"t={dt:.3f}: LIMITED COVERAGE")
            continue

        angle = np.degrees(
            np.arctan2(M[1, 0], M[0, 0])
        )

        print(
            f"t={dt:.3f}s "
            f"dx={M[0,2]:.2f} "
            f"dy={M[1,2]:.2f} "
            f"rotation={angle:.2f}deg "
            f"inliers={keep.sum()} "
            f"ratio={ratio:.2f}"
        )

    moved = cv2.transform(
        path.reshape(1, -1, 2), M
    )[0]

    for old, new in zip(path, moved):

        color = (
            (0, 255, 255)
            if old[1] < 300
            else (0, 255, 0)
        )

        x, y = np.round(new).astype(int)

        if 0 <= x < 640 and 0 <= y < 480:
            cv2.circle(display, (x, y), 3, color, -1)

    targets = []

    if np.all(np.diff(moved[:, 1]) > 0):

        for y in [320, 380, 440]:

            if not moved[0, 1] <= y <= moved[-1, 1]:
                continue

            x = float(np.interp(
                y, moved[:, 1], moved[:, 0]
            ))

            if not 0 <= x < 640:
                continue

            original_y = float(np.interp(
                y, moved[:, 1], path[:, 1]
            ))

            targets.append(
                (round(x, 1), y, round(original_y, 1))
            )

            cv2.circle(
                display, (round(x), y),
                7, (255, 255, 0), -1
            )

    cv2.line(
        display, (0, 300), (639, 300),
        (0, 0, 255), 2
    )

    cv2.putText(
        display, f"Time: {dt:.3f}s",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    print("Targets (x, y, original_y):", targets)

    cv2.imwrite(
        str(OUT / f"motion_{requested:.3f}.png"),
        display
    )

    panels.append(
        cv2.resize(display, (320, 240))
    )

if panels:

    while len(panels) % 3:
        panels.append(np.zeros_like(panels[0]))

    result = np.vstack([
        np.hstack(panels[i:i+3])
        for i in range(0, len(panels), 3)
    ])

    cv2.imwrite(
        str(OUT / "path_motion.png"), result
    )

    print("Diagnostic images saved")

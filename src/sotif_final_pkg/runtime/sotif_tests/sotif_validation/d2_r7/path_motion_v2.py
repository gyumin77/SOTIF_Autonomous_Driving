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


valid = np.zeros((480, 640), np.uint8)

cv2.fillConvexPoly(valid, src.astype(np.int32), 255)

valid = cv2.warpPerspective(
    valid, H, (640, 480),
    flags=cv2.INTER_NEAREST
)

valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
valid[:20] = 0
valid[440:] = 0

def gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)

stamps = sorted(frames)
previous = gray(frames[anchor_stamp])
previous_stamp = anchor_stamp
transform = np.eye(3)

panels = []
success = 0
failed = 0

for stamp in stamps:

    dt = (stamp-anchor_stamp)/1e9
    current = gray(frames[stamp])
    display = frames[stamp].copy()

    if stamp != anchor_stamp:

        if (stamp-previous_stamp)/1e9 > 0.1:
            print("FAIL: Frame gap")
            failed += 1
            break

        p0 = cv2.goodFeaturesToTrack(
            previous,
            maxCorners=400,
            qualityLevel=0.01,
            minDistance=5,
            mask=valid
        )

        if p0 is None or len(p0) < 12:
            print("FAIL: No features")
            failed += 1
            break

        p1, s1, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, p0, None,
            winSize=(31,31), maxLevel=3
        )

        if p1 is None:
            print("FAIL: No flow")
            failed += 1
            break

        back, s2, _ = cv2.calcOpticalFlowPyrLK(
            current, previous, p1, None,
            winSize=(31,31), maxLevel=3
        )

        if back is None:
            failed += 1
            break

        fb = np.linalg.norm(
            (back-p0).reshape(-1,2), axis=1
        )

        good = (
            (s1.ravel()==1)
            & (s2.ravel()==1)
            & (fb<1.5)
        )

        a = p0.reshape(-1,2)[good]
        b = p1.reshape(-1,2)[good]

        if len(a) < 12:
            print("FAIL: Too few matches")
            failed += 1
            break

        M, inliers = cv2.estimateAffinePartial2D(
            a, b,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5
        )

        if M is None or inliers is None:
            failed += 1
            break

        keep = inliers.ravel().astype(bool)
        ratio = float(keep.mean())

        if (
            keep.sum()<12
            or ratio<0.60
            or np.ptp(a[keep,1])<100
            or np.ptp(a[keep,0])<60
        ):
            print(
                f"t={dt:.3f}: REJECTED",
                "inliers=", keep.sum(),
                "ratio=", round(ratio,2)
            )
            failed += 1
            break

        step = np.eye(3)
        step[:2] = M

        scale = np.hypot(M[0,0], M[1,0])

        if not 0.95 <= scale <= 1.05:
            print("FAIL: Unexpected scale")
            failed += 1
            break

        transform = step @ transform
        success += 1

        print(
            f"t={dt:.3f}s",
            f"inliers={keep.sum()}",
            f"ratio={ratio:.2f}",
            f"dx={transform[0,2]:.2f}",
            f"dy={transform[1,2]:.2f}"
        )

    moved = cv2.transform(
        path.reshape(1,-1,2),
        transform[:2]
    )[0]

    for old, new in zip(path, moved):

        color = (
            (0,255,255) if old[1]<300
            else (0,255,0)
        )

        x,y = np.round(new).astype(int)

        if 0<=x<640 and 0<=y<480:
            cv2.circle(display,(x,y),3,color,-1)

    targets = []

    if np.all(np.diff(moved[:,1])>0):

        for y in [320,380,440]:

            if not moved[0,1]<=y<=moved[-1,1]:
                continue

            x = float(np.interp(
                y,moved[:,1],moved[:,0]
            ))

            original_y = float(np.interp(
                y,moved[:,1],path[:,1]
            ))

            if not 0<=x<640:
                continue

            targets.append(
                (round(x,1),y,round(original_y,1))
            )

            cv2.circle(
                display,(round(x),y),
                7,(255,255,0),-1
            )

    print("Targets:", targets)

    cv2.line(
        display,(0,300),(639,300),(0,0,255),2
    )

    cv2.putText(
        display,f"Time: {dt:.3f}s",
        (15,30),cv2.FONT_HERSHEY_SIMPLEX,
        .7,(255,255,255),2
    )

    panels.append(cv2.resize(display,(320,240)))

    previous = current
    previous_stamp = stamp

if panels:

    indices = np.unique(
        np.linspace(0,len(panels)-1,6).astype(int)
    )

    selected = [panels[i] for i in indices]

    while len(selected)%3:
        selected.append(np.zeros_like(selected[0]))

    result = np.vstack([
        np.hstack(selected[i:i+3])
        for i in range(0,len(selected),3)
    ])

    cv2.imwrite(str(OUT/"path_motion_v2.png"),result)

print("\n===== RESULT =====")
print("Total frame transitions:", len(stamps)-1)
print("Accepted transitions:", success)
print("Failed transitions:", failed)
print("Not evaluated:", len(stamps)-1-success-failed)
print("Continuous tracking time:",
      (previous_stamp-anchor_stamp)/1e9)

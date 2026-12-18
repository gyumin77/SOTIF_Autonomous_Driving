import json
import cv2
import numpy as np

from pathlib import Path
from bisect import bisect_left

# Reuse existing offline test functions.
p = Path(__file__).with_name("moving_test_v6.py")

marker = "for number,start in enumerate(STARTS,1):"

code = p.read_text()
assert marker in code

ns = {"__file__": str(p), "__name__": "oracle_base"}

exec(
    compile(code.split(marker,1)[0],str(p),"exec"),
    ns
)

from evaluate_projected_accuracy_v411 import (
    ROOT, camera_setup, p3d_series
)

H = ns["H"]
frames = ns["frames"]
detections = ns["detections"]
targets = ns["targets"]
anchor_support = ns["anchor_support"]
steering = ns["production_steering"]

geometry = json.loads(
    (ROOT / "lane_monitor/data/vehicle_geometry.json")
    .read_text()
)

optical,intrinsic = camera_setup()
optical = np.asarray(optical,dtype=float)

camera_to_cv = np.array([
    [ 0.,  0.,  1., 0.],
    [-1.,  0.,  0., 0.],
    [ 0., -1.,  0., 0.],
    [ 0.,  0.,  0., 1.]
])


poses,stamps = p3d_series(
    Path(ns["BAG"])/"input_bag_0.db3",
    geometry
)

assert optical.shape == (4,4)

print("\n===== CALIBRATION =====")
print("Optical matrix:\n",optical)
print("Intrinsic:",intrinsic)
print("Pose samples:",len(stamps))

# Use calibrated intrinsics when available.
K = None

if isinstance(intrinsic,(tuple,list)) and len(intrinsic)==3:

    f,cx,cy = map(float,intrinsic)

    K = np.array([
        [f,0,cx],
        [0,f,cy],
        [0,0,1]
    ],dtype=float)

    print("Using calibrated intrinsic tuple")


if isinstance(intrinsic,dict):

    if all(k in intrinsic for k in (
        "fx","fy","cx","cy"
    )):

        K = np.array([
            [intrinsic["fx"],0,intrinsic["cx"]],
            [0,intrinsic["fy"],intrinsic["cy"]],
            [0,0,1]
        ],dtype=float)

else:

    try:
        arr = np.asarray(intrinsic,dtype=float)

        if arr.shape==(3,3):
            K = arr

    except (TypeError,ValueError):
        pass

if K is None:

    f = 320/np.tan(1.0856/2)

    K = np.array([
        [f,0,320],
        [0,f,240],
        [0,0,1]
    ])

    print("Using nominal SDF intrinsics")

print("K:\n",K)

# Provisional flat ground plane: world Z = 0.
W = np.array([
    [1.,0.,0.],
    [0.,1.,0.],
    [0.,0.,0.],
    [0.,0.,1.]
])

def camera_at(stamp):

    i = bisect_left(stamps,stamp)

    options = stamps[max(0,i-1):i+1]

    if not options:
        return None

    nearest = min(
        options,key=lambda s:abs(s-stamp)
    )

    if abs(nearest-stamp)>25000000:
        return None

    C = np.asarray(poses[nearest]) @ optical @ camera_to_cv

    return C


def ground_projection(C):

    if C[2,3]<=0:
        raise RuntimeError("Invalid camera height")

    if C[2,2]>=0 or C[2,1]>=0:
        raise RuntimeError(
            "Check optical coordinate convention"
        )

    return H @ K @ np.linalg.inv(C)[:3] @ W


def project(points,M):

    points = np.asarray(points,dtype=float)

    h = np.column_stack([
        points,np.ones(len(points))
    ]) @ M.T

    if np.any(np.abs(h[:,2])<1e-9):
        raise RuntimeError("Invalid projection")

    return h[:,:2]/h[:,2:]


def summarize(name,errors):

    if errors:
        print(
            name,
            "MAE:",round(float(np.mean(errors)),3),
            "MAX:",round(float(np.max(errors)),3)
        )


for number,start in enumerate(ns["STARTS"],1):

    print(f"\n===== ORACLE TEST {number} =====")

    anchors = [
        s for s,p in detections.items()
        if s in frames
        and abs(s-start)<=2000000000
        and anchor_support(p)
    ]

    if not anchors:
        print("No eligible anchor")
        continue

    anchor = min(
        anchors,key=lambda s:abs(s-start)
    )

    path = detections[anchor].copy()

    C0 = camera_at(anchor)

    if C0 is None:
        print("Anchor pose unavailable")
        continue

    print("Camera world position:", C0[:3,3])
    print("Camera forward axis:", C0[:3,2])
    print("Camera downward axis:", C0[:3,1])

    B0 = ground_projection(C0)

    world_path = project(
        path,np.linalg.inv(B0)
    )

    world3 = np.column_stack([
        world_path,
        np.zeros(len(world_path)),
        np.ones(len(world_path))
    ])

    depth = (
        world3 @ np.linalg.inv(C0).T
    )[:,2]

    if np.any(depth<=0):
        print("REJECT: points behind camera")
        continue

    static = targets(path)

    lower = path[:,1]>=300

    full_ok = 0
    lower_ok = 0
    upper_used = 0
    matched = 0
    synchronized = 0

    errors = []
    static_errors = []
    steer_errors = []

    end_stamp = anchor

    for stamp in sorted(frames):

        if not anchor<=stamp<=anchor+800000000:
            continue

        C = camera_at(stamp)

        if C is None:
            continue

        synchronized += 1

        B = ground_projection(C)

        depth = (
            world3 @ np.linalg.inv(C).T
        )[:,2]

        if np.any(depth<=0):
            continue

        moved = project(world_path,B)

        full = targets(moved)
        low = targets(moved[lower])

        full_ok += full is not None
        lower_ok += low is not None

        end_stamp = stamp

        if full is None:
            continue

        original_y = np.interp(
            [320,380,440],
            moved[:,1],
            path[:,1]
        )

        upper_used += bool(
            np.any(original_y<300)
        )

        if stamp==anchor:
            continue

        if stamp not in detections:
            continue

        ref = targets(detections[stamp])

        if ref is None:
            continue

        matched += 1

        errors.extend(
            np.abs(full-ref).tolist()
        )

        static_errors.extend(
            np.abs(static-ref).tolist()
        )

        steer_errors.append(abs(
            steering(tuple(full))
            - steering(tuple(ref))
        ))

        dt = (stamp-anchor)/1e9

        print(f"\nt={dt:.3f}s")
        print("Static:",np.round(static,2))
        print("Oracle:",np.round(full,2))
        print("YOLO:",np.round(ref,2))

    print("\nAnchor:",anchor)
    print("Camera height:",round(C0[2,3],4))
    print("Synchronized frames:",synchronized)
    print("Full ROI valid frames:",full_ok)
    print("Lower-only valid frames:",lower_ok)
    print("Upper ROI used frames:",upper_used)
    print("Reference matched frames:",matched)

    print(
        "Evaluated time:",
        (end_stamp-anchor)/1e9
    )

    summarize("Static center error",static_errors)
    summarize("Oracle center error",errors)
    summarize("Oracle steering error",steer_errors)

print("\nOFFLINE EVALUATION ONLY")

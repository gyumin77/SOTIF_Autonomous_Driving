import json
import cv2
import numpy as np

from pathlib import Path
from bisect import bisect_left

# Reuse existing offline test functions.
p = Path(__file__).with_name("moving_test_v6.py")

marker = "for number,start in enumerate(STARTS,1):"


import sys
import re
import sqlite3

from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

trial = Path(sys.argv[1])
bag = trial / "input_bag"
dbfile = bag / "input_bag_0.db3"

positions = {}
detection_stamps = []

def stamp_ns(msg):
    return (
        msg.header.stamp.sec * 10**9
        + msg.header.stamp.nanosec
    )

with sqlite3.connect(
    dbfile.resolve().as_uri()+"?mode=ro",
    uri=True
) as db:

    oid, = db.execute(
        "SELECT id FROM topics WHERE name='/odom'"
    ).fetchone()

    for raw, in db.execute(
        "SELECT data FROM messages WHERE topic_id=?",
        (oid,)
    ):

        msg = deserialize_message(raw,Odometry)

        if (
            msg.header.frame_id,
            msg.child_frame_id
        ) != ("world","base_link"):
            continue

        pos = msg.pose.pose.position
        positions[stamp_ns(msg)] = (pos.x,pos.y)

    did,dtype = db.execute(
        "SELECT id,type FROM topics WHERE name='/detections'"
    ).fetchone()

    D = get_message(dtype)

    for raw, in db.execute(
        "SELECT data FROM messages WHERE topic_id=?",
        (did,)
    ):

        msg = deserialize_message(raw,D)

        if any(
            d.class_name=="lane2"
            and len(d.mask.data)>=3
            for d in msg.detections
        ):
            detection_stamps.append(stamp_ns(msg))

ts = np.array(sorted(positions),dtype=np.int64)
xy = np.array([positions[s] for s in ts])

def nearest(stamp):

    i = int(np.searchsorted(ts,stamp))

    indices = [
        k for k in (i-1,i)
        if 0<=k<len(ts)
    ]

    if not indices:
        return None

    k = min(indices,key=lambda k:abs(ts[k]-stamp))

    if abs(ts[k]-stamp)>25000000:
        return None

    return k

candidates = []

for anchor in sorted(set(detection_stamps)):

    a = nearest(anchor)
    b = nearest(anchor+800000000)

    if a is None or b is None or b<=a:
        continue

    if np.max(np.diff(ts[a:b+1]))>100000000:
        continue

    displacement = float(
        np.linalg.norm(xy[b]-xy[a])
    )

    if displacement<0.35:
        continue

    if candidates and anchor-candidates[-1][0]<1200000000:
        continue

    candidates.append((anchor,displacement))

print("\n===== MOVING HOLDOUT =====")
print("Trial:",trial)
print("Moving candidates:",len(candidates))

if not candidates:
    raise SystemExit("No moving candidates")

indices = np.unique(
    np.linspace(
        0,len(candidates)-1,
        min(8,len(candidates))
    ).astype(int)
)

selected_motion = [candidates[i] for i in indices]
selected_stamps = [s for s,d in selected_motion]

for s,d in selected_motion:
    print(
        "Moving anchor:",s,
        "displacement:",round(d,3),"m"
    )

code = p.read_text()

assert "d2_r1_geometry_capture" in code
assert "s-2000000000<=stamp<=s+3000000000" in code

code = code.replace(
    "validation_results/sotif_recovery_20261208/",
    ""
)

code = code.replace(
    "d2_r1_geometry_capture",
    str(trial)
)

code = re.sub(
    r"STARTS = \[.*?\]",
    "STARTS = "+repr(selected_stamps),
    code,
    count=1,
    flags=re.S
)

code = code.replace(
    "s-2000000000<=stamp<=s+3000000000",
    "s<=stamp<=s+800000000"
)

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



lane_map = json.loads(
    (ROOT / "lane_monitor/data/lane_boundaries.json")
    .read_text()
)

contours = {
    side: np.asarray(
        lane_map["boundaries"][name]["world_xy_m"],
        dtype=float
    )
    for side,name in (
        ("left","center"),
        ("right","outer")
    )
}

H_inv = np.linalg.inv(H)

def map_intersection(points,C,B,row):

    xy = points[:,:2]

    h = np.column_stack([
        xy,np.ones(len(xy))
    ]) @ B.T

    q = h[:,1]-row*h[:,2]

    camera = np.column_stack([
        xy,np.zeros(len(xy)),np.ones(len(xy))
    ]) @ np.linalg.inv(C).T

    found = []

    for i in range(len(q)-1):

        denominator = q[i]-q[i+1]

        if abs(denominator)<1e-9:
            continue

        t = q[i]/denominator

        if not 0<=t<=1:
            continue

        depth = (
            (1-t)*camera[i,2]
            + t*camera[i+1,2]
        )

        if depth<=0:
            continue

        point = (1-t)*h[i]+t*h[i+1]

        if abs(point[2])<1e-9:
            continue

        x = point[0]/point[2]

        if not 0<=x<640:
            continue

        raw = H_inv @ np.array([x,row,1.])

        if abs(raw[2])<1e-9:
            continue

        raw = raw[:2]/raw[2]

        if not (
            0<=raw[0]<640
            and 0<=raw[1]<480
        ):
            continue

        found.append(float(x))

    unique = []

    for x in sorted(found):
        if not unique or abs(x-unique[-1])>1.0:
            unique.append(x)

    return unique[0] if len(unique)==1 else None


def map_targets(C,B):

    result = []

    for row in (320,380,440):

        left = map_intersection(
            contours["left"],C,B,row
        )

        right = map_intersection(
            contours["right"],C,B,row
        )

        if left is None or right is None:
            return None

        if not 45<=right-left<=370:
            return None

        result.append((left+right)/2)

    return np.asarray(result)




eligible = [
    s for s in selected_stamps
    if s in frames
    and s in detections
    and anchor_support(detections[s])
]

print("Eligible moving anchors:",len(eligible))

if not eligible:
    raise SystemExit("No eligible moving anchors")

ns["STARTS"] = eligible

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

    map_static_errors = []
    map_oracle_errors = []
    common_static = []
    common_oracle = []
    common_yolo = []

    map_frames = 0
    anchor_map = map_targets(C0,B0)

    print("Anchor YOLO:",static)
    print("Anchor map:",anchor_map)

    if anchor_map is not None:
        print(
            "Anchor map error:",
            np.round(np.abs(static-anchor_map),2)
        )


    end_stamp = anchor

    visual_T = np.eye(3)
    visual_active = True
    visual_previous = ns["gray"](frames[anchor])
    visual_stamp = anchor

    visual_errors = []
    paired_static = []
    paired_oracle = []
    upper_errors = []
    map_steer_errors = []

    visual_valid = 0
    visual_upper = 0
    visual_matched = 0


    for stamp in sorted(frames):

        if not anchor<=stamp<=anchor+800000000:
            continue


        visual = None
        visual_uses_upper = False

        if visual_active:

            current = ns["gray"](frames[stamp])

            if stamp != anchor:

                step = None

                if stamp-visual_stamp <= 100000000:
                    step = ns["estimate"](
                        visual_previous,current
                    )

                if step is None:
                    visual_active = False
                    print("V6 rejected:",(stamp-anchor)/1e9)
                else:
                    visual_T = step @ visual_T
                    visual_T /= visual_T[2,2]

            if visual_active:

                moved_visual = project(path,visual_T)
                visual = targets(moved_visual)

                if visual is not None:

                    visual_valid += 1

                    original = np.interp(
                        [320,380,440],
                        moved_visual[:,1],
                        path[:,1]
                    )

                    visual_uses_upper = bool(
                        np.any(original<300)
                    )

                    visual_upper += visual_uses_upper

                visual_previous = current
                visual_stamp = stamp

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

        truth = map_targets(C,B)

        if (
            truth is not None
            and visual is not None
            and stamp != anchor
        ):

            ev = np.abs(visual-truth)
            eo = np.abs(full-truth)
            es = np.abs(static-truth)

            visual_matched += 1

            visual_errors.extend(ev.tolist())

            map_steer_errors.append(abs(
                steering(tuple(visual))
                - steering(tuple(truth))
            ))

            paired_oracle.extend(eo.tolist())
            paired_static.extend(es.tolist())

            if visual_uses_upper:
                upper_errors.extend(ev.tolist())

            print(
                f"t={(stamp-anchor)/1e9:.3f}s",
                "V6 error:",np.round(ev,2),
                "Oracle error:",np.round(eo,2)
            )


        if truth is not None and stamp!=anchor:

            map_frames += 1

            es = np.abs(static-truth)
            eo = np.abs(full-truth)

            map_static_errors.extend(es.tolist())
            map_oracle_errors.extend(eo.tolist())

            if stamp in detections:

                current_yolo = targets(detections[stamp])

                if current_yolo is not None:

                    ey = np.abs(current_yolo-truth)

                    common_static.extend(es.tolist())
                    common_oracle.extend(eo.tolist())
                    common_yolo.extend(ey.tolist())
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

    print("\\n===== INDEPENDENT MAP COMPARISON =====")
    print("Map evaluated frames:",map_frames)
    print("Common evaluated frames:",len(common_yolo)//3)

    summarize("Map static",map_static_errors)
    summarize("Map oracle",map_oracle_errors)

    print("\\n===== V6 MAP COMPARISON =====")
    print("V6 valid frames:",visual_valid)
    print("V6 upper used frames:",visual_upper)
    print("V6 map matched frames:",visual_matched)

    summarize("Paired static",paired_static)
    summarize("Paired oracle",paired_oracle)
    summarize("Paired V6",visual_errors)

    summarize("V6 map steering",map_steer_errors)

    if map_steer_errors:
        print(
            "V6 exact steering matches:",
            sum(e<1e-8 for e in map_steer_errors),
            "/",len(map_steer_errors)
        )

    summarize("V6 upper frames",upper_errors)


    summarize("Common static",common_static)
    summarize("Common oracle",common_oracle)
    summarize("Common YOLO",common_yolo)


print("\nOFFLINE EVALUATION ONLY")

import cv2
import numpy as np
import rosbag2_py
import sys

from pathlib import Path
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from d2_nominal_r1 import production_steering

cv2.setNumThreads(2)

BAG = (
    "validation_results/sotif_recovery_20261208/"
    "d2_r1_geometry_capture/input_bag"
)

OUT = Path("validation_results/sotif_d2_r7_manual/moving_v6")
OUT.mkdir(parents=True, exist_ok=True)

STARTS = [
    32674000000,
    38794000000,
    27574000000,
    70634000000
]

CAMERA = "/sotif/adaptive_gamma/enhanced_image_raw"
DETECTION = "/detections"

src = np.float32([
    [238,260], [415,260],
    [575,475], [92,475]
])

dst = np.float32([
    [192,0], [448,0],
    [448,480], [192,480]
])

H = cv2.getPerspectiveTransform(src, dst)

# Ground coordinates normalized by camera height.
f = 320.0 / np.tan(1.0856 / 2)
pitch = 0.1

c = np.cos(pitch)
s = np.sin(pitch)

P = np.array([
    [1/f, 0, -320/f],
    [0, -s/f, c+s*240/f],
    [0, c/f, s-c*240/f]
], dtype=np.float64)

G = P @ np.linalg.inv(H)
G_inv = np.linalg.inv(G)

def project(points, matrix):
    return cv2.perspectiveTransform(
        np.asarray(points,dtype=np.float64).reshape(-1,1,2),
        matrix
    ).reshape(-1,2)

def rigid_fit(a,b):

    ca = a.mean(axis=0)
    cb = b.mean(axis=0)

    U,_,Vt = np.linalg.svd(
        (a-ca).T @ (b-cb)
    )

    R = Vt.T @ U.T

    if np.linalg.det(R)<0:
        Vt[-1,:] *= -1
        R = Vt.T @ U.T

    t = cb-R@ca

    T = np.eye(3)
    T[:2,:2] = R
    T[:2,2] = t

    return T



valid = np.zeros((480,640), np.uint8)
cv2.fillConvexPoly(valid, src.astype(np.int32), 255)

valid = cv2.warpPerspective(
    valid, H, (640,480),
    flags=cv2.INTER_NEAREST
)

valid = cv2.erode(
    valid, np.ones((9,9),np.uint8)
)

valid[:20] = 0
valid[440:] = 0


def stamp_ns(msg):
    return (
        msg.header.stamp.sec * 10**9
        + msg.header.stamp.nanosec
    )


def lane_path(msg):

    mask = np.zeros((480,640),np.uint8)

    for d in msg.detections:

        if d.class_name != "lane2":
            continue

        if len(d.mask.data) < 3:
            continue

        if (d.mask.width,d.mask.height) != (640,480):
            continue

        pts = np.array(
            [[int(p.x),int(p.y)] for p in d.mask.data],
            dtype=np.int32
        )

        cv2.fillPoly(mask,[pts],255)

    bev = cv2.warpPerspective(
        mask,H,(640,480),
        flags=cv2.INTER_NEAREST
    )

    path = []

    for y in range(20,461,10):

        xs = np.flatnonzero(bev[y]>0)

        if len(xs)==0:
            continue

        groups = np.split(
            xs,np.where(np.diff(xs)>1)[0]+1
        )

        groups = [g for g in groups if len(g)>=5]

        if len(groups)!=1:
            continue

        left,right = groups[0][0],groups[0][-1]

        if left<=1 or right>=638:
            continue

        if not 30<=right-left<=400:
            continue

        path.append(((left+right)/2,y))

    return np.asarray(path,dtype=np.float32).reshape(-1,2)


def targets(path):

    if len(path)<2:
        return None

    if not np.all(np.diff(path[:,1])>0):
        return None

    result = []

    for y in (320,380,440):

        if not path[0,1]<=y<=path[-1,1]:
            return None

        idx = np.searchsorted(path[:,1],y)

        if 0<idx<len(path):
            if path[idx,1]-path[idx-1,1]>25:
                return None

        x = np.interp(y,path[:,1],path[:,0])

        if not 0<=x<640:
            return None

        result.append(float(x))

    return np.array(result)


reader = rosbag2_py.SequentialReader()

reader.open(
    rosbag2_py.StorageOptions(
        uri=BAG,storage_id="sqlite3"
    ),
    rosbag2_py.ConverterOptions("","")
)

topics = {
    t.name:t.type
    for t in reader.get_all_topics_and_types()
}

DetectionArray = get_message(topics[DETECTION])

reader.set_filter(
    rosbag2_py.StorageFilter(
        topics=[CAMERA,DETECTION]
    )
)

bridge = CvBridge()
frames = {}
detections = {}

while reader.has_next():

    topic,raw,_ = reader.read_next()

    msg = deserialize_message(
        raw,Image if topic==CAMERA else DetectionArray
    )

    stamp = stamp_ns(msg)

    if not any(
        s-2000000000<=stamp<=s+3000000000
        for s in STARTS
    ):
        continue

    if topic==CAMERA:

        img = bridge.imgmsg_to_cv2(
            msg,desired_encoding="bgr8"
        )

        if img.shape[:2]!=(480,640):
            continue

        frames[stamp] = cv2.warpPerspective(
            img,H,(640,480)
        )

    else:

        detections[stamp] = lane_path(msg)


def gray(img):

    return cv2.GaussianBlur(
        cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),
        (5,5),0
    )


def estimate(previous,current):

    p0 = cv2.goodFeaturesToTrack(
        previous,400,.01,5,mask=valid
    )

    if p0 is None or len(p0)<12:
        return None

    p1,s1,_ = cv2.calcOpticalFlowPyrLK(
        previous,current,p0,None,
        winSize=(31,31),maxLevel=3
    )

    if p1 is None:
        return None

    back,s2,_ = cv2.calcOpticalFlowPyrLK(
        current,previous,p1,None,
        winSize=(31,31),maxLevel=3
    )

    if back is None:
        return None

    fb = np.linalg.norm(
        (back-p0).reshape(-1,2),axis=1
    )

    good = (
        (s1.ravel()==1)
        & (s2.ravel()==1)
        & (fb<1.5)
    )

    a = p0.reshape(-1,2)[good]
    b = p1.reshape(-1,2)[good]

    if len(a)<12:
        print("REJECT: insufficient matches",len(a))
        return None

    ga = project(a,G)
    gb = project(b,G)

    if not (
        np.isfinite(ga).all()
        and np.isfinite(gb).all()
    ):
        return None

    M,inliers = cv2.estimateAffinePartial2D(
        ga,gb,
        method=cv2.RANSAC,
        ransacReprojThreshold=0.015
    )

    if M is None or inliers is None:
        print("REJECT: ground motion")
        return None

    keep = inliers.ravel().astype(bool)

    if keep.sum()<12:
        return None

    # Rigid ground motion: rotation and translation only.
    R = rigid_fit(ga[keep],gb[keep])

    T = G_inv @ R @ G
    T /= T[2,2]

    predicted = project(a,T)

    error = np.linalg.norm(
        predicted-b,axis=1
    )

    keep = np.isfinite(error) & (error<2.5)

    if (
        keep.sum()<12
        or keep.mean()<0.60
        or np.ptp(a[keep,0])<60
        or np.ptp(a[keep,1])<100
    ):
        print(
            "REJECT: ground reprojection",
            "inliers:",keep.sum(),
            "ratio:",round(float(keep.mean()),3)
        )
        return None

    print(
        "Ground motion:",
        "inliers:",keep.sum(),
        "ratio:",round(float(keep.mean()),3),
        "reprojection:",round(float(error[keep].mean()),3),
        "dx/h:",round(float(R[0,2]),5),
        "dy/h:",round(float(R[1,2]),5)
    )

    return T



def anchor_support(p):

    if targets(p) is None:
        return False

    upper = p[p[:,1] < 300]

    if len(upper) < 2:
        return False

    section = p[p[:,1] <= 440]

    if len(section) < 2:
        return False

    return bool(
        np.all(np.diff(section[:,1]) > 0)
        and np.max(np.diff(section[:,1])) <= 20
    )


for number,start in enumerate(STARTS,1):

    print(f"\n===== MOVING TEST {number} =====")

    anchors = [
        s for s,p in detections.items()
        if s in frames
        and abs(s-start)<=2000000000
        and anchor_support(p)
        and targets(p) is not None
    ]

    nearby = [
        (s,p) for s,p in detections.items()
        if abs(s-start)<=2000000000
    ]

    print("===== PATH COVERAGE =====")

    for s,p in sorted(
        nearby,
        key=lambda item: abs(item[0]-start)
    )[:5]:

        if len(p):
            print(
                "stamp:", s,
                "points:", len(p),
                "y range:", p[:,1].min(),
                "~", p[:,1].max(),
                "upper:", sum(p[:,1]<300),
                "lower:", sum(p[:,1]>=300),
                "eligible:", anchor_support(p)
            )

    if not anchors:
        print("No eligible anchor")

        nearby = [
            (s, p) for s, p in detections.items()
            if abs(s-start)<=2000000000
        ]

        print("Nearby detections:", len(nearby))
        print("Exact image matches:",
              sum(s in frames for s,p in nearby))
        print("Paths with >=35 points:",
              sum(len(p)>=35 for s,p in nearby))
        print("Valid target paths:",
              sum(targets(p) is not None
                  for s,p in nearby))

        for s,p in sorted(
            nearby,
            key=lambda item: abs(item[0]-start)
        )[:5]:

            print(
                "stamp:", s,
                "points:", len(p),
                "image_match:", s in frames,
                "targets:", targets(p)
            )
        continue

    anchor = min(anchors, key=lambda s: abs(s-start))
    path = detections[anchor].copy()

    lower_path = path[path[:,1]>=300]

    T = np.eye(3)

    previous = gray(frames[anchor])
    previous_stamp = anchor

    count = 0
    full_ok = 0
    lower_ok = 0
    upper_used = 0

    errors = []
    static_errors = []
    static_targets = targets(path)
    steering_errors = []
    panels = []

    stamps = sorted(
        s for s in frames
        if anchor<=s<=anchor+800000000
    )

    for stamp in stamps:

        current = gray(frames[stamp])
        dt = (stamp-anchor)/1e9

        if stamp!=anchor:

            count += 1

            if stamp-previous_stamp>100000000:
                print("Frame gap:",dt)
                break

            step = estimate(previous,current)

            if step is None:
                print("Motion rejected:",dt)
                break

            T = step @ T
            T /= T[2,2]

        moved = cv2.perspectiveTransform(
            path.reshape(1,-1,2),T
        )[0]

        moved_lower = cv2.perspectiveTransform(
            lower_path.reshape(1,-1,2),T
        )[0]

        full = targets(moved)
        lower = targets(moved_lower)

        full_ok += full is not None
        lower_ok += lower is not None

        display = frames[stamp].copy()

        for old,new in zip(path,moved):

            x,y = np.round(new).astype(int)

            color = (
                (0,255,255)
                if old[1]<300 else (0,255,0)
            )

            if 0<=x<640 and 0<=y<480:
                cv2.circle(display,(x,y),3,color,-1)

        if full is not None:

            original_y = np.interp(
                [320,380,440],
                moved[:,1],path[:,1]
            )

            upper_used += bool(
                np.any(original_y<300)
            )

            for x,y in zip(full,[320,380,440]):
                cv2.circle(
                    display,(round(x),y),
                    6,(255,255,0),-1
                )

            if stamp!=anchor and stamp in detections:

                reference = targets(detections[stamp])

                if reference is not None:

                    error = np.abs(full-reference)

                    steer_error = abs(
                        production_steering(tuple(full))
                        - production_steering(tuple(reference))
                    )

                    errors.extend(error.tolist())

                    static_error = np.abs(
                        static_targets-reference
                    )

                    static_errors.extend(
                        static_error.tolist()
                    )

                    print(f"\nReference time: {dt:.3f}s")
                    print("Static:",
                          np.round(static_targets,2))
                    print("Moved:",
                          np.round(full,2))
                    print("YOLO:",
                          np.round(reference,2))
                    print("Static error:",
                          np.round(static_error,2))
                    print("Moved error:",
                          np.round(error,2))
                    print("Predicted steer:",
                          production_steering(tuple(full)))
                    print("Reference steer:",
                          production_steering(tuple(reference)))
                    print("Transform:\n",np.round(T,4))
                    steering_errors.append(steer_error)

                    for x,y in zip(
                        reference,[320,380,440]
                    ):
                        cv2.circle(
                            display,(round(x),y),
                            4,(255,0,255),-1
                        )

        cv2.line(
            display,(0,300),(639,300),
            (0,0,255),2
        )

        cv2.putText(
            display,f"t={dt:.3f}s",
            (15,30),cv2.FONT_HERSHEY_SIMPLEX,
            .7,(255,255,255),2
        )

        panels.append(
            cv2.resize(display,(320,240))
        )

        previous = current
        previous_stamp = stamp

    print("Anchor:",anchor)
    print("Stored path:",len(path))
    print("Stored upper points:",sum(path[:,1]<300))
    print("Stored lower points:",sum(path[:,1]>=300))
    print("Stored y range:",path[:,1].min(),path[:,1].max())
    print("Evaluated transitions:",count)
    print("Continuous time:",
          (previous_stamp-anchor)/1e9)

    print("Full ROI valid frames:",full_ok)
    print("Lower-only valid frames:",lower_ok)
    print("Upper ROI used frames:",upper_used)

    print("Reference matched frames:",
          len(steering_errors))

    if static_errors:
        print("Static path MAE:",
              round(float(np.mean(static_errors)),3),"px")

    if errors:
        print("Center MAE:",
              round(float(np.mean(errors)),3),"px")
        print("Center max:",
              round(float(np.max(errors)),3),"px")

    if steering_errors:
        print("Steering MAE:",
              round(float(np.mean(steering_errors)),4),"rad")
        print("Steering max:",
              round(float(np.max(steering_errors)),4),"rad")

    if panels:

        indices = np.unique(
            np.linspace(0,len(panels)-1,6).astype(int)
        )

        chosen = [panels[i] for i in indices]

        while len(chosen)%3:
            chosen.append(np.zeros_like(chosen[0]))

        result = np.vstack([
            np.hstack(chosen[i:i+3])
            for i in range(0,len(chosen),3)
        ])

        cv2.imwrite(
            str(OUT/f"moving_test_{number}.png"),
            result
        )

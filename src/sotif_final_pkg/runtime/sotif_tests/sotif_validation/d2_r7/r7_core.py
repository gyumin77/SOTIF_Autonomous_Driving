"""D2 R7 camera-only stored lane path core."""
import cv2
import numpy as np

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

"""Offline-only right paint evidence probe. Does not publish LaneInfo or update any tracker."""
import cv2
import numpy as np
from core_v46 import H, ROWS, ROI_START, LaneMeasure
from marking_guard_v46 import MarkingGuard


def probe(image, expected, radius=32):
    if image is None or image.shape != (480, 640, 3):
        return None
    if len(expected)!=3 or not np.isfinite(expected).all():
        return None
    bev = cv2.warpPerspective(image, H, (640,480))
    gray = cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)[ROI_START:].astype(float)
    valid = cv2.warpPerspective(np.full((480,640),255,np.uint8), H,(640,480), flags=cv2.INTER_NEAREST)[ROI_START:]>0
    # Use both stripe shoulders: a step at the asphalt/grass or warp boundary alone is not paint.
    fit0 = np.polyfit(ROWS, expected, 2)
    pts=[]
    for y in range(10,161,10):
        x0=np.polyval(fit0,y)
        p=np.median(gray[y-2:y+3],axis=0)
        lo=max(13,int(x0-radius)); hi=min(626,int(x0+radius))
        choices=[]
        for x in range(lo,hi+1):
            if not valid[y-2:y+3,x-12:x+13].all(): continue
            stripe=np.mean(p[x-2:x+3]); left=np.mean(p[x-12:x-8]); right=np.mean(p[x+9:x+13]);
            contrast=min(stripe-left,stripe-right)
            if contrast>=8:
                choices.append((contrast-.15*abs(x-x0),x,contrast))
        if not choices: continue
        choices.sort(reverse=True); best=choices[0]
        # Reject a competing, distinctly separated stripe of almost equal score.
        if any(abs(c[1]-best[1])>=15 and c[0]>=best[0]-3 for c in choices[1:]): continue
        pts.append((y,best[1],best[2]))
    if len(pts)<8:return None
    arr=np.array(pts); keep=np.ones(len(arr),bool)
    for _ in range(3):
        if keep.sum()<8:return None
        coef=np.polyfit(arr[keep,0],arr[keep,1],2)
        keep=np.abs(np.polyval(coef,arr[:,0])-arr[:,1])<=5
    a=arr[keep]
    if len(a)<8 or np.ptp(a[:,0])<90 or len(set((a[:,0]//60).astype(int)))<3:return None
    coef=np.polyfit(a[:,0],a[:,1],2)
    xs=tuple(float(v) for v in np.polyval(coef,ROWS))
    if max(abs(x-y) for x,y in zip(xs,expected))>radius:return None
    if any(not (13<=x<=626 and valid[y,int(round(x))]) for y,x in zip(ROWS,xs)):return None
    guard=MarkingGuard(image,H)
    if any(len(guard.junctions(xs,side))>=2 for side in ('left','right')):return None
    return dict(rights=xs, points=a.tolist(), fit_rmse=float(np.sqrt(np.mean((np.polyval(coef,a[:,0])-a[:,1])**2))))

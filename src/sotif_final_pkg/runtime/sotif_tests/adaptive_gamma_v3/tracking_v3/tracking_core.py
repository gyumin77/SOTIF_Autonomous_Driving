#!/usr/bin/env python3
"""Camera-only lane-mask tracking core. No ROS / IMU / ground-truth pose.

Pyramidal LK + forward/backward check + RANSAC affine, adapted from OpenCV.
The tracked object is the YOLO *target lane polygon*, not arbitrary background.
Failures return no path, never an invented unbounded extrapolation.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class TrackQuality:
    valid: bool = False
    features: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    fb_median_px: float = float('inf')
    displacement_px: float = 0.0
    reason: str = 'not_seeded'


class LaneMaskTracker:
    def __init__(self, min_features=10, min_inliers=8, min_ratio=0.60,
                 max_frame_gap_s=0.18, max_flow_px=25.0, fb_limit_px=1.5):
        self.min_features = int(min_features)
        self.min_inliers = int(min_inliers)
        self.min_ratio = float(min_ratio)
        self.max_frame_gap_s = float(max_frame_gap_s)
        self.max_flow_px = float(max_flow_px)
        self.fb_limit_px = float(fb_limit_px)
        self.reset()

    def reset(self):
        self.gray = None
        self.features = None
        self.polygon = None
        self.frame_stamp = None
        self.quality = TrackQuality()
        self.valid_steps = 0

    def _corners(self, gray, poly):
        mask = np.zeros(gray.shape, dtype=np.uint8)
        pts = np.round(poly).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        # Include lane boundary texture, but limit tracking to the detected lane neighborhood.
        mask = cv2.dilate(mask, np.ones((13, 13), np.uint8))
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=110,
                                         qualityLevel=0.008, minDistance=5,
                                         blockSize=5, mask=mask)
        return None if corners is None else corners.astype(np.float32)

    def seed(self, gray, polygon, stamp_s):
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        poly = np.asarray(polygon, dtype=np.float32).reshape((-1, 2))
        h, w = gray.shape[:2]
        if (len(poly) < 3 or not np.all(np.isfinite(poly)) or
            np.any(poly[:, 0] < -3) or np.any(poly[:, 0] > w + 3) or
            np.any(poly[:, 1] < -3) or np.any(poly[:, 1] > h + 3)):
            self.reset()
            self.quality.reason = 'invalid_mask_polygon'
            return False
        pts = self._corners(gray, poly)
        if pts is None or len(pts) < self.min_features:
            self.reset()
            self.quality = TrackQuality(features=0 if pts is None else len(pts),
                                        reason='insufficient_image_features')
            return False
        self.gray, self.polygon = gray.copy(), poly.copy()
        self.features, self.frame_stamp = pts, float(stamp_s)
        self.quality = TrackQuality(True, len(pts), len(pts), 1.0, 0., 0., 'seeded')
        self.valid_steps = 0
        return True

    def step(self, gray, stamp_s):
        if self.features is None or self.gray is None:
            return False
        stamp_s = float(stamp_s)
        dt = stamp_s - self.frame_stamp
        if dt <= 0:
            return False   # duplicate / reordered camera frame
        if dt > self.max_frame_gap_s or gray.shape != self.gray.shape:
            self.reset(); self.quality.reason = 'camera_gap_or_shape_change'
            return False
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        p0 = self.features
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01))
        p1, good_fw, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, p0, None, **lk)
        if p1 is None or good_fw is None:
            self.reset(); self.quality.reason = 'lk_failed'
            return False
        back, good_bw, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, p1, None, **lk)
        if back is None or good_bw is None:
            self.reset(); self.quality.reason = 'backward_lk_failed'
            return False
        p0flat, p1flat, backflat = p0.reshape(-1, 2), p1.reshape(-1, 2), back.reshape(-1, 2)
        fb = np.linalg.norm(p0flat - backflat, axis=1)
        shift = np.linalg.norm(p1flat - p0flat, axis=1)
        good = ((good_fw.reshape(-1) > 0) & (good_bw.reshape(-1) > 0) &
                (fb < self.fb_limit_px) & np.isfinite(fb) & np.isfinite(shift) &
                (shift < self.max_flow_px))
        a, b = p0flat[good], p1flat[good]
        if len(a) < self.min_inliers:
            self.reset(); self.quality = TrackQuality(features=len(a), reason='few_fb_consistent_points')
            return False
        M, inlier_mask = cv2.estimateAffinePartial2D(
            a.reshape(-1,1,2), b.reshape(-1,1,2),
            method=cv2.RANSAC, ransacReprojThreshold=2.5,
            maxIters=500, confidence=0.99, refineIters=5)
        if M is None or inlier_mask is None:
            self.reset(); self.quality.reason = 'ransac_failed'
            return False
        inliers = inlier_mask.reshape(-1).astype(bool)
        n, ratio = int(inliers.sum()), float(inliers.mean())
        scale = math.hypot(M[0, 0], M[0, 1])
        angle = abs(math.atan2(M[1, 0], M[0, 0]))
        if (n < self.min_inliers or ratio < self.min_ratio or
            not 0.88 <= scale <= 1.12 or angle > 0.15 or
            np.linalg.norm(M[:, 2]) > self.max_flow_px * 1.5):
            self.reset(); self.quality = TrackQuality(False, len(a), n, ratio,
                     float(np.median(fb[good])), float(np.median(shift[good])),
                     'low_inlier_ratio_or_implausible_motion')
            return False
        moved = cv2.transform(self.polygon.reshape(-1,1,2), M).reshape(-1,2)
        h, w = gray.shape
        # A lane that has moved far out of view is not a safe tracked lane.
        if (np.quantile(moved[:, 0], .5) < 0 or np.quantile(moved[:, 0], .5) > w or
            np.quantile(moved[:, 1], .5) < 0 or np.quantile(moved[:, 1], .5) > h):
            self.reset(); self.quality.reason = 'lane_left_image'
            return False
        self.gray = gray.copy()
        self.frame_stamp = stamp_s
        self.polygon = moved
        self.features = b[inliers].reshape((-1, 1, 2)).astype(np.float32)
        self.valid_steps += 1
        self.quality = TrackQuality(True, len(a), n, ratio, float(np.median(fb[good])),
                                    float(np.median(shift[good])), 'tracked')
        return True


def polygon_to_lane_info(gray_shape, poly):
    """Convert tracked YOLO lane polygon to existing 3-point bird-view LaneInfo geometry.

    Uses the same source/destination bird-view coordinates and ROI rows as the
    existing extractor. Unlike its fallback, refuses missing/ambiguous edges.
    Return (slope_deg, ((x,20),(x,80),(x,140))) or None.
    """
    h, w = gray_shape[:2]
    if h < 450 or w < 500:
        return None   # project-specific calibration; do NOT silently rescale
    poly = np.asarray(poly, dtype=np.float32).reshape((-1,2))
    if len(poly) < 3 or not np.isfinite(poly).all():
        return None
    edge = np.zeros((h,w),np.uint8)
    cv2.polylines(edge,[np.round(poly).astype(np.int32)],True,255,1,cv2.LINE_AA)
    src = np.float32([[238,260],[415,260],[575,475],[92,475]])
    dst = np.float32([[round(w*.3),0],[round(w*.7),0],
                      [round(w*.7),h],[round(w*.3),h]])
    H = cv2.getPerspectiveTransform(src,dst)
    warp = cv2.warpPerspective(edge,H,(w,h))
    roi = warp[300:,:]
    if roi.shape[0] < 145:
        return None
    points=[]
    for y in (20,80,140):
        coords = np.where(roi[y-5:y+5,:] > 0)[1]
        if len(coords)<5:
            return None
        xs=np.unique(coords)
        if len(xs)<2:
            return None
        gaps=np.diff(xs)
        # If a single edge, cannot infer center without a verified left/right identity.
        big=np.flatnonzero(gaps >= 85)
        if not len(big):
            return None
        i=big[np.argmax(gaps[big])]
        cx=float((xs[i]+xs[i+1])*0.5)
        if not (35<=cx<=w-35):
            return None
        points.append((cx,y))
    slope = float(np.degrees(np.arctan2(points[-1][0]-points[0][0], 120.)))
    return slope, tuple(points)

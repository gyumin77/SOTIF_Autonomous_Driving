#!/usr/bin/env python3
"""Bounded, IMU-free extrapolation of already extracted lane points.

No ROS dependency. The normal controller's lane representation is preserved.
The time base must be a *monotonic wall clock* (seconds).
"""
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Lane:
    slope: float
    points: tuple  # ((x,y), ...), 3 points from original lane extractor


class PredictionCore:
    def __init__(self, fresh_s=0.20, max_age_s=0.65,
                 max_velocity_px_s=90.0, max_shift_px=35.0,
                 max_jump_px=120.0, width=640.0):
        if not (0 < fresh_s < max_age_s <= 3.0):
            raise ValueError('0 < fresh_s < max_age_s <= 3.0 is required')
        if min(max_velocity_px_s, max_shift_px, max_jump_px, width) <= 0:
            raise ValueError('Positive prediction bounds required')
        self.fresh_s = float(fresh_s)
        self.max_age_s = float(max_age_s)
        self.max_velocity = float(max_velocity_px_s)
        self.max_shift = float(max_shift_px)
        self.max_jump = float(max_jump_px)
        self.width = float(width)
        self.samples = deque(maxlen=4)
        self.rejected = 0
        self.accepted = 0
        self.target_lane = 'lane2'

    def reset(self, lane=None):
        self.samples.clear()
        if lane is not None:
            self.target_lane = lane

    def parse(self, slope, points):
        try:
            slope = float(slope)
            pts = tuple((float(x), float(y)) for x, y in points)
        except (TypeError, ValueError):
            return None
        if len(pts) != 3 or not math.isfinite(slope) or abs(slope) > 90.0:
            return None
        if not all(math.isfinite(x) and math.isfinite(y) and
                   0 <= x <= self.width and 0 <= y <= 300 for x, y in pts):
            return None
        if any(pts[i][1] >= pts[i+1][1] for i in range(2)):
            return None
        return Lane(slope, pts)

    def add(self, timestamp, lane):
        """Accept a geometric Lane at monotonic timestamp, reject large jumps.

        No fabricated detection confidence: only message geometry is checked.
        """
        t = float(timestamp)
        if not math.isfinite(t) or lane is None:
            self.rejected += 1
            return False
        if self.samples:
            prev_t, prev = self.samples[-1]
            if t <= prev_t:
                self.rejected += 1
                return False
            if t - prev_t > self.max_age_s:
                # Old path does not provide a trustworthy velocity estimate.
                self.samples.clear()
            else:
                if any(abs(a[0] - b[0]) > self.max_jump
                       for a, b in zip(lane.points, prev.points)):
                    self.rejected += 1
                    return False
                if any(abs(a[1] - b[1]) > 2
                       for a, b in zip(lane.points, prev.points)):
                    self.rejected += 1
                    return False
        self.samples.append((t, lane))
        self.accepted += 1
        return True

    def age(self, now):
        return float('inf') if not self.samples else max(0.0, float(now) - self.samples[-1][0])

    def mode(self, now):
        if not self.samples:
            return 'STARTUP'
        age = self.age(now)
        if age <= self.fresh_s:
            return 'NORMAL'
        if age <= self.max_age_s and len(self.samples) >= 2:
            return 'PREDICTIVE'
        return 'EXPIRED'

    def prediction(self, now):
        """Return bounded extrapolated lane only while in PREDICTIVE mode."""
        if self.mode(now) != 'PREDICTIVE':
            return None
        t0, prev = self.samples[-2]
        t1, latest = self.samples[-1]
        dt = t1 - t0
        if dt < 0.02 or dt > self.max_age_s:
            return None
        age = self.age(now)
        new_points = []
        for (x0, y0), (x1, y1) in zip(prev.points, latest.points):
            velocity = max(-self.max_velocity,
                           min(self.max_velocity, (x1-x0)/dt))
            shift = max(-self.max_shift, min(self.max_shift, velocity*age))
            xx = max(0, min(self.width, x1+shift))
            new_points.append((round(xx), round(y1)))
        slope_v = max(-30.0, min(30.0, (latest.slope-prev.slope)/dt))
        return Lane(max(-90.0, min(90.0, latest.slope+slope_v*age)), tuple(new_points))


def select_command(raw, mode, predictive_speed_scale=0.5):
    """Return (steering, left_speed, right_speed) for the original MotionCommand.

    Invalid inputs or lack of a trustworthy lane path cause zero propulsion.
    IMPORTANT: original sender repeats the last command; always use watchdog sender.
    """
    if mode not in ('NORMAL', 'PREDICTIVE') or raw is None:
        return (0, 0, 0)
    try:
        steer, left, right = (float(x) for x in raw)
    except (TypeError, ValueError):
        return (0, 0, 0)
    if not all(math.isfinite(v) for v in (steer,left,right)):
        return (0, 0, 0)
    steer = int(round(max(-7, min(7, steer))))
    scale = 1.0 if mode == 'NORMAL' else float(predictive_speed_scale)
    scale = max(0.0, min(1.0, scale))
    left = int(round(max(-255, min(255, left))*scale))
    right = int(round(max(-255, min(255, right))*scale))
    return (steer, left, right)

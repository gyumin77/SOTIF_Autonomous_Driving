"""D2 R1 nominal path following with the D1 command lease and latched stop."""
from bisect import bisect_left
from dataclasses import replace
from math import atan2, copysign, degrees

import numpy as np
from scipy.interpolate import CubicSpline
from simulation_pkg.simulation_sender_node import SendSignal, STEER

from assist_policy_v2 import ConservativeAssist, DEGRADED_AGE, Mode, NORMAL_AGE
from command_watchdog import CommandWatchdog

MAX_SPEED = .80
DEGRADED_SPEED = .40
MAX_STEER = .6458
TARGET_ROWS = (20., 80., 140., 360.)
STEER_THRESHOLDS_DEG = (10., 15., 20., 35., 80.)
STEER_STEPS = (0, 3, 4, 5, 6, 7)
# Production planner's [-10] sample from its 100-point resampled spline.
NEAR_Y = np.linspace(TARGET_ROWS[0], TARGET_ROWS[-1], 100)[-10]


def production_steering(centers):
    spline = CubicSpline(TARGET_ROWS, (*centers, 320.), bc_type='natural')
    slope = degrees(atan2(float(spline(NEAR_Y)) - 320., TARGET_ROWS[-1] - NEAR_Y))
    step = STEER_STEPS[bisect_left(STEER_THRESHOLDS_DEG, abs(slope))]
    return SendSignal().map_to_steer(STEER * copysign(step, slope))


class NominalRecovery(ConservativeAssist):
    """The first driving candidate accepts only exact validated NORMAL receipts."""

    def __init__(self):
        super().__init__()
        self.guard.watchdog = CommandWatchdog(max_speed=MAX_SPEED, max_steer=MAX_STEER)

    def observe(self, stamp, now, centers, source=Mode.NORMAL, path=True):
        if not super().observe(stamp, now, centers, source, path):
            return False
        if path:
            self.plan = replace(self.plan, steering=production_steering(centers))
        return True

    def offer_current(self, now, commands):
        guard = self.guard
        plan = self.plan
        if self.perception >= guard.armed_at:
            guard.offer(dict(kind='perception', epoch=guard.epoch, mode='NORMAL',
                             observed_at=self.perception), now)
        if plan.at < guard.armed_at:
            return
        path = guard.watchdog.path
        if path is None or path.sequence != plan.stamp:
            guard.offer(dict(kind='path', epoch=guard.epoch, lease=dict(
                sequence=plan.stamp, observed_at=plan.at, valid_until=plan.at+NORMAL_AGE)), now)
        if commands:
            speed = MAX_SPEED if now-plan.at <= DEGRADED_AGE else DEGRADED_SPEED
            guard.offer(dict(kind='command', epoch=guard.epoch, lease=dict(
                path_sequence=plan.stamp, issued_at=now, speed=speed, steering=plan.steering)), now)

    def tick(self, now, commands=True):
        guard = self.guard
        if guard.armed:
            if self.perception is None or now-self.perception > NORMAL_AGE:
                guard.stop('PERCEPTION_STALE', now)
            elif self.plan is None or now-self.plan.at > NORMAL_AGE:
                guard.stop('PATH_STALE', now)
            else:
                self.offer_current(now, commands)
        output = guard.tick(now)
        moving = output.speed > 0. or output.steer != 0.
        if moving:
            self.has_moved = True
            self.zero_at = None
        elif self.zero_at is None:
            self.zero_at = now
        if guard.armed:
            mode = Mode.NORMAL if self.plan and now-self.plan.at <= DEGRADED_AGE else Mode.DEGRADED
        elif moving:
            mode = Mode.STOPPING
        else:
            mode = Mode.RECOVERY_PENDING if self.can_arm(now) else Mode.STOPPED
        return mode, output

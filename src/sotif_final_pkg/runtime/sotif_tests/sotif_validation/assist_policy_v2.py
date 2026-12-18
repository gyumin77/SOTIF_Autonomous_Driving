"""Conservative simulation ASSIST authority and explicit recovery."""
from dataclasses import dataclass
from enum import Enum
import math

from safety_supervisor_v1 import SafetySupervisor
from command_watchdog import CommandWatchdog

NORMAL_AGE = .28
DEGRADED_AGE = .19
RECOVERY_DWELL = .55
STOP_HOLD = 1.40
SPEED = .40
STEERING_LIMIT = .10


class Mode(str, Enum):
    NORMAL = 'NORMAL'
    TRACKING = 'TRACKING'
    DEGRADED = 'DEGRADED'
    STOPPING = 'STOPPING'
    STOPPED = 'STOPPED'
    RECOVERY_PENDING = 'RECOVERY_PENDING'


@dataclass(frozen=True)
class Plan:
    stamp: int
    at: float
    steering: float


class ConservativeAssist:
    def __init__(self):
        self.guard = SafetySupervisor()
        self.guard.watchdog = CommandWatchdog(max_speed=SPEED, max_steer=STEERING_LIMIT)
        self.plan = None
        self.healthy_since = None
        self.latest_stamp = 0
        self.perception = None
        self.has_moved = False
        self.zero_at = None

    def observe(self, stamp, now, centers, source=Mode.NORMAL, path=True):
        if (source != Mode.NORMAL or stamp <= self.latest_stamp or len(centers) != 3
                or not all(math.isfinite(x) and 2. <= x <= 638. for x in centers)):
            return False
        self.latest_stamp = stamp
        if self.perception is None or now - self.perception > NORMAL_AGE:
            self.healthy_since = now
        self.perception = now
        steering = STEERING_LIMIT * math.tanh((320. - centers[1]) / 85.)
        if path:
            self.plan = Plan(stamp, now, steering)
        return True

    def healthy(self, now):
        return (self.perception is not None and self.plan is not None and
                0. <= now - self.perception <= NORMAL_AGE and
                0. <= now - self.plan.at <= NORMAL_AGE)

    def can_arm(self, now):
        return (not self.guard.armed and self.healthy(now) and
                now - self.healthy_since >= RECOVERY_DWELL and
                (not self.has_moved or self.zero_at is not None and now - self.zero_at >= STOP_HOLD))

    def arm(self, now):
        if not self.can_arm(now) or not self.guard.arm(self.guard.epoch + 1, now):
            return False
        return True

    def tick(self, now, commands=True):
        guard = self.guard
        if guard.armed:
            perception = self.perception
            if perception is None or now - perception > NORMAL_AGE:
                guard.stop('PERCEPTION_STALE', now)
            elif self.plan is None or now - self.plan.at > NORMAL_AGE:
                guard.stop('PATH_STALE', now)
            else:
                epoch = guard.epoch
                plan = self.plan
                # While activating, require the first post-arm detection. Never
                # renew the observation timestamp on the periodic publisher.
                if perception >= guard.armed_at:
                    guard.offer(dict(kind='perception', epoch=epoch, mode='NORMAL',
                                     observed_at=perception), now)
                if plan.at >= guard.armed_at:
                    lease = guard.watchdog.path
                    if lease is None or lease.sequence != plan.stamp:
                        guard.offer(dict(kind='path', epoch=epoch, lease=dict(
                            sequence=plan.stamp, observed_at=plan.at, valid_until=plan.at + NORMAL_AGE)), now)
                    if commands:
                        speed = SPEED if now-plan.at <= DEGRADED_AGE else .2
                        guard.offer(dict(kind='command', epoch=epoch, lease=dict(
                            path_sequence=plan.stamp, issued_at=now, speed=speed,
                            steering=plan.steering)), now)
        result = guard.tick(now)
        if result.speed > 0. or result.steer != 0.:
            self.has_moved = True
            self.zero_at = None
        elif self.zero_at is None:
            self.zero_at = now
        if guard.armed:
            mode = Mode.NORMAL if self.plan and now-self.plan.at <= DEGRADED_AGE else Mode.DEGRADED
        elif result.speed > 0. or result.steer != 0.:
            mode = Mode.STOPPING
        elif self.can_arm(now):
            mode = Mode.RECOVERY_PENDING
        else:
            mode = Mode.STOPPED
        return mode, result

    def reset_sensor_epoch(self, now):
        self.guard.stop('CLOCK_REWIND', now)
        self.plan = self.healthy_since = self.perception = None
        self.latest_stamp = 0

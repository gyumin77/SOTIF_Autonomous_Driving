"""D1 steering headroom supervision for the bounded nominal YOLO path."""
import math

from assist_policy_v2 import ConservativeAssist, Mode, STEERING_LIMIT


RESERVE_FRACTION = .10
MAX_OBSERVATION_GAP_S = .20
REQUIRED_OBSERVATIONS = 3
RESERVE_STOP = 'STEERING_RESERVE_EXHAUSTED'


class ReserveAssist(ConservativeAssist):
    def __init__(self):
        super().__init__()
        self.near_limit = 0
        self.last_near = None
        self.last_direction = None
        self.recovery_blocked = False

    def observe(self, stamp, now, centers, source=Mode.NORMAL, path=True):
        if not super().observe(stamp, now, centers, source, path):
            return False
        if not path or abs(self.plan.steering) < STEERING_LIMIT * (1 - RESERVE_FRACTION):
            self.clear_observations()
            if path and self.recovery_blocked:
                self.healthy_since = now
                self.recovery_blocked = False
            return True

        direction = math.copysign(1., self.plan.steering)
        consecutive = (self.last_near is not None and
                       0. < now - self.last_near <= MAX_OBSERVATION_GAP_S and
                       direction == self.last_direction)
        self.near_limit = self.near_limit + 1 if consecutive else 1
        self.last_near = now
        self.last_direction = direction
        self.recovery_blocked = True
        if self.near_limit >= REQUIRED_OBSERVATIONS:
            self.guard.stop(RESERVE_STOP, now)
        if not self.guard.armed:
            self.plan = None
        return True

    def can_arm(self, now):
        return not self.recovery_blocked and super().can_arm(now)

    def reset_sensor_epoch(self, now):
        super().reset_sensor_epoch(now)
        self.clear_observations()
        self.recovery_blocked = False

    def clear_observations(self):
        self.near_limit = 0
        self.last_near = None
        self.last_direction = None

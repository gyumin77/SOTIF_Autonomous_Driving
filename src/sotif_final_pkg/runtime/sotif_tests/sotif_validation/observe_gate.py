"""Clock used by the V4.7 observer for gating and execution evidence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lane_tracking_v43_blackout'))
from dropout_policy import DropoutPolicy


def in_blackout(stamp, start, end):
    return start <= stamp < end


class ObserverGate:
    """Used inside the observer's single DDS executor."""

    def __init__(self, threshold=25, duration=4.0, fresh=0.50):
        self.policy = DropoutPolicy(normal_threshold=threshold, blackout_s=duration)
        self.fresh = fresh

    def advance(self, now, accepted, mode, last_accept):
        if last_accept is None or not 0 <= now - last_accept <= self.fresh:
            mode = 'STALE'
        return self.policy.advance(now, accepted, mode)

    def blocked(self):
        return self.policy.blocked()

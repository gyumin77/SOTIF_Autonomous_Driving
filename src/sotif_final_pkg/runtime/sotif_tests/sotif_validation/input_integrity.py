"""Frame, measurement, and command expiration policies for the Gazebo experiment."""
import math

import numpy as np


def stamp_ns(header):
    return int(header.stamp.sec) * 10**9 + int(header.stamp.nanosec)


class FrameOrder:
    """Track the most recent consumed source stamp in one simulation epoch."""

    def __init__(self):
        self.latest = None

    def take(self, stamp):
        if stamp <= 0 or (self.latest is not None and stamp <= self.latest):
            return False
        self.latest = stamp
        return True


def image_metadata_valid(msg):
    channels = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4, 'mono8': 1}
    return (msg.width == 640 and msg.height == 480 and msg.encoding in channels
            and msg.step >= msg.width * channels[msg.encoding]
            and len(msg.data) == msg.step * msg.height)


def frame_age_valid(frame_ns, clock_ns, max_age_ns=500_000_000):
    # Camera and /clock are independent streams. A slightly newer image is valid.
    return frame_ns > 0 and (clock_ns is None or abs(clock_ns - frame_ns) <= max_age_ns)


class ObservationKalman:
    """Constant-velocity filter anchored to the latest accepted source frame."""

    def __init__(self, max_gap=0.45):
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.x = self.P = self.stamp = None

    def initialize(self, centers, stamp):
        z = np.asarray(centers, dtype=float).reshape(3, 1)
        if not np.isfinite(z).all() or not math.isfinite(stamp):
            return False
        self.x = np.vstack((z, np.zeros((3, 1))))
        self.P = np.diag([36., 36., 36., 225., 225., 225.])
        self.stamp = stamp
        return True

    def _projection(self, stamp):
        if self.stamp is None or not math.isfinite(stamp):
            return None
        dt = stamp - self.stamp
        if not 0 <= dt <= self.max_gap:
            return None
        transition = np.eye(6)
        transition[:3, 3:] = np.eye(3) * dt
        noise = np.vstack((np.eye(3) * 0.5 * dt**2, np.eye(3) * dt))
        return transition @ self.x, transition @ self.P @ transition.T + (noise @ noise.T) * 450.

    def centers(self, stamp):
        projected = self._projection(stamp)
        return None if projected is None else tuple(projected[0][:3, 0])

    def update(self, centers, stamp, measurement_variance=20.):
        z = np.asarray(centers, dtype=float).reshape(3, 1)
        if (not np.isfinite(z).all() or not math.isfinite(stamp)
                or not math.isfinite(measurement_variance) or measurement_variance <= 0):
            return False
        if self.stamp is None:
            return self.initialize(centers, stamp)
        if stamp <= self.stamp:
            return False
        projected = self._projection(stamp)
        if projected is None:
            return False
        x, covariance = projected
        h = np.eye(3, 6)
        r = np.eye(3) * measurement_variance
        innovation = z - h @ x
        s = h @ covariance @ h.T + r
        if np.any(np.abs(innovation[:, 0]) > np.maximum(70., 4. * np.sqrt(np.diag(s)))):
            return False
        gain = np.linalg.solve(s, h @ covariance).T
        self.x = x + gain @ innovation
        residual = np.eye(6) - gain @ h
        self.P = residual @ covariance @ residual.T + gain @ r @ gain.T
        self.stamp = stamp
        return True

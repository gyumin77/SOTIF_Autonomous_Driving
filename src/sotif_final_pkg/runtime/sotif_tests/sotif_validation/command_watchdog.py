"""Simulation actuator command qualification; no vehicle I/O in this module."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PathLease:
    sequence: int
    observed_at: float
    valid_until: float


@dataclass(frozen=True)
class DriveCommand:
    path_sequence: int
    issued_at: float
    speed: float
    steering: float


class CommandWatchdog:
    """An upstream heartbeat cannot renew the original perception observation."""

    def __init__(self, path_timeout=0.45, command_timeout=0.20,
                 max_speed=0.8, max_steer=0.35):
        self.path_timeout = path_timeout
        self.command_timeout = command_timeout
        self.max_speed = max_speed
        self.max_steer = max_steer
        self.path = None
        self.command = None
        self.last_path_sequence = -1
        self.last_observation = -math.inf

    def offer_path(self, path, now):
        if (path.sequence <= self.last_path_sequence
                or not self.last_observation < path.observed_at <= now < path.valid_until
                or not math.isfinite(path.valid_until)
                or now - path.observed_at >= self.path_timeout):
            return False
        self.last_path_sequence = path.sequence
        self.last_observation = path.observed_at
        self.path = path
        self.command = None
        return True

    def invalidate(self):
        self.path = self.command = None

    def offer_command(self, command, now):
        if (self.path is None or command.path_sequence != self.path.sequence
                or not self.path.observed_at <= command.issued_at <= now < self.path.valid_until
                or now - self.path.observed_at >= self.path_timeout
                or now - command.issued_at >= self.command_timeout
                or (self.command is not None and command.issued_at <= self.command.issued_at)
                or not all(math.isfinite(x) for x in (command.speed, command.steering))
                or not 0.0 <= command.speed <= self.max_speed
                or abs(command.steering) > self.max_steer):
            return False
        self.command = command
        return True

    def output(self, now):
        if (self.path is not None and self.command is not None
                and self.path.observed_at <= self.command.issued_at <= now < self.path.valid_until
                and now - self.path.observed_at < self.path_timeout
                and now - self.command.issued_at < self.command_timeout):
            return self.command.speed, self.command.steering
        return 0.0, 0.0

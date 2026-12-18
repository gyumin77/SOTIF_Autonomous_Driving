"""Independent simulation-only command lease and latched stop."""
from dataclasses import dataclass
import math

from command_watchdog import CommandWatchdog, DriveCommand, PathLease

PERCEPTION_TIMEOUT = .30
STOP_DECEL = 1.
ACCEL = .80
STEER_RATE = .50
PERIOD = .025
MAX_SPEED = .80
MAX_STEER = .10


@dataclass(frozen=True)
class Output:
    speed: float = 0.
    steer: float = 0.
    reason: str = 'DISARMED'


def slew(value, target, amount):
    return min(value + amount, max(value - amount, target))


class SafetySupervisor:
    """Only explicit arm opens an epoch. A fault fences the epoch permanently."""

    def __init__(self):
        self.watchdog = CommandWatchdog(max_speed=MAX_SPEED, max_steer=MAX_STEER)
        self.output = Output()
        self.epoch = 0
        self.armed = False
        self.last_perception = self.last_command = None
        self.armed_at = None
        self.last_tick = None
        self.fault_at = None

    def arm(self, epoch, now):
        if (type(epoch) is not int or epoch <= self.epoch or self.armed
                or self.output.speed != 0. or self.output.steer != 0.
                or not math.isfinite(now) or (self.last_tick is not None and now < self.last_tick)):
            return False
        self.epoch = epoch
        self.armed = True
        self.watchdog.invalidate()
        self.last_perception = self.last_command = None
        self.armed_at = now
        self.fault_at = None
        self.output = Output(reason='ARMED_WAIT')
        return True

    def stop(self, reason, now):
        if self.armed:
            self.armed = False
            self.watchdog.invalidate()
            self.fault_at = now
            self.output = Output(self.output.speed, self.output.steer, reason)

    def offer(self, wire, now):
        if not self.armed or wire.get('epoch') != self.epoch:
            return
        kind = wire.get('kind')
        try:
            if kind == 'perception':
                stamp = float(wire['observed_at'])
                if wire['mode'] == 'LOST':
                    self.stop('LOST', now)
                elif (wire['mode'] != 'NORMAL' or not self.armed_at <= stamp <= now
                      or now - stamp >= PERCEPTION_TIMEOUT):
                    self.stop('INVALID_PERCEPTION', now)
                elif self.last_perception is None or stamp > self.last_perception:
                    self.last_perception = stamp
            elif kind == 'path':
                path = PathLease(**wire['lease'])
                if type(path.sequence) is not int or path.observed_at < self.armed_at:
                    self.stop('INVALID_PATH', now)
                else:
                    self.watchdog.offer_path(path, now)
            elif kind == 'command':
                command = DriveCommand(**wire['lease'])
                if type(command.path_sequence) is not int:
                    self.stop('INVALID_COMMAND', now)
                elif self.watchdog.offer_command(command, now):
                    self.last_command = command.issued_at
            else:
                self.stop('INVALID_INPUT', now)
        except (TypeError, ValueError, KeyError, OverflowError):
            self.stop('INVALID_INPUT', now)

    def fault_reason(self, now):
        path = self.watchdog.path
        if now - (self.last_perception or self.armed_at) >= PERCEPTION_TIMEOUT:
            return 'PERCEPTION_TIMEOUT'
        if (path is None and now - self.armed_at >= self.watchdog.path_timeout
                or path is not None and (now >= path.valid_until
                                         or now - path.observed_at >= self.watchdog.path_timeout)):
            return 'PATH_TIMEOUT'
        if now - (self.last_command or self.armed_at) >= self.watchdog.command_timeout:
            return 'COMMAND_TIMEOUT'
        return None

    def tick(self, now):
        if self.last_tick is not None and now < self.last_tick:
            self.stop('TIME_REVERSAL', self.last_tick)
            return self.output
        dt = PERIOD if self.last_tick is None else min(now - self.last_tick, 2 * PERIOD)
        self.last_tick = now
        if self.armed:
            reason = self.fault_reason(now)
            if reason:
                self.stop(reason, now)
        if self.armed and self.last_perception is not None:
            speed, steer = self.watchdog.output(now)
            reason = 'ACTIVE' if speed else 'ARMED_WAIT'
        else:
            speed, steer, reason = 0., 0., self.output.reason
        step = (ACCEL if speed > self.output.speed else STOP_DECEL) * dt
        self.output = Output(slew(self.output.speed, speed, step),
                             slew(self.output.steer, steer, STEER_RATE * dt), reason)
        return self.output

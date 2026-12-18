"""Simulation-time lane2 evaluation; no control or perception-error attribution."""
import copy
import math

WHEELS = {'front_left_wheel': 'FL', 'front_right_wheel': 'FR',
          'rear_left_wheel': 'RL', 'rear_right_wheel': 'RR'}


def verification_errors(validation):
    errors = []
    if validation.get('lane2_band') not in ('outer_band', 'inner_band'):
        errors.append('lane2 identity unverified')
    for key in ('lane_identity', 'lane_region', 'geometry', 'alignment'):
        check = validation.get(key, {})
        if check.get('verified') is not True or not str(check.get('evidence', '')).strip():
            errors.append(key + ' unverified (requires evidence)')
    return errors


class DepartureTracker:
    def __init__(self, threshold=.3, max_gap=.2):
        if not math.isfinite(threshold) or threshold <= 0 or not math.isfinite(max_gap) or max_gap <= 0:
            raise ValueError('Threshold and maximum observation gap must be finite and positive')
        self.threshold, self.max_gap = threshold, max_gap
        self.start = self.last = self.epoch = self.active = None
        self.events = []
        self.previous_status = None
        self.interrupted_confirmed = False

    def reset(self):
        if self.active:
            if self.active['end_reason'] is None:
                self.active['end_reason'] = 'observation_discontinuity'
            self.interrupted_confirmed = True
        self.start = self.active = None

    def update(self, result, stamp, epoch=0):
        if not math.isfinite(stamp):
            raise ValueError('Nonfinite simulation timestamp')
        discontinuity = (self.last is not None and
                         (epoch != self.epoch or stamp < self.last or stamp-self.last > self.max_gap+1e-9))
        if discontinuity:
            if self.active:
                self.active['end_reason'] = 'observation_discontinuity'
            self.reset()
        if self.epoch is not None and (epoch != self.epoch or stamp < self.last):
            self.interrupted_confirmed = False
        self.last, self.epoch = stamp, epoch
        states = result['lane2_wheel_states']
        unknown = (bool(result['verification_errors']) or set(states) != set(WHEELS.values())
                   or any(s not in ('OUTSIDE', 'INTERSECTS') for s in states.values()))
        outside = sum(s == 'OUTSIDE' for s in states.values())
        duration = 0.
        if unknown or outside != 4:
            if self.active:
                self.active.update(end_stamp_s=stamp, end_reason='wheel_return' if not unknown else 'UNKNOWN')
            self.reset()
            if not unknown and outside != 4:
                self.interrupted_confirmed = False
            status = 'UNKNOWN' if unknown else ('WARNING' if outside else 'PASS')
        elif self.interrupted_confirmed:
            # An unobserved interval cannot prove a return or a fresh episode.
            status = 'UNKNOWN'
        else:
            if self.start is None:
                self.start = stamp
            duration = stamp-self.start
            status = 'PENDING'
            if duration+1e-9 >= self.threshold:
                status = 'FAILURE'
                if self.active is None:
                    self.active = dict(id=len(self.events)+1, epoch=epoch, start_stamp_s=self.start,
                                       failure_stamp_s=stamp, position=copy.deepcopy(result['world_pose']),
                                       wheel_states=copy.deepcopy(states), wheels=copy.deepcopy(result['wheels']),
                                       duration_s=duration, last_outside_stamp_s=stamp,
                                       end_stamp_s=None, end_reason=None, root_cause='UNDETERMINED')
                    self.events.append(self.active)
                self.active.update(duration_s=duration, last_outside_stamp_s=stamp)
        changed = status != self.previous_status
        self.previous_status = status
        result.update(evaluation=status, outside_wheel_count=outside,
                      warning=(0 < outside < 4), departure_duration_s=duration,
                      failure_event_id=self.active['id'] if self.active else None,
                      confirmed_failure_count=len(self.events),
                      departure_update=changed or outside == 4,
                      root_cause='UNDETERMINED')
        return result

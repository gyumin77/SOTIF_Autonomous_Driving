"""V4.10-B2 camera-only shadow preparation and bounded right-side continuation."""
from collections import OrderedDict, deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from curve_search_v48 import EXTENDED_ROWS, ridge_peaks
from core_v46 import H, ROWS, LaneMeasure, _plausible, lane_points_sane
from marking_guard_v46 import MarkingGuard
from partial_policy_v410 import PartialPolicy

JOIN_S = .30
IDENTITY_S = .50
PREP_INTERVAL_S = .075
MASK_TOLERANCE_PX = 32.
CENTER_TOLERANCE_PX = 35.
ASSOCIATION_PX = 26.


@dataclass(frozen=True)
class Observation:
    now: float
    stamp_ns: int
    lane: LaneMeasure
    centers: tuple


def max_difference(first, second):
    return max(abs(a - b) for a, b in zip(first, second))


def maximum_vector_change(first, second):
    return max(max_difference(first.lefts, second.lefts),
               max_difference(first.rights, second.rights))


def observation_time_valid(stamp_ns, now):
    return stamp_ns > 0 and math.isfinite(now)


def valid_bgr(image):
    return (isinstance(image, np.ndarray) and image.shape == (480, 640, 3)
            and image.dtype == np.uint8)


def painted_boundary(peaks, expected, radius, *, partial=False):
    """Fit local ridge evidence independently for one side."""
    initial = np.polyfit(ROWS, expected, 2)
    points = []
    for row, options, prior in zip(EXTENDED_ROWS, peaks, np.polyval(initial, EXTENDED_ROWS)):
        if partial and not 6 <= row <= 174:
            continue
        local = [(abs(x - prior) - min(contrast, 66.) * .10, x)
                 for x, contrast in options if abs(x - prior) <= radius]
        if not local:
            continue
        score, x = min(local)
        if any(abs(other_x - x) >= 14 and other_score <= score + 2
               for other_score, other_x in local):
            continue
        points.append((row, x))
    if len(points) < 8:
        return None
    rows, xs = np.asarray(points).T
    for _ in range(2):
        if len(rows) < 8:
            return None
        coeff = np.polyfit(rows, xs, 2)
        keep = np.abs(xs - np.polyval(coeff, rows)) <= 5.
        rows, xs = rows[keep], xs[keep]
    if len(rows) < 8 or np.ptp(rows) < (90 if partial else 80):
        return None
    # No more than one scan step of extrapolation at the evaluated outer rows.
    if rows.min() > ROWS[0] + 8 or rows.max() < ROWS[-1] - 8:
        return None
    coeff = np.polyfit(rows, xs, 2)
    fit_error = float(np.sqrt(np.mean((xs - np.polyval(coeff, rows)) ** 2)))
    fitted = tuple(float(x) for x in np.polyval(coeff, ROWS))
    if fit_error > (2. if partial else 3.) or max_difference(fitted, expected) > radius:
        return None
    return fitted, fit_error, len(rows)


def measure_pair(image, hint, radius):
    peaks = ridge_peaks(image, 9., EXTENDED_ROWS, True)
    left = painted_boundary(peaks, hint.lefts, radius)
    right = painted_boundary(peaks, hint.rights, radius)
    if left is None or right is None:
        return None
    lefts, rights = left[0], right[0]
    widths = tuple(r - l for l, r in zip(lefts, rights))
    centers = tuple((r + l) / 2 for l, r in zip(lefts, rights))
    if not _plausible(lefts, rights, centers, widths):
        return None
    candidate = LaneMeasure(centers, lefts, rights, widths, 0., 3, 'LOWER_DUAL')
    if not MarkingGuard(image, H, hint.widths)(candidate):
        return None
    return candidate


class PreparedPartial:
    """Shadow state. Normal YOLO authorizes a lane; pixels supply trusted widths."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = OrderedDict()
        self.pending = None
        self.identity = None
        self.last_detection_stamp = 0
        self.last_frame_stamp = 0
        self.last_frame_time = None
        self.last_attempt = None
        self.history = deque(maxlen=3)
        self.latest_dual = None
        self.previous = None
        self.active = False
        self.latched = False

    def reject(self, reason):
        self.active = False
        self.latched = True
        return self.report('UNAVAILABLE', reason)

    def report(self, state, reason, **evidence):
        return dict(state=state, reason=reason, control_eligible=False,
                    history=len(self.history), identity_stamp_ns=(
                        self.identity.stamp_ns if self.identity else None), **evidence)

    def invalidate(self, reason):
        self.reset()
        return self.report('UNAVAILABLE', reason)

    def accept_detection(self, now, stamp_ns, mask, centers):
        if not observation_time_valid(stamp_ns, now) or stamp_ns < self.last_detection_stamp:
            return self.invalidate('detection_time_reversal')
        if stamp_ns == self.last_detection_stamp:
            return self.report('UNAVAILABLE', 'duplicate_detection')
        self.last_detection_stamp = stamp_ns
        if (mask is None or mask.kind != 'YOLO_MASK' or mask.valid_rows != 3
                or not _plausible(mask.lefts, mask.rights, mask.centers, mask.widths)
                or not lane_points_sane(tuple(zip(centers, ROWS)))
                or max_difference(centers, mask.centers) > CENTER_TOLERANCE_PX):
            self.pending = self.identity = None
            self.history.clear()
            self.latest_dual = self.previous = None
            return self.reject('invalid_lane_mask_agreement')
        self.pending = Observation(now, stamp_ns, mask, centers)
        return self.join(now)

    def join(self, now):
        detection = self.pending
        if detection is None or detection.stamp_ns not in self.frames:
            return self.report('UNAVAILABLE', 'waiting_for_exact_camera')
        self.pending = None
        received, image = self.frames[detection.stamp_ns]
        if not (0 <= now - received <= JOIN_S and 0 <= now - detection.now <= JOIN_S):
            return self.report('UNAVAILABLE', 'stale_camera_join')
        observed = measure_pair(image, detection.lane, MASK_TOLERANCE_PX)
        if observed is None:
            return self.report('UNAVAILABLE', 'no_exact_image_agreement')
        if max_difference(observed.centers, detection.centers) > CENTER_TOLERANCE_PX:
            return self.invalidate('contradictory_exact_image_geometry')
        self.identity = Observation(now, detection.stamp_ns, observed, detection.centers)
        return self.report('IMAGE_CONFIRMED', 'exact_camera_detection', camera_receive_age_s=now - received,
                           measured_lefts=observed.lefts, measured_rights=observed.rights)

    @staticmethod
    def fresh(observation, now, stamp_ns, max_age):
        return (observation is not None and 0 <= now - observation.now <= max_age
                and 0 <= stamp_ns - observation.stamp_ns <= max_age * 1e9)

    def observe_dual(self, observed, now, stamp_ns, reason):
        if self.latest_dual is not None and not self.fresh(
                self.latest_dual, now, stamp_ns, PartialPolicy.MAX_GAP):
            self.history.clear()
        self.history.append(observed.widths)
        self.latest_dual = Observation(now, stamp_ns, observed, observed.centers)
        self.previous = (now, stamp_ns, observed.rights)
        self.active = (len(self.history) == 3
                       and float(max(np.ptp(self.history, axis=0))) <= PartialPolicy.MAX_WIDTH_SPREAD)
        self.latched = False
        return self.report('DUAL_SEED', reason, ready=self.active, measured_lefts=observed.lefts,
                           measured_rights=observed.rights, widths=observed.widths)

    def observe_camera(self, now, stamp_ns, image, state, accepted_dual=None):
        if (not observation_time_valid(stamp_ns, now) or stamp_ns < self.last_frame_stamp
                or (self.last_frame_time is not None and now < self.last_frame_time)):
            return self.invalidate('camera_time_reversal')
        if stamp_ns == self.last_frame_stamp:
            return self.report('UNAVAILABLE', 'duplicate_camera')
        if not valid_bgr(image):
            return self.invalidate('invalid_image')
        self.last_frame_stamp, self.last_frame_time = stamp_ns, now
        self.frames[stamp_ns] = (now, image)
        while self.frames and (len(self.frames) > 12 or now - next(iter(self.frames.values()))[0] > JOIN_S):
            self.frames.popitem(last=False)
        joined = self.join(now) if self.pending and self.pending.stamp_ns == stamp_ns else None
        if accepted_dual is not None:
            self.last_attempt = now
            result = self.observe_dual(accepted_dual, now, stamp_ns, 'authoritative_dual')
        elif self.last_attempt is not None and now - self.last_attempt < PREP_INTERVAL_S:
            result = self.report('SKIPPED', 'preparation_interval')
        else:
            self.last_attempt = now
            result = self.measure(now, stamp_ns, image, state)
        if joined:
            result['join'] = joined
        return result

    def measure(self, now, stamp_ns, image, state):
        if state == 'NORMAL' and self.fresh(self.identity, now, stamp_ns, IDENTITY_S):
            prior = self.identity.lane
            if self.fresh(self.latest_dual, now, stamp_ns, PartialPolicy.MAX_GAP):
                prior = self.latest_dual.lane
            observed = measure_pair(image, prior, ASSOCIATION_PX)
            if (observed is not None
                    and maximum_vector_change(observed, self.identity.lane) <= MASK_TOLERANCE_PX):
                return self.observe_dual(observed, now, stamp_ns, 'normal_visual_dual')
        if self.latest_dual is None:
            return self.report('UNAVAILABLE', 'no_dual_seed')
        if self.latched:
            return self.report('UNAVAILABLE', 'requires_new_dual')
        if not self.fresh(self.latest_dual, now, stamp_ns, PartialPolicy.MAX_DUAL_AGE):
            return self.reject('dual_age_expired')
        if not self.active:
            return self.reject('insufficient_or_unstable_dual_history')
        previous_now, previous_stamp, expected = self.previous
        if not (0 < now - previous_now <= PartialPolicy.MAX_GAP
                and 0 < stamp_ns - previous_stamp <= PartialPolicy.MAX_GAP * 1e9):
            return self.reject('observation_gap_or_order')
        peaks = ridge_peaks(image, 9., EXTENDED_ROWS, True)
        observed = painted_boundary(peaks, expected, ASSOCIATION_PX, partial=True)
        if observed is None:
            return self.reject('no_right_evidence')
        right, residual, support = observed
        guard = MarkingGuard(image, H)
        if any(len(guard.junctions(right, side)) >= 2 for side in ('left', 'right')):
            return self.reject('box_junction_right')
        widths = self.latest_dual.lane.widths
        left = tuple(r - w for r, w in zip(right, widths))
        centers = tuple((l + r) / 2 for l, r in zip(left, right))
        if not lane_points_sane(tuple(zip(centers, ROWS))):
            return self.reject('invalid_inferred_center')
        self.previous = (now, stamp_ns, right)
        return self.report('PARTIAL_TRACKING', 'continued_right_frozen_dual_width',
                           rights=right, inferred_lefts=left, inferred_centers=centers, widths=widths,
                           left_outside_bev=any(x < 0 or x >= 640 for x in left),
                           width_spread_px=np.ptp(self.history, axis=0).tolist(),
                           dual_age_s=now - self.latest_dual.now,
                           source_dual_age_s=(stamp_ns - self.latest_dual.stamp_ns) * 1e-9,
                           fit_rmse_px=residual, support=support)

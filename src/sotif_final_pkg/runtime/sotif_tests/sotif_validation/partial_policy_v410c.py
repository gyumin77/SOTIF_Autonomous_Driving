"""V4.10-C offline experiment for side association and exact search-frame coverage."""
from core_v46 import H, ROWS, lane_points_sane
from curve_search_v48 import EXTENDED_ROWS, ridge_peaks
from marking_guard_v46 import MarkingGuard
from partial_policy_v410 import PartialPolicy
from partial_policy_v410b2 import ASSOCIATION_PX, PreparedPartial, painted_boundary

import numpy as np


class BilateralPartial(PreparedPartial):
    """Continue one measured side in a segment. A new dual can unlock the side."""

    def reset(self):
        super().reset()
        self.partial_side = None

    def observe_dual(self, observed, now, stamp_ns, reason):
        self.partial_side = None
        return super().observe_dual(observed, now, stamp_ns, reason)

    def observe_camera(self, now, stamp_ns, image, state, accepted_dual=None, original_searched=False):
        # A search callback has the original candidate/no-candidate evidence on
        # this exact image. Schedule the shadow fit there once NORMAL is over.
        if original_searched and state != 'NORMAL':
            self.last_attempt = None
        return super().observe_camera(now, stamp_ns, image, state, accepted_dual)

    def measure(self, now, stamp_ns, image, state):
        if state == 'NORMAL':
            baseline = super().measure(now, stamp_ns, image, state)
            if baseline['state'] == 'DUAL_SEED':
                return baseline
            if baseline['state'] == 'PARTIAL_TRACKING':
                if self.partial_side == 'left':
                    return self.reject('left_side_requires_dual')
                self.partial_side = 'right'
            return baseline
        if self.latest_dual is None:
            return self.report('UNAVAILABLE', 'no_dual_seed')
        if self.latched:
            return self.report('UNAVAILABLE', 'requires_new_dual')
        if not self.fresh(self.latest_dual, now, stamp_ns, PartialPolicy.MAX_DUAL_AGE):
            return self.reject('dual_age_expired')
        if not self.active:
            return self.reject('insufficient_or_unstable_dual_history')
        prev_time, prev_stamp, expected_right = self.previous
        if not (0 < now - prev_time <= PartialPolicy.MAX_GAP
                and 0 < stamp_ns - prev_stamp <= PartialPolicy.MAX_GAP * 1e9):
            return self.reject('observation_gap_or_order')
        widths = self.latest_dual.lane.widths
        expected_left = tuple(r - w for r, w in zip(expected_right, widths))
        peaks = ridge_peaks(image, 9., EXTENDED_ROWS, True)
        observed = {
            side: painted_boundary(peaks, expected, ASSOCIATION_PX, partial=True)
            for side, expected in (('left', expected_left), ('right', expected_right))
            if self.partial_side in (None, side)}
        if self.partial_side is None and all(observed.values()):
            return self.reject('requires_dual_arbitration')
        side = next((k for k, v in observed.items() if v), None)
        if side is None:
            return self.reject('no_associated_boundary')
        points, residual, support = observed[side]
        guard = MarkingGuard(image, H)
        if any(len(guard.junctions(points, direction)) >= 2 for direction in ('left', 'right')):
            return self.reject('box_junction_' + side)
        if side == 'right':
            left = tuple(r - w for r, w in zip(points, widths))
            right = points
            coordinates = dict(rights=right, inferred_lefts=left,
                               left_outside_bev=any(x < 0 or x >= 640 for x in left))
        else:
            left = points
            right = tuple(l + w for l, w in zip(points, widths))
            coordinates = dict(measured_lefts=left, inferred_rights=right,
                               right_outside_bev=any(x < 0 or x >= 640 for x in right))
        centers = tuple((l + r) / 2 for l, r in zip(left, right))
        if not lane_points_sane(tuple(zip(centers, ROWS))):
            return self.reject('invalid_inferred_center')
        self.partial_side = side
        self.previous = (now, stamp_ns, right)
        return self.report('PARTIAL_TRACKING', 'continued_' + side + '_frozen_dual_width',
                           **coordinates, measured_side=side, inferred_centers=centers, widths=widths,
                           width_spread_px=np.ptp(self.history, axis=0).tolist(),
                           dual_age_s=now - self.latest_dual.now,
                           source_dual_age_s=(stamp_ns - self.latest_dual.stamp_ns) * 1e-9,
                           fit_rmse_px=residual, support=support)

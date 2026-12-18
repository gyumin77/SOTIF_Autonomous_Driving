"""V4.11 camera-only evidence across near and far regions."""
from dataclasses import dataclass

import cv2
import numpy as np

from curve_search_v48 import VISIBLE
from core_v46 import H, H_INV, ROI_START, ROWS, LaneMeasure, _plausible
from marking_guard_v46 import MarkingGuard
from partial_policy_v410 import PartialPolicy

METHODS = ('lower', 'expanded', 'multiscale', 'perspective', 'temporal')
NEAR_ROWS = tuple(range(308, 473, 8))
FAR_ROWS = tuple(range(164, 301, 8))
EVAL_ROWS = np.asarray(ROWS) + ROI_START
WIDTH = 640
RADIUS = 26
MIN_CONTRAST = 9.


@dataclass(frozen=True)
class Side:
    kind: str
    xs: tuple = ()
    rows: tuple = ()
    residual: float | None = None
    extrapolation_px: float | None = None
    visible_search_fraction: float = 0.


def strip_rows(img, rows, method, expected):
    if method == 'perspective':
        # At each projected distance, use the *native* horizontal sensor
        # samples. A fixed-width BEV ridge maps to a depth-dependent camera width.
        coordinates = np.stack((expected, rows), axis=1).astype(np.float32)
        projected = cv2.perspectiveTransform(coordinates[None, :, :], H_INV)[0]
        native_x = np.round(projected[:, 0]).astype(int)
        native_y = np.round(projected[:, 1]).astype(int)
        offsets = np.arange(-52, 53)
        xs = native_x[:, None] + offsets
        ys = np.broadcast_to(native_y[:, None], xs.shape)
        sampled = cv2.remap(img, xs.astype(np.float32), ys.astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = (xs >= 0) & (xs < img.shape[1]) & (ys >= 0) & (ys < img.shape[0])
        return sampled.astype(float), valid, xs, ys
    bev = cv2.warpPerspective(img, H, (WIDTH, 480))
    smooth = cv2.GaussianBlur(bev, (5, 5), 0)
    levels = np.array([smooth[y - 2:y + 3].mean(axis=0) for y in rows])
    return levels, VISIBLE[rows].astype(bool), None, None


def contrast_row(row, valid, widths):
    scores = np.full(row.shape, -np.inf)
    for width in widths:
        physical = (valid[width:-width] & valid[:-2 * width] & valid[2 * width:])
        margin = row[width:-width] - np.maximum(row[:-2 * width], row[2 * width:])
        scores[width:-width] = np.maximum(scores[width:-width], np.where(physical, margin, -np.inf))
    return scores


def point_candidates(levels, valid, expected, rows, widths, native_x, native_y):
    sample_points = []
    supported = 0
    for index, (row, mask, guess) in enumerate(zip(levels, valid, expected)):
        scores = contrast_row(row, mask, widths)
        if native_x is None:
            xs = np.arange(WIDTH)
            depths = np.full(WIDTH, rows[index])
        else:
            native = np.stack([native_x[index], native_y[index]], axis=1).astype(np.float32)
            xy = cv2.perspectiveTransform(native[None], H)[0]
            xs, depths = xy.T
        close = (np.abs(xs - guess) <= RADIUS) & (np.abs(depths - rows[index]) <= 4.)
        if (close & np.isfinite(scores)).any():
            supported += 1
        eligible = np.flatnonzero(close & (scores >= MIN_CONTRAST))
        if not len(eligible):
            continue
        ranking = np.abs(xs[eligible] - guess) - .12 * np.minimum(scores[eligible], 66.)
        best = np.argmin(ranking)
        x = xs[eligible[best]]
        if np.any((np.abs(xs[eligible] - x) >= 14.) & (ranking <= ranking[best] + 2.)):
            continue
        sample_points.append((rows[index], x))
    return np.asarray(sample_points).reshape(-1, 2), supported / len(rows)


def observe_side(img, anchors, method):
    rows = np.asarray(NEAR_ROWS if method == 'lower' else FAR_ROWS + NEAR_ROWS)
    # Linear endpoint extension avoids unconstrained high-curvature extrapolation
    # of the localization prior. The output fit is determined by image evidence.
    expected = np.interp(rows, EVAL_ROWS, anchors)
    far = rows < EVAL_ROWS[0]
    near = rows > EVAL_ROWS[-1]
    expected[far] = anchors[0] + (rows[far] - EVAL_ROWS[0]) * (anchors[1] - anchors[0]) / 60.
    expected[near] = anchors[-1] + (rows[near] - EVAL_ROWS[-1]) * (anchors[-1] - anchors[-2]) / 60.
    levels, valid, native_x, native_y = strip_rows(img, rows, method, expected)
    widths = (4, 7, 11) if method == 'perspective' else (
        (6, 9, 12, 16) if method in ('multiscale', 'temporal') else (12,))
    points, fraction = point_candidates(levels, valid, expected, rows, widths, native_x, native_y)
    if len(points) < 8:
        return Side('out_of_view' if fraction < .35 else 'insufficient_paint',
                    rows=tuple(int(y) for y in points[:, 0]), visible_search_fraction=fraction)
    y, x = points.T
    for _ in range(2):
        coef = np.polyfit((y - ROI_START) / 90., x, 2)
        residuals = np.abs(x - np.polyval(coef, (y - ROI_START) / 90.))
        keep = residuals <= 5.
        y, x = y[keep], x[keep]
        if len(y) < 8 or np.ptp(y) < 80:
            return Side('insufficient_span', rows=tuple(map(int, y)), visible_search_fraction=fraction)
    coef = np.polyfit((y - ROI_START) / 90., x, 2)
    residual = float(np.sqrt(np.mean((x - np.polyval(coef, (y - ROI_START) / 90.)) ** 2)))
    extrapolation = float(max(0., y.min() - EVAL_ROWS[0], EVAL_ROWS[-1] - y.max()))
    if extrapolation > 8:
        return Side('far_or_near_only', rows=tuple(map(int, y)), residual=residual,
                    extrapolation_px=extrapolation, visible_search_fraction=fraction)
    xs = np.polyval(coef, np.asarray(ROWS) / 90.)
    if residual > 3. or np.max(np.abs(xs - anchors)) > RADIUS:
        return Side('geometric_rejection', rows=tuple(map(int, y)), residual=residual,
                    visible_search_fraction=fraction)
    for px, py in zip(xs, EVAL_ROWS):
        if not 12 <= px < 627 or not VISIBLE[py, int(round(px))]:
            return Side('outside_evaluation_rows', rows=tuple(map(int, y)), residual=residual,
                        visible_search_fraction=fraction)
    return Side('measured', tuple(map(float, xs)), tuple(map(int, y)), residual,
                extrapolation, fraction)


class VisibilityProbe:
    """Image-only comparison. Estimates never become control observations."""

    def __init__(self, method):
        self.method = method
        self.last = {}
        self.duals = []
        self.last_stamp = None
        self.last_partial = None

    def reset(self):
        self.last.clear()
        self.duals.clear()
        self.last_stamp = None
        self.last_partial = None

    def run(self, image, anchor, now, stamp, normal=False):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.reset()
            return dict(state='LOST', reason='nonmonotonic_source', control_eligible=False)
        self.last_stamp = stamp
        if anchor is None or image is None:
            return dict(state='LOST', reason='no_lane_prior_or_camera', control_eligible=False)
        mono = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        measured = {}
        for name, xs in (('left', anchor.lefts), ('right', anchor.rights)):
            prior = np.asarray(xs)
            if self.method == 'temporal' and name in self.last:
                previous_now, previous_stamp, previous_xs = self.last[name]
                if (0 < now - previous_now <= PartialPolicy.MAX_GAP and
                        0 < stamp - previous_stamp <= PartialPolicy.MAX_GAP * 1e9 and
                        np.max(np.abs(prior - previous_xs)) <= RADIUS):
                    prior = .75 * np.asarray(previous_xs) + .25 * prior
            measured[name] = observe_side(mono, prior, self.method)
        result = dict(state='NORMAL' if normal else 'LOST', evidence='unavailable',
                      control_eligible=False, **{side: vars(obs) for side, obs in measured.items()})
        previous = self.last.copy()
        observed = {name: obs for name, obs in measured.items() if obs.kind == 'measured'}
        if not observed:
            self.last_partial = None
            return result
        guard = MarkingGuard(image, H, anchor.widths)
        for name, obs in list(observed.items()):
            if any(len(guard.junctions(obs.xs, side)) >= 2 for side in ('left', 'right')):
                del observed[name]
                result[name] = dict(result[name], kind='marking_rejected')
            else:
                self.last[name] = (now, stamp, obs.xs)
        if len(observed) == 2:
            left, right = observed['left'].xs, observed['right'].xs
            widths = tuple(r - l for l, r in zip(left, right))
            center = tuple((l + r) / 2 for l, r in zip(left, right))
            pair = LaneMeasure(center, left, right, widths, 0., 3, 'LOWER_DUAL')
            if (_plausible(left, right, center, widths)
                    and max(abs(w - a) for w, a in zip(widths, anchor.widths)) <= 42.
                    and guard(pair)):
                recent = [x for x in self.duals if now - x[0] <= PartialPolicy.MAX_DUAL_AGE
                          and stamp - x[1] <= PartialPolicy.MAX_DUAL_AGE * 1e9]
                if recent and (now - recent[-1][0] > PartialPolicy.MAX_GAP
                               or stamp - recent[-1][1] > PartialPolicy.MAX_GAP * 1e9
                               or max(abs(a - b) for a, b in zip(center, recent[-1][3])) > 15.):
                    recent = []
                self.duals = [*recent[-2:], (now, stamp, widths, center)]
                self.last_partial = 'either' if len(self.duals) == 3 else None
                if not normal and len(self.duals) == 3:
                    result['state'] = 'TRACKING'
                result.update(
                              evidence='dual_candidate', centers=center,
                              width_history=len(self.duals))
            else:
                result['evidence'] = 'dual_geometry_rejected'
            return result
        if len(observed) != 1:
            return result
        side, boundary = next(iter(observed.items()))
        result['evidence'] = side + '_only'
        if len(self.duals) != 3 or self.last_partial not in (side, 'either') or side not in previous:
            self.last_partial = None
            return result
        previous_now, previous_stamp, previous_xs = previous[side]
        if (not 0 < now - previous_now <= PartialPolicy.MAX_GAP
                or not 0 < stamp - previous_stamp <= PartialPolicy.MAX_GAP * 1e9
                or max(abs(a - b) for a, b in zip(boundary.xs, previous_xs)) > RADIUS):
            self.last_partial = None
            return result
        last_time, last_stamp, width, _ = self.duals[-1]
        age, source_age = now - last_time, (stamp - last_stamp) * 1e-9
        spread = np.ptp([item[2] for item in self.duals], axis=0)
        if not (0 < age <= PartialPolicy.MAX_DUAL_AGE and 0 < source_age <= PartialPolicy.MAX_DUAL_AGE
                and max(spread) <= PartialPolicy.MAX_WIDTH_SPREAD and boundary.residual <= 2.):
            self.last_partial = None
            return result
        self.last_partial = side
        if not normal:
            result['state'] = 'PARTIAL_TRACKING'
        sign = 1 if side == 'left' else -1
        inferred = [x + sign * w for x, w in zip(boundary.xs, width)]
        result.update(evidence='partial_hypothesis', measured_side=side, inferred=inferred,
                      centers=[(x + y) / 2 for x, y in zip(boundary.xs, inferred)],
                      inference_outside=any(not 0 <= px < WIDTH for px in inferred),
                      uncertainty=dict(width_spread_px=spread.tolist(), fit_rmse_px=boundary.residual,
                                       dual_age_wall_s=age, dual_age_source_s=source_age,
                                       calibrated=False))
        return result

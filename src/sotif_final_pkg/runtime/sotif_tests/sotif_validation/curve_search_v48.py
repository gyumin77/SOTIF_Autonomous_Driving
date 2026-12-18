"""Experimental image-only dual-boundary fit with sampled longitudinal ridges."""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lane_tracking_v43_blackout"))
from core_v46 import H, ROWS, ROI_START, LaneMeasure, _plausible, validate_camera_shape


@dataclass(frozen=True)
class Boundary:
    xs: tuple
    coverage: int
    deviation: float
    residual: float


SAMPLE_ROWS = np.arange(6, 175, 8)
EXTENDED_ROWS = np.arange(-58, 175, 8)
VISIBLE = cv2.warpPerspective(np.ones((480, 640), dtype=np.uint8), H, (640, 480),
                              flags=cv2.INTER_NEAREST)


def ridge_peaks(image, min_contrast, sample_rows, check_visibility):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bev = cv2.warpPerspective(gray, H, (640, 480))
    smooth = cv2.GaussianBlur(bev, (5, 5), 0).astype(np.float32)
    rows = sample_rows + ROI_START
    levels = np.array([smooth[y - 2:y + 3].mean(axis=0) for y in rows])
    contrast = np.zeros_like(levels)
    contrast[:, 12:-12] = levels[:, 12:-12] - np.maximum(levels[:, :-24], levels[:, 24:])
    if check_visibility:
        visible = VISIBLE[rows]
        contrast[:, 12:-12] *= visible[:, :-24] * visible[:, 24:]
    result = []
    for row in contrast:
        xs = np.flatnonzero((row >= min_contrast) &
                            (row == cv2.dilate(row[None, :], np.ones((1, 9), np.uint8))[0]))
        peaks = []
        for index in xs[np.argsort(row[xs])[::-1]]:
            if all(abs(index - chosen[0]) >= 6 for chosen in peaks):
                peaks.append((int(index), float(row[index])))
        result.append(peaks)
    return result


def trace(peaks, prior, seed_index, seed, direction):
    points = [(seed_index, seed)]
    for index in range(seed_index + direction, len(peaks) if direction > 0 else -1, direction):
        previous, x = points[-1]
        steps = abs(index - previous)
        if steps > 6:
            break
        slope = (prior[index] - prior[previous]) / steps
        if len(points) > 1:
            before, x_before = points[-2]
            slope = (x - x_before) / abs(previous - before)
        expected = x + float(np.clip(slope, -9, 9)) * steps
        options = [(value, strength) for value, strength in peaks[index]
                   if abs(value - expected) <= 6 + 3 * steps]
        if options:
            chosen, _ = min(options, key=lambda item: abs(item[0] - expected) - min(item[1], 60) * .025)
            points.append((index, chosen))
    return points[1:]


def fit_boundary(points, expected, sample_rows):
    ys = np.array([sample_rows[index] for index, x in points])
    xs = np.array([x for index, x in points])
    if len(xs) < 8 or np.ptp(ys) < 102 or len(set(ys // 60)) < 3:
        return None
    scaled = (ys - 90) / 90
    coeff = np.polyfit(scaled, xs, 2)
    residual = np.abs(xs - np.polyval(coeff, scaled))
    keep = residual <= 7.
    if keep.sum() < 8 or np.ptp(ys[keep]) < 102 or len(set(ys[keep] // 60)) < 3:
        return None
    linear = np.polyfit(scaled[keep], xs[keep], 1)
    if np.mean(np.abs(xs[keep] - np.polyval(linear, scaled[keep]))) < 3.0:
        coeff = linear
    else:
        coeff = np.polyfit(scaled[keep], xs[keep], 2)
        if abs(coeff[0]) > 54:
            return None
    row_x = np.polyval(coeff, (np.asarray(ROWS) - 90) / 90)
    if np.any(np.abs(np.diff(row_x)) > .85 * 60) or np.any(np.abs(row_x - expected) > 72):
        return None
    return Boundary(tuple(row_x), int(keep.sum()), float(np.mean(np.abs(row_x - expected))),
                    float(np.mean(np.abs(xs[keep] - np.polyval(coeff, scaled[keep])))))


def boundary_hypotheses(peaks, expected, sample_rows):
    prior = np.interp(sample_rows, ROWS, expected)
    prior = np.where(sample_rows < ROWS[0],
                     expected[0] + (sample_rows - ROWS[0]) * (expected[1] - expected[0]) / 60., prior)
    nearby = [[p for p in candidates if abs(p[0] - guess) <= 72]
              for candidates, guess in zip(peaks, prior)]
    hypotheses = []
    seen = set()
    for i in np.flatnonzero((sample_rows >= 38) & (sample_rows <= 126))[::3]:
        seeds = sorted(nearby[i], key=lambda p: abs(p[0] - prior[i]) - min(p[1], 60) * .3)[:4]
        for seed, _ in seeds:
            points = (trace(nearby, prior, i, seed, -1) + [(i, seed)] +
                      trace(nearby, prior, i, seed, 1))
            key = tuple(sorted(points))
            if key in seen:
                continue
            seen.add(key)
            candidate = fit_boundary(points, expected, sample_rows)
            if candidate is not None:
                hypotheses.append(candidate)
    return hypotheses


def search_curve(image, anchor, min_contrast=9., candidate_guard=None, diagnostics=None,
                 extended_view=False):
    """Require paired, longitudinally observed boundaries near the tracked lane."""
    if diagnostics is None:
        diagnostics = Counter()
    if anchor is None or not validate_camera_shape(image):
        return None
    sample_rows = EXTENDED_ROWS if extended_view else SAMPLE_ROWS
    peaks = ridge_peaks(image, min_contrast, sample_rows, extended_view)
    lefts = boundary_hypotheses(peaks, anchor.lefts, sample_rows)
    rights = boundary_hypotheses(peaks, anchor.rights, sample_rows)
    if not lefts or not rights:
        diagnostics['curve_insufficient_longitudinal_evidence'] += 1
    candidates = []
    for left in lefts:
        for right in rights:
            widths = tuple(r - l for l, r in zip(left.xs, right.xs))
            centers = tuple((l + r) / 2 for l, r in zip(left.xs, right.xs))
            if not _plausible(left.xs, right.xs, centers, widths):
                diagnostics['curve_geometry'] += 1
                continue
            differences = np.abs(np.asarray(widths) - anchor.widths)
            if max(differences) > 42:
                diagnostics['curve_anchor_width'] += 1
                continue
            if np.max(np.abs(np.diff(widths))) > .38 * 60:
                diagnostics['curve_orientation'] += 1
                continue
            support = min(left.coverage, right.coverage)
            score = (5. * support - np.mean(differences) - .24 * (left.deviation + right.deviation)
                     - 2. * (left.residual + right.residual))
            lane = LaneMeasure(centers, left.xs, right.xs, widths,
                               min(.94, .70 + support / 110.), 3, 'LOWER_DUAL')
            if candidate_guard is None or candidate_guard(lane):
                candidates.append((score, lane))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return None
    score, best = candidates[0]
    for other_score, other in candidates[1:]:
        if score - other_score > 9.:
            break
        if abs(other.centers[1] - best.centers[1]) > 35:
            diagnostics['curve_ambiguous'] += 1
            return None
    return best

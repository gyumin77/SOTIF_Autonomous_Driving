"""Curvature refinement of an independently validated dual-boundary candidate."""
from dataclasses import replace

import numpy as np

from curve_search_v48 import EXTENDED_ROWS, ridge_peaks
from core_v46 import ROWS, _plausible


def associated_points(peaks, border):
    slope_near = (border[2] - border[1]) / 60.
    slope_far = (border[1] - border[0]) / 60.
    found = []
    for y, options in zip(EXTENDED_ROWS, peaks):
        expected = (border[0] + slope_far * (y - ROWS[0]) if y < ROWS[0] else
                    border[2] + slope_near * (y - ROWS[2]) if y > ROWS[2] else
                    np.interp(y, ROWS, border))
        local = [(x, contrast) for x, contrast in options if abs(x - expected) <= 15.]
        if local:
            x, _ = min(local, key=lambda pair: abs(pair[0] - expected) - min(pair[1], 60.) * .045)
            found.append((y, x))
    return np.array(found, dtype=float).reshape((-1, 2))


def enough(points, span):
    return len(points) >= 6 and np.ptp(points[:, 0]) >= span and len(set(points[:, 0] // 60)) >= 2


def basis(ys, side):
    t = (ys - 90.) / 90.
    one, zero = np.ones(len(ys)), np.zeros(len(ys))
    if side == 0:
        return np.column_stack((one, t, zero, zero, t * t))
    return np.column_stack((zero, zero, one, t, t * t))


def refine(image, lane, anchor, *, min_contrast=9., candidate_guard=None, diagnostics=None):
    """Share curvature only when both sides retain observed longitudinal support."""
    if lane is None or anchor is None or lane.kind not in ('LOWER_DUAL', 'GLOBAL_DUAL'):
        return lane
    peaks = ridge_peaks(image, min_contrast, EXTENDED_ROWS, True)
    left = associated_points(peaks, lane.lefts)
    right = associated_points(peaks, lane.rights)
    if not (enough(left, 64.) and enough(right, 64.) and
            max(np.ptp(left[:, 0]), np.ptp(right[:, 0])) >= 102.):
        if diagnostics is not None:
            diagnostics['refine_insufficient_support'] += 1
        return lane
    n_left = len(left)
    matrix = np.vstack((basis(left[:, 0], 0), basis(right[:, 0], 1)))
    pixels = np.concatenate((left[:, 1], right[:, 1]))
    coefficients = np.linalg.lstsq(matrix, pixels, rcond=None)[0]
    keep = np.abs(pixels - matrix @ coefficients) <= 6.
    if not enough(left[keep[:n_left]], 64.) or not enough(right[keep[n_left:]], 64.):
        if diagnostics is not None:
            diagnostics['refine_inlier_support'] += 1
        return lane
    matrix, pixels = matrix[keep], pixels[keep]
    coefficients = np.linalg.lstsq(matrix, pixels, rcond=None)[0]
    straight = np.linalg.lstsq(matrix[:, :4], pixels, rcond=None)[0]
    curved_residual = np.mean(np.abs(pixels - matrix @ coefficients))
    straight_residual = np.mean(np.abs(pixels - matrix[:, :4] @ straight))
    if straight_residual - curved_residual < .8 or abs(coefficients[-1]) > 40.:
        if diagnostics is not None:
            diagnostics['refine_curve_not_supported'] += 1
        return lane
    lefts, rights = [tuple(basis(np.asarray(ROWS), side) @ coefficients) for side in (0, 1)]
    widths = tuple(r - l for l, r in zip(lefts, rights))
    centers = tuple((l + r) / 2. for l, r in zip(lefts, rights))
    tolerance = 42 if lane.kind == 'LOWER_DUAL' else 48
    if (not _plausible(lefts, rights, centers, widths)
            or any(abs(w - old) > tolerance for w, old in zip(widths, anchor.widths))
            or max(abs(a - b) for a, b in zip(lefts + rights, lane.lefts + lane.rights)) > 15.):
        if diagnostics is not None:
            diagnostics['refine_geometry_rejected'] += 1
        return lane
    refined = replace(lane, lefts=lefts, rights=rights, widths=widths, centers=centers)
    if candidate_guard is not None and not candidate_guard(refined):
        return lane
    if diagnostics is not None:
        diagnostics['refine_accepted'] += 1
    return refined

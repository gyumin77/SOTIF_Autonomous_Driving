"""Deterministic camera-only image perturbations. Input/output are uint8 HxWx3 RGB.

IMPORTANT: brightness_pct is an image gain, not calibrated lux or guaranteed
road-region luminance. Shadow overlap requires independent left/right ground-truth
masks aligned to the same image, not YOLO inference masks.
"""
import numpy as np


class MissingReferenceMasks(ValueError):
    pass


def _gain_color(img, color):
    if color == "white":
        return img
    gains = {"yellow": (1.10, 1.02, 0.83), "cool_white": (0.88, 0.99, 1.13)}
    if color not in gains:
        raise ValueError("Unsupported color: " + str(color))
    result = img * np.asarray(gains[color], dtype=np.float32)
    # Match scene-average Rec.709 luminance before/after tint (before clipping).
    ycoef = np.array([0.2126, 0.7152, 0.0722], np.float32)
    before = (img.mean(axis=(0, 1)) * ycoef).sum()
    after = (result.mean(axis=(0, 1)) * ycoef).sum()
    return result * (before / after if after > 1e-7 else 1.0)


def _shadow(img, case, masks):
    if masks is None:
        raise MissingReferenceMasks("Shadow case requires aligned, independent left/right/road ground-truth masks")
    if any(k not in masks for k in ("left", "right", "road")):
        raise MissingReferenceMasks("Mask bundle requires left, right, road")
    h, w, _ = img.shape
    left, right, road = (np.asarray(masks[k], dtype=bool) for k in ("left", "right", "road"))
    if any(arr.shape != (h, w) for arr in (left, right, road)):
        raise MissingReferenceMasks("Reference mask dimensions must match camera image")
    if not left.any() or not right.any() or not road.any() or (left & right).any():
        raise MissingReferenceMasks("Incomplete/overlapping reference lane masks")

    # A slanted shadow band is positioned so that its intersection with the
    # target reference lane contains the specified fraction of lane pixels.
    # This is a simplified image perturbation, not a photorealistic shadow.
    ys, xs = np.indices((h, w))
    scores = ys.astype(np.float32) + 0.13 * xs
    leftx = float(np.median(np.where(left)[1])); rightx = float(np.median(np.where(right)[1]))
    if leftx >= rightx:
        raise MissingReferenceMasks("Left/right lane order invalid in image")
    boundary = (leftx + rightx) / 2.0
    coverage = float(case["occlusion_pct"]) / 100.0
    side = case["shadow_side"]
    active = np.zeros((h, w), dtype=bool)
    for side_name, lane in (("left", left), ("right", right)):
        if side not in (side_name, "both"):
            continue
        vals = scores[lane]
        threshold = np.quantile(vals, 1.0 - coverage)
        region = (scores >= threshold)
        region &= (xs < boundary) if side_name == "left" else (xs >= boundary)
        actual = np.count_nonzero(region & lane) / np.count_nonzero(lane)
        if abs(actual - coverage) > 0.05:
            raise MissingReferenceMasks(f"Requested {coverage:.0%} coverage, got {actual:.1%}; frame invalid")
        active |= region

    # Only apply shadow to the road and its marking pixels; do not darken sky.
    road_and_lanes = road | left | right
    active &= road_and_lanes
    result = img.copy()
    result[active] *= 0.65   # 35% nominal road signal attenuation

    # Adjust reference lane brightness toward the mean shaded road brightness.
    # This targets contrast retention in the defined reference road region.
    # It is a first-order synthetic imaging model; measured contrast must be
    # verified and unacceptable frames treated as invalid.
    lane_active = active & (left | right)
    road_active = active & road & ~(left | right)
    if lane_active.any() and road_active.any():
        luma_coeff = np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float32)
        road_y = float(np.mean(result[road_active] @ luma_coeff))
        lane_y = float(np.mean(result[lane_active] @ luma_coeff))
        # Original (already illumination-adjusted) lane-road contrast computed
        # on the same pixels before shadow attenuation.
        road_before = float(np.mean(img[road_active] @ luma_coeff))
        lane_before = float(np.mean(img[lane_active] @ luma_coeff))
        c_before = abs(lane_before - road_before) / max(lane_before + road_before, 1e-6)
        target_c = c_before * (float(case["contrast_retention_pct"]) / 100.0)
        if lane_before >= road_before:
            desired_lane_y = road_y * (1.0 + target_c) / max(1.0 - target_c, 1e-6)
        else:
            desired_lane_y = road_y * (1.0 - target_c) / (1.0 + target_c)
        result[lane_active] += desired_lane_y - lane_y
    return result


def _glare(img, case):
    side = case["glare_side"]
    if side == "none":
        return img
    xcenters = {"left": 0.25, "center": 0.5, "right": 0.75}
    if side not in xcenters:
        raise ValueError("Unknown glare side")
    h, w, _ = img.shape
    # The original glare occupied the TOP row (y=0.20); preserve it exactly.
    # New positions change only the gaussian center, not brightness/strength/size.
    ycenters = {'top': 0.20, 'middle': 0.50, 'bottom': 0.80}
    row = case.get('glare_row', 'top')
    if row not in ycenters:
        raise ValueError('Unknown glare row: ' + str(row))
    x = (np.arange(w, dtype=np.float32) / max(w - 1, 1) - xcenters[side]) / 0.18
    y = (np.arange(h, dtype=np.float32) / max(h - 1, 1) - ycenters[row]) / 0.24
    alpha = float(case["glare_alpha"]) * np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2))
    return img * (1.0 - alpha[:, :, None]) + 255.0 * alpha[:, :, None]


def apply_environment(rgb, case, masks=None):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB HxWx3 image")
    result = rgb.astype(np.float32) * (float(case["brightness_pct"]) / 100.0)
    result = _gain_color(result, case["color"])
    if case["shadow_side"] != "none":
        result = _shadow(result, case, masks)
    result = _glare(result, case)
    return np.clip(result, 0, 255).astype(np.uint8)

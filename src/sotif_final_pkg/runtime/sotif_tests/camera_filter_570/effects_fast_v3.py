"""V3 sidecar acceleration, preserving V2 image-effect pixel semantics.

This module deliberately imports the unmodified V2 effects for color and shadow.
No live driving code is altered; compare outputs with the original before use.
"""
from functools import lru_cache

import numpy as np
from effects import _gain_color, _shadow


def brightness_only(case):
    return (case is not None and case['color'] == 'white' and
            case['glare_side'] == 'none' and case['shadow_side'] == 'none')


@lru_cache(maxsize=32)
def brightness_lut(pct):
    """Match V2 float32 scale -> clip -> uint8 truncation, not cv2 rounding."""
    vals = np.arange(256, dtype=np.float32)
    return np.clip(vals * (float(pct) / 100.0), 0, 255).astype(np.uint8)


@lru_cache(maxsize=24)
def _glare_alpha(h, w, side, strength, row="top"):
    # Keep V2's operation order and dtype to preserve its per-pixel results.
    xcenters = {'left': 0.25, 'center': 0.5, 'right': 0.75}
    if side not in xcenters:
        raise ValueError('Unknown glare side')
    ycenters = {'top': 0.20, 'middle': 0.50, 'bottom': 0.80}
    if row not in ycenters:
        raise ValueError('Unknown glare row: ' + str(row))
    x = (np.arange(w, dtype=np.float32) / max(w - 1, 1) - xcenters[side]) / 0.18
    y = (np.arange(h, dtype=np.float32) / max(h - 1, 1) - ycenters[row]) / 0.24
    return float(strength) * np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2))


def apply_environment_fast(rgb, case, masks=None):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB HxWx3 image')
    if brightness_only(case):
        return brightness_lut(str(case['brightness_pct']))[rgb]

    result = rgb.astype(np.float32) * (float(case['brightness_pct']) / 100.0)
    result = _gain_color(result, case['color'])
    if case['shadow_side'] != 'none':
        result = _shadow(result, case, masks)
    side = case['glare_side']
    if side != 'none':
        alpha = _glare_alpha(result.shape[0], result.shape[1], side,
                             float(case['glare_alpha']), case.get('glare_row', 'top'))
        result = result * (1.0 - alpha[:, :, None]) + 255.0 * alpha[:, :, None]
    return np.clip(result, 0, 255).astype(np.uint8)


def raw_buffer(msg):
    try:
        return np.frombuffer(memoryview(msg.data), dtype=np.uint8)
    except TypeError:
        # Fallback for unusual ROS Image data containers.
        return np.frombuffer(bytes(msg.data), dtype=np.uint8)


def extract_rgb_fast(msg):
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unsupported encoding: {msg.encoding!r}; requires rgb8/bgr8')
    if msg.height < 1 or msg.width < 1 or msg.step < msg.width * 3:
        raise ValueError('Invalid image dimensions or step')
    buf = raw_buffer(msg)
    if buf.size != int(msg.height) * int(msg.step):
        raise ValueError('Image byte count mismatch')
    arr = buf.reshape((msg.height, msg.step))[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    # Views are safe here: effect functions do not modify the input frame.
    return arr[:, :, ::-1] if msg.encoding == 'bgr8' else arr


def brightness_only_bytes(msg, lut):
    """For WHITE+no glare/shadow, RGB/BGR channels share the exact same LUT.
    Returns tightly packed bytes (removes any per-row padding), like V2.
    """
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unsupported encoding: {msg.encoding!r}; requires rgb8/bgr8')
    if msg.height < 1 or msg.width < 1 or msg.step < msg.width * 3:
        raise ValueError('Invalid image dimensions or step')
    buf = raw_buffer(msg)
    if buf.size != int(msg.height) * int(msg.step):
        raise ValueError('Image byte count mismatch')
    rows = buf.reshape((msg.height, msg.step))[:, :msg.width * 3]
    return lut[rows].tobytes()

"""Observe V4.9 dual geometry earlier, with explicit visible evidence at each anchor."""
from collections import Counter, deque
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lane_tracking_v43_blackout'))
from core_v46 import H, ROI_START, ROWS, validate_camera_shape
from curve_search_v48 import EXTENDED_ROWS, VISIBLE, ridge_peaks
from input_integrity import FrameOrder, ObservationKalman
from marking_guard_v46 import MarkingGuard, TrustedWidth
from refined_search_v49 import search_global_refined, search_lower_refined
from shared_curve_v49 import associated_points

MAX_YOLO_ANCHOR_S = .85
SEARCH_PERIOD_S = .095
MAX_ASSOCIATION_GAP_S = .20
MAX_EDGE_STEP_PX = 14.
MAX_WIDTH_STEP_PX = 12.
MAX_CURVE_PX = 12.


def supported(peaks, boundary):
    matches = associated_points(peaks, boundary)
    if len(matches) < 8 or np.ptp(matches[:, 0]) < 102.:
        return False
    return all(12 <= x < 627 and VISIBLE[row+ROI_START, int(round(x))]
               and np.any((abs(matches[:, 0]-row) <= 12.) & (abs(matches[:, 1]-x) <= 8.))
               for row, x in zip(ROWS, boundary))


class DualShadow:
    """Future measurements may be searched near a KF projection. All accepted output is measured."""

    def __init__(self, prediction):
        self.prediction = prediction
        self.reset()

    def reset(self):
        self.yolo = None
        self.frame_order = FrameOrder()
        self.seed_order = FrameOrder()
        self.previous_search = None
        self.width = TrustedWidth()
        self.history = deque(maxlen=3)
        self.filter = ObservationKalman(max_gap=MAX_ASSOCIATION_GAP_S)

    def seed(self, seed, centers, now, stamp):
        if (seed is None or seed.valid_rows != 3 or len(centers) != 3
                or max(abs(a-b) for a, b in zip(seed.centers, centers)) > 35.
                or not self.seed_order.take(stamp)):
            return False
        self.yolo = now, stamp, seed
        self.width.add(seed, now, centers, now)
        return True

    def search(self, image, anchor, predicted, guard, diagnostics):
        local = search_lower_refined(image, anchor, predicted, candidate_guard=guard, diagnostics=diagnostics)
        if local is not None:
            return 'local', local
        return 'global', search_global_refined(image, anchor, candidate_guard=guard, diagnostics=diagnostics)

    def check(self, image, now, stamp):
        if not validate_camera_shape(image) or not self.frame_order.take(stamp):
            return 'invalid_frame', None, None
        if self.previous_search is not None and now-self.previous_search < SEARCH_PERIOD_S:
            return 'throttled', None, None
        self.previous_search = now
        widths = self.width.reference(now)
        if (self.yolo is None or widths is None or not 0 <= now-self.yolo[0] <= MAX_YOLO_ANCHOR_S
                or stamp < self.yolo[1]):
            self.history.clear()
            self.filter.reset()
            return 'stale_or_missing_dual_anchor', None, None
        diagnostics = Counter()
        guard = MarkingGuard(image, H, widths)
        _, _, anchor = self.yolo
        previous = self.history[-1] if self.history else None
        if previous and now-previous[0] <= MAX_ASSOCIATION_GAP_S:
            anchor = previous[2]
        predicted = self.filter.centers(stamp*1e-9) if self.prediction else None
        source, lane = self.search(image, anchor, predicted, guard, diagnostics)
        if lane is None:
            self.history.clear()
            return 'no_candidate', None, dict(search=diagnostics, marking=guard.counts)
        peaks = ridge_peaks(image, 9., EXTENDED_ROWS, True)
        if (not supported(peaks, lane.lefts) or not supported(peaks, lane.rights)
                or abs(np.diff(lane.centers, 2)[0]) > MAX_CURVE_PX):
            self.history.clear()
            return 'unsupported_geometry', None, dict(source=source, search=diagnostics)
        if previous:
            last_now, last_stamp, last_lane = previous
            if (not 0 < now-last_now <= MAX_ASSOCIATION_GAP_S
                    or not 0 < (stamp-last_stamp)*1e-9 <= MAX_ASSOCIATION_GAP_S
                    or max(abs(a-b) for a,b in zip(lane.lefts+lane.rights, last_lane.lefts+last_lane.rights)) > MAX_EDGE_STEP_PX
                    or max(abs(a-b) for a,b in zip(lane.widths, last_lane.widths)) > MAX_WIDTH_STEP_PX):
                self.history.clear()
                self.filter.reset()
        self.history.append((now, stamp, lane))
        if self.prediction and not self.filter.update(lane.centers, stamp*1e-9):
            self.filter.initialize(lane.centers, stamp*1e-9)
        if len(self.history) < 3:
            return 'awaiting_independent_frames', lane, dict(source=source, search=diagnostics)
        return 'measured_dual', lane, dict(source=source, search=diagnostics)

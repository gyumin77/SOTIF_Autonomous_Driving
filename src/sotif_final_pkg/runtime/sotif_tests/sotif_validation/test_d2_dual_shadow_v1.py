"""Strict witness and per-frame identity checks for diagnostic-only D2 search."""
import numpy as np
import pytest

from d2_dual_shadow_v1 import DualShadow, EXTENDED_ROWS
from core_v46 import LaneMeasure

LANE = LaneMeasure((320.,)*3, (240.,)*3, (400.,)*3, (160.,)*3, .9, 3, 'LOWER_DUAL')
IMAGE = np.zeros((480,640), dtype=np.uint8)


def prepared(prediction):
    observer = DualShadow(prediction)
    for index in range(1,4):
        assert observer.seed(LANE, LANE.centers, index/10, index*100_000_000)
    return observer


@pytest.mark.parametrize('prediction', (False, True))
def test_three_measured_frames_before_dual_status_and_no_output_after_expiry(monkeypatch, prediction):
    observer = prepared(prediction)
    monkeypatch.setattr('d2_dual_shadow_v1.search_lower_refined', lambda *_a, **_k: LANE)
    peaks = [[(240, 20.), (400, 20.)] for _ in EXTENDED_ROWS]
    monkeypatch.setattr('d2_dual_shadow_v1.ridge_peaks', lambda *_a: peaks)
    assert observer.check(IMAGE,.4,400_000_000)[0] == 'awaiting_independent_frames'
    assert observer.check(IMAGE,.5,400_000_000)[0] == 'invalid_frame'
    assert observer.check(IMAGE,.5,500_000_000)[0] == 'awaiting_independent_frames'
    assert observer.check(IMAGE,.6,600_000_000)[0] == 'measured_dual'
    assert observer.check(IMAGE,1.2,1_200_000_000)[0] == 'stale_or_missing_dual_anchor'


def test_without_independent_left_paint_a_right_lane_cannot_qualify(monkeypatch):
    observer = prepared(True)
    monkeypatch.setattr('d2_dual_shadow_v1.search_lower_refined', lambda *_a, **_k: LANE)
    monkeypatch.setattr('d2_dual_shadow_v1.ridge_peaks',
                        lambda *_a: [[(400,20.)] for _ in EXTENDED_ROWS])
    assert observer.check(IMAGE,.4,400_000_000)[0] == 'unsupported_geometry'
    assert not observer.history

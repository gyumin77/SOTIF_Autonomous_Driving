import json

import cv2
import pytest

from core_v46 import LaneMeasure
from test_prepared_partial_v410b2 import paint
from visibility_v411 import METHODS, VisibilityProbe


def sample_lane():
    return LaneMeasure((318.,) * 3, (203.,) * 3, (433.,) * 3,
                       (230.,) * 3, .9, 3, 'YOLO_MASK')


@pytest.mark.parametrize('method', METHODS)
def test_dual_ownership_requires_three_fresh_measurements(method):
    cv2.setNumThreads(1)
    probe = VisibilityProbe(method)
    image = paint()
    lane = sample_lane()
    first = probe.run(image, lane, 1., 1_000_000_000)
    assert first['evidence'] == 'dual_candidate'
    assert first['state'] == 'LOST'
    probe.run(image, lane, 1.1, 1_100_000_000)
    third = probe.run(image, lane, 1.2, 1_200_000_000)
    assert third['state'] == 'TRACKING'
    assert not third['control_eligible']
    assert json.loads(json.dumps(third))['state'] == 'TRACKING'


def test_partial_never_cold_starts_and_loses_width_expiration():
    probe = VisibilityProbe('multiscale')
    assert probe.run(paint(left=None), sample_lane(), 1., 1_000_000_000)['state'] == 'LOST'
    for j in range(11, 14):
        time = j / 10
        probe.run(paint(), sample_lane(), time, round(time * 1e9))
    partial = probe.run(paint(left=None), sample_lane(), 1.4, 1_400_000_000)
    assert partial['state'] == 'PARTIAL_TRACKING'
    assert partial['measured_side'] == 'right'
    assert not partial['control_eligible']
    assert partial['uncertainty']['calibrated'] is False
    assert probe.run(paint(left=None), sample_lane(), 2.2, 2_200_000_000)['state'] == 'LOST'


def test_box_and_timestamp_rewind_are_not_dual_evidence():
    probe = VisibilityProbe('multiscale')
    rejected = probe.run(paint(box=True), sample_lane(), 1., 1_000_000_000)
    assert rejected.get('evidence') != 'dual_candidate'
    assert probe.run(paint(), sample_lane(), 1.1, 900_000_000)['reason'] == 'nonmonotonic_source'

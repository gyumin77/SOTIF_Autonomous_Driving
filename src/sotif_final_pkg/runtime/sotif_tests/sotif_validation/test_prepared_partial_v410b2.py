from dataclasses import replace

import cv2
import numpy as np
import pytest

from core_v46 import H_INV, LaneMeasure
from partial_policy_v410b2 import PreparedPartial, measure_pair


def lane(left=203., right=433., kind='YOLO_MASK'):
    return LaneMeasure(((left + right) / 2,) * 3, (left,) * 3,
                       (right,) * 3, (right - left,) * 3, .9, 3, kind)


def paint(left=203, right=433, box=False):
    bev = np.full((480, 640, 3), 50, np.uint8)
    for x in (left, right):
        if x is not None:
            cv2.line(bev, (x, 237), (x, 472), (221, 221, 221), 7)
    if box:
        cv2.rectangle(bev, (int(right - 61), 280), (right, 428), (221, 221, 221), 6)
    return cv2.warpPerspective(bev, H_INV, (640, 480))


def frame(policy, time, image, state='NORMAL', dual=None):
    return policy.observe_camera(time, round(time * 1e9), image, state, dual)


def detection(policy, received, acquired, mask=None, centers=None):
    mask = lane() if mask is None else mask
    return policy.accept_detection(received, round(acquired * 1e9), mask,
                                   mask.centers if centers is None else centers)


def ready():
    policy = PreparedPartial()
    image = paint()
    frame(policy, 1.0, image)
    assert detection(policy, 1.09, 1.0)['state'] == 'IMAGE_CONFIRMED'
    for time in (1.10, 1.20, 1.30):
        result = frame(policy, time, image)
    assert result['state'] == 'DUAL_SEED' and result['ready'] is True
    return policy


def test_normal_init_and_short_handoff():
    policy = ready()
    result = frame(policy, 1.40, paint(left=None))
    assert result['state'] == 'PARTIAL_TRACKING'
    assert result['control_eligible'] is False
    assert frame(policy, 1.50, paint(left=None), 'LOST')['state'] == 'PARTIAL_TRACKING'
    assert policy.latest_dual.stamp_ns == 1_300_000_000


def test_detection_before_exact_frame():
    policy = PreparedPartial()
    assert detection(policy, 1.0, 1.0)['reason'] == 'waiting_for_exact_camera'
    assert policy.observe_camera(1.1, 1_000_000_000, paint(), 'NORMAL')['join']['state'] == 'IMAGE_CONFIRMED'


def test_duplicate_and_non_matching_stamp_do_not_seed():
    policy = PreparedPartial()
    frame(policy, 1., paint())
    assert detection(policy, 1.14, 1.05)['reason'] == 'waiting_for_exact_camera'
    assert detection(policy, 1.15, 1.05)['reason'] == 'duplicate_detection'
    assert frame(policy, 1.2, paint())['reason'] == 'no_dual_seed'
    assert policy.identity is None


def test_stale_camera_history_and_missing_detection():
    policy = PreparedPartial()
    frame(policy, 1., paint())
    assert detection(policy, 1.31, 1.)['reason'] == 'stale_camera_join'
    result = frame(policy, 1.33, paint())
    assert result['reason'] == 'no_dual_seed'
    assert policy.identity is None


@pytest.mark.parametrize('mask,centers', [(replace(lane(), valid_rows=2), lane().centers),
                                           (lane(), (500.,) * 3)])
def test_bad_segmentation_or_laneinfo(mask, centers):
    policy = ready()
    assert detection(policy, 1.35, 1.3, mask, centers)['reason'] == 'invalid_lane_mask_agreement'
    assert frame(policy, 1.4, paint(left=None))['reason'] == 'no_dual_seed'


@pytest.mark.parametrize('invalid', [None, np.zeros((30, 30, 3), np.uint8),
                                     np.zeros((480, 640, 3), np.float32)])
def test_invalid_video_resets_width(invalid):
    policy = ready()
    assert frame(policy, 1.4, invalid)['reason'] == 'invalid_image'
    assert frame(policy, 1.5, paint(left=None), 'LOST')['reason'] == 'no_dual_seed'


def test_target_epoch_reset_and_camera_order():
    policy = ready()
    assert frame(policy, 1.3, paint())['reason'] == 'duplicate_camera'
    assert frame(policy, 1.25, paint())['reason'] == 'camera_time_reversal'
    policy = ready()
    policy.reset()
    assert frame(policy, 1.40, paint(left=None), 'LOST')['reason'] == 'no_dual_seed'


def test_detection_reversal():
    policy = ready()
    assert detection(policy, 1.4, .9)['reason'] == 'detection_time_reversal'
    assert not policy.history


def test_marking_and_adjacent_lane_rejected():
    assert measure_pair(paint(box=True), lane(), 32.) is None
    assert measure_pair(paint(left=40, right=203), lane(), 32.) is None
    policy = ready()
    assert frame(policy, 1.4, paint(left=None, right=520), 'LOST')['state'] == 'UNAVAILABLE'
    assert frame(policy, 1.5, paint(left=None), 'LOST')['reason'] == 'requires_new_dual'


def test_width_lifetime_and_dual_after_lost():
    policy = ready()
    for tick in range(14, 22):
        assert frame(policy, tick / 10, paint(left=None), 'LOST')['state'] == 'PARTIAL_TRACKING'
    assert frame(policy, 2.2, paint(left=None), 'LOST')['reason'] == 'dual_age_expired'
    accepted = lane(kind='LOWER_DUAL')
    for time in (2.3, 2.4, 2.5):
        assert frame(policy, time, paint(), 'TRACKING', accepted)['state'] == 'DUAL_SEED'
    assert frame(policy, 2.6, paint(left=None), 'TRACKING')['state'] == 'PARTIAL_TRACKING'


def test_gap_and_offscreen_inference(monkeypatch):
    policy = ready()
    assert frame(policy, 1.51, paint(left=None))['reason'] == 'observation_gap_or_order'
    policy = PreparedPartial()
    accepted = lane(left=12, right=270, kind='LOWER_DUAL')
    for time in (1., 1.1, 1.2):
        frame(policy, time, paint(), 'TRACKING', accepted)
    monkeypatch.setattr('partial_policy_v410b2.painted_boundary',
                        lambda *_args, **_kwargs: ((253., 253., 253.), .5, 12))
    result = frame(policy, 1.3, paint(left=None, right=253), 'LOST')
    assert result['state'] == 'PARTIAL_TRACKING'
    assert result['inferred_lefts'] == (-5.,) * 3
    assert result['left_outside_bev']


def test_c_left_only_sets_inferred_right_and_locks_measured_side():
    from partial_policy_v410c import BilateralPartial

    policy = BilateralPartial()
    dual = lane(kind='LOWER_DUAL')
    for time in (1., 1.1, 1.2):
        frame(policy, time, paint(), 'TRACKING', dual)
    continued = frame(policy, 1.3, paint(right=None), 'TRACKING')
    assert continued['measured_side'] == 'left'
    assert 'inferred_rights' in continued and 'rights' not in continued
    assert not continued['control_eligible']
    assert frame(policy, 1.4, paint(left=None), 'LOST')['reason'] == 'no_associated_boundary'
    assert frame(policy, 1.5, paint(right=None), 'LOST')['reason'] == 'requires_new_dual'


def test_c_search_can_check_exact_frame_after_preparation_throttle():
    from partial_policy_v410c import BilateralPartial

    policy = BilateralPartial()
    dual = lane(kind='LOWER_DUAL')
    for time in (1., 1.1, 1.2):
        frame(policy, time, paint(), 'TRACKING', dual)
    result = policy.observe_camera(1.24, 1_240_000_000, paint(left=None), 'TRACKING',
                                   original_searched=True)
    assert result['state'] == 'PARTIAL_TRACKING'
    assert result['measured_side'] == 'right'
    assert policy.latest_dual.stamp_ns == 1_200_000_000

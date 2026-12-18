"""Preserved production steering transfer and D2 authority/lease regressions."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from decision_making_pkg.motion_planner_node import MotionPlanningNode
from simulation_pkg.simulation_sender_node import SendSignal, STEER

from assist_policy_v2 import Mode
from d2_nominal_r1 import MAX_SPEED, NominalRecovery, production_steering


@pytest.mark.parametrize('points', [(320, 320, 320), (122, 169, 185), (505, 440, 398),
                                    (65, 735, 155), (415, 320, 270), (415, 415, 415)])
def test_production_steering_matches_planner_and_actuator(points):
    path_y = np.linspace(20., 360., 100)
    spline = CubicSpline([20., 80., 140., 360.], [*points, 320.], bc_type='natural')
    received = []
    sink = SimpleNamespace(publish=received.append)
    node = SimpleNamespace(path_data=list(zip(spline(path_y), path_y)), lidar_data=None,
                           traffic_light_data=None, target_slope_pub=sink, publisher=sink,
                           get_logger=lambda: SimpleNamespace(info=lambda _: None))
    MotionPlanningNode.timer_callback(node)
    assert production_steering(points) == pytest.approx(SendSignal().map_to_steer(STEER * received[-1].steering))


def test_fresh_nominal_supports_production_steering_without_unqualified_fallback():
    policy = NominalRecovery()
    for i in range(1, 50):
        now = i * .025
        assert policy.observe(i, now, (190., 190., 190.))
        policy.tick(now)
        if i == 25:
            assert policy.arm(now)
    assert policy.guard.armed
    assert policy.guard.output.steer > .10
    assert policy.guard.output.speed <= MAX_SPEED
    assert not policy.observe(50, 1.26, (320., 320., 320.), Mode.TRACKING)
    assert not policy.observe(49, 1.27, (320., 320., 320.))
    for i in range(50, 65):
        mode, output = policy.tick(i * .025)
    assert mode == Mode.STOPPING and output.reason == 'PERCEPTION_STALE'
    assert not policy.guard.armed


def test_path_lifetime_and_command_expiration_are_independent():
    for cause in ('path', 'command'):
        policy = NominalRecovery()
        for i in range(1, 66):
            now = i*.025
            faulted = i >= 39
            policy.observe(i, now, (320., 320., 320.), path=not (faulted and cause == 'path'))
            _, output = policy.tick(now, commands=not (faulted and cause == 'command'))
            if i == 25:
                assert policy.arm(now)
        assert not policy.guard.armed
        assert output.reason == ('PATH_STALE' if cause == 'path' else 'COMMAND_TIMEOUT')

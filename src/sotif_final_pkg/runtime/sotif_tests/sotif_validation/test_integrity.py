from types import SimpleNamespace

import numpy as np

from command_watchdog import CommandWatchdog, DriveCommand, PathLease
from input_integrity import FrameOrder, ObservationKalman, frame_age_valid, image_metadata_valid
from observe_gate import ObserverGate, in_blackout


def test_duplicate_older_and_zero_stamp_rejected():
    sequence = FrameOrder()
    assert not sequence.take(0)
    assert sequence.take(100)
    assert not sequence.take(100)
    assert not sequence.take(99)
    assert sequence.latest == 100
    assert sequence.take(101)
    assert FrameOrder().take(1)


def test_bad_images_and_late_delivery_cannot_qualify():
    msg = SimpleNamespace(width=640, height=480, encoding='bgr8', step=1920,
                          data=bytes(1920 * 480))
    assert image_metadata_valid(msg)
    assert not frame_age_valid(1, 500_000_002)
    assert not frame_age_valid(500_000_002, 1)
    assert frame_age_valid(2, 1)
    msg.data = bytes(100)
    assert not image_metadata_valid(msg)
    msg.encoding = 'yuv422'
    assert not image_metadata_valid(msg)


def test_prediction_preserves_observation_time_and_expires_long_gap():
    kalman = ObservationKalman()
    assert kalman.initialize((240, 280, 320), 1.)
    assert kalman.update((242, 282, 322), 1.1)
    assert kalman.centers(1.3)[0] > kalman.centers(1.1)[0]
    assert kalman.stamp == 1.1
    assert kalman.centers(1.6) is None
    assert not kalman.update((244, 284, 324), 1.6)
    assert not kalman.update((243, 283, 323), 1.1)
    assert not kalman.update((243, 283, 323), 1.09)
    assert kalman.initialize((244, 284, 324), 2.)
    assert kalman.centers(2.) == (244, 284, 324)


def test_innovation_rejection_keeps_state_and_clock():
    kalman = ObservationKalman()
    kalman.initialize((240, 280, 320), 1.)
    covariance = kalman.P.copy()
    assert not kalman.update((600, 600, 600), 1.1)
    assert np.array_equal(covariance, kalman.P)
    assert kalman.stamp == 1.


def test_stale_normal_cannot_trigger_and_boundary_is_half_open():
    gate = ObserverGate(threshold=3, duration=4.)
    assert gate.advance(1., 2, 'NORMAL', 1.) is None
    assert gate.advance(2., 3, 'NORMAL', 1.) is None
    assert gate.advance(2., 3, 'NORMAL', 2.) is None
    assert gate.advance(3., 4, 'NORMAL', 3.) == 'START'
    assert gate.blocked()
    assert gate.advance(6.99, 4, 'LOST', 3.) is None
    assert gate.advance(7., 4, 'LOST', 3.) == 'END'
    assert not gate.blocked()
    assert not in_blackout(2.99, 3., 7.)
    assert in_blackout(3., 3., 7.)
    assert not in_blackout(7., 3., 7.)


def test_stale_path_rejected_even_while_commands_keep_coming():
    watchdog = CommandWatchdog()
    assert watchdog.offer_path(PathLease(1, 1., 2.), 1.01)
    assert watchdog.offer_command(DriveCommand(1, 1.1, 0.5, 0.1), 1.1)
    assert watchdog.output(1.1) == (0.5, 0.1)
    assert watchdog.offer_command(DriveCommand(1, 1.4, 0.5, 0.1), 1.4)
    assert not watchdog.offer_path(PathLease(2, 1., 3.), 1.41)
    assert watchdog.output(1.451) == (0.0, 0.0)


def test_timeout_restoration_and_path_command_association():
    watchdog = CommandWatchdog()
    assert watchdog.offer_path(PathLease(1, 1., 1.5), 1.)
    assert watchdog.offer_command(DriveCommand(1, 1.01, 0.5, 0.1), 1.01)
    assert watchdog.output(1.22) == (0.0, 0.0)
    assert watchdog.offer_path(PathLease(2, 1.23, 1.45), 1.23)
    assert not watchdog.offer_command(DriveCommand(1, 1.24, 0.5, 0.1), 1.24)
    assert not watchdog.offer_command(DriveCommand(2, 1.24, 2.0, 0.1), 1.24)
    assert watchdog.offer_command(DriveCommand(2, 1.24, 0.5, 0.1), 1.24)
    assert watchdog.output(1.24) == (0.5, 0.1)
    watchdog.invalidate()
    assert watchdog.output(1.25) == (0.0, 0.0)

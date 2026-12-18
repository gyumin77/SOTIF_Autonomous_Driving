import pytest

from safety_supervisor_v1 import SafetySupervisor, slew


def give(guard, now, seq=1, *, path=True, command=True, mode='NORMAL', epoch=1):
    guard.offer(dict(epoch=epoch, kind='perception', observed_at=now, mode=mode), now)
    if path:
        guard.offer(dict(epoch=epoch, kind='path', lease=dict(
            sequence=seq, observed_at=now, valid_until=now + .45)), now)
    if command:
        guard.offer(dict(epoch=epoch, kind='command', lease=dict(path_sequence=seq,
                         speed=.7, steering=.03, issued_at=now)), now)


def moving():
    guard = SafetySupervisor()
    assert not guard.tick(1.).speed
    assert guard.arm(1, 1.01)
    for seq in range(1, 10):
        t = 1. + seq * .025
        give(guard, t, seq)
        guard.tick(t)
    assert guard.output.speed > .1
    return guard


def test_lost_latches_and_recovery_requires_new_epoch():
    guard = moving()
    give(guard, 1.25, mode='LOST')
    previous = guard.output.speed
    for i in range(10, 60):
        t = 1 + i * .025
        give(guard, t, seq=i)
        status = guard.tick(t)
        assert status.speed <= previous
        assert status.reason == 'LOST'
        previous = status.speed
    assert previous == 0.
    assert not guard.arm(1, 2.5)
    assert guard.arm(2, 2.5)
    give(guard, 2.525, seq=90, epoch=2)
    assert guard.tick(2.525).speed > 0.


def test_command_timeout_cannot_be_hidden_by_path_renewal():
    guard = moving()
    for i in range(10, 21):
        t = 1 + i * .025
        give(guard, t, seq=i, command=False)
        guard.tick(t)
    assert guard.output.reason == 'COMMAND_TIMEOUT'


def test_path_timeout_with_fresh_commands():
    guard = moving()
    for i in range(10, 29):
        t = 1 + i * .025
        give(guard, t, seq=9, path=False)
        guard.tick(t)
    assert guard.output.reason == 'PATH_TIMEOUT'


@pytest.mark.parametrize('name,value', [('speed', float('nan')), ('steering', .9)])
def test_bad_commands_cannot_accelerate(name, value):
    guard = SafetySupervisor()
    guard.arm(1, 1.)
    give(guard, 1.01, command=False)
    data = dict(path_sequence=1, issued_at=1.02, speed=.7, steering=0.)
    data[name] = value
    guard.offer(dict(kind='command', epoch=1, lease=data), 1.02)
    assert guard.tick(1.02).speed == 0
    assert guard.tick(1.3).reason == 'COMMAND_TIMEOUT'


def test_reset_and_slew_bounds():
    assert SafetySupervisor().tick(1.).speed == 0.
    assert slew(.6, 0., .025) == pytest.approx(.575)
    assert slew(-.04, 0., .01) == pytest.approx(-.03)

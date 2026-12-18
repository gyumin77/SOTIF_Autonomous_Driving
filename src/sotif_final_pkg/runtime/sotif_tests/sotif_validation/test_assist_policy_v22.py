"""D1 reserve latch and recovery regressions."""
from assist_policy_v2 import Mode
from assist_policy_v22 import ReserveAssist, RESERVE_STOP


CLEAR = (320., 320., 320.)
LEFT = (150., 150., 150.)
RIGHT = (490., 490., 490.)


def armed():
    policy = ReserveAssist()
    for stamp in range(1, 26):
        policy.observe(stamp, stamp*.025, CLEAR)
        policy.tick(stamp*.025)
    assert policy.arm(.625)
    for stamp in range(26, 41):
        policy.observe(stamp, stamp*.025, CLEAR)
        policy.tick(stamp*.025)
    return policy


def test_three_distinct_fresh_observations_latch_and_require_explicit_recovery():
    policy = armed()
    for stamp, now in ((41, 1.04), (42, 1.09)):
        assert policy.observe(stamp, now, LEFT)
        policy.tick(now)
    assert not policy.observe(42, 1.12, LEFT)
    assert policy.guard.armed
    policy.observe(43, 1.13, LEFT)
    mode, command = policy.tick(1.13)
    assert mode == Mode.STOPPING and command.reason == RESERVE_STOP
    for step in range(1, 112):
        now = 1.13 + step*.025
        policy.observe(43 + step, now, LEFT if step < 30 else CLEAR)
        mode, command = policy.tick(now)
        if step == 29:
            assert not policy.can_arm(now)
    assert mode == Mode.RECOVERY_PENDING and command.speed == 0.
    assert not policy.guard.armed
    assert policy.arm(now)


def test_direction_gap_and_missing_path_break_a_reserve_sequence():
    policy = armed()
    for stamp, now, centers, path in ((41, 1.04, LEFT, True), (42, 1.08, RIGHT, True),
                                      (43, 1.12, LEFT, False), (44, 1.15, LEFT, True),
                                      (45, 1.37, LEFT, True), (46, 1.42, LEFT, True)):
        assert policy.observe(stamp, now, centers, path=path)
    assert policy.guard.armed and policy.near_limit == 2


def test_unqualified_source_cannot_trigger_or_clear_reserve():
    policy = armed()
    assert not policy.observe(41, 1.04, LEFT, source=Mode.TRACKING)
    assert policy.near_limit == 0
    assert policy.observe(41, 1.04, LEFT)
    assert not policy.observe(42, 1.08, CLEAR, source=Mode.TRACKING)
    assert policy.near_limit == 1 and not policy.can_arm(1.08)

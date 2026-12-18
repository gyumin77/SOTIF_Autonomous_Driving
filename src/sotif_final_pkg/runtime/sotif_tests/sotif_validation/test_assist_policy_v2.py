from assist_policy_v2 import ConservativeAssist, Mode
from dynamic_departure_v2 import crossings


def drive(policy, t0=1.):
    for i in range(7):
        t = t0 + .1*i
        assert policy.observe(i+1, t, (320.,315.,317.))
        policy.tick(t)
    assert policy.can_arm(1.61)
    assert policy.arm(1.61)
    for i in range(20):
        t = 1.62 + .025*i
        if i % 4 == 0:
            policy.observe(10+i, t, (320.,315.,317.))
        mode, command = policy.tick(t)
    assert mode == Mode.NORMAL and command.speed > .3


def test_unqualified_fallback_cannot_arm_or_keep_command_fresh():
    policy = ConservativeAssist()
    assert not policy.observe(1, 1., (318., 320., 320.), source=Mode.TRACKING)
    assert not policy.can_arm(1.6)
    drive(policy)
    assert not policy.observe(100, 2.14, (320.,320.,320.), source=Mode.TRACKING)
    for i in range(28):
        mode, output = policy.tick(2.10 + .025*i)
    assert mode == Mode.STOPPED and output.speed == 0


def test_recovered_observations_cannot_restart():
    policy = ConservativeAssist()
    drive(policy)
    for i in range(43):
        policy.tick(2.10 + .025*i)
    for i in range(24):
        at = 3.20 + .10*i
        assert policy.observe(100+i, at, (320.,320.,320.))
        mode, output = policy.tick(at)
        assert output.speed == 0.
    assert mode == Mode.RECOVERY_PENDING
    assert policy.arm(5.51)


def test_departure_episode_breaks_on_gap_or_partial():
    seq = [dict(stamp_s=t, mode=mode) for t, mode in
           [(0.,'FULL'),(.1,'FULL'),(.2,'PARTIAL'),(.8,'FULL'),(.9,'FULL'),(1.,'FULL'),
            (1.11,'FULL'),(1.2,'IN_LANE')]]
    result = crossings(seq,'mode')
    assert len(result) == 1 and result[0]['start_s'] == .8


def test_exact_frame_receipt_can_arrive_second_without_refreshing_stamp(monkeypatch):
    from collections import Counter, OrderedDict
    from types import SimpleNamespace
    from conservative_assist_v2 import Assist
    from conservative_assist_v21 import ReceiptAssist

    times = iter([1., 1.04, 1.08])
    monkeypatch.setattr('conservative_assist_v21.time.monotonic', lambda: next(times))
    captured = []
    monkeypatch.setattr(Assist, 'detection', lambda _, msg: captured.append(msg))
    node = ReceiptAssist.__new__(ReceiptAssist)
    node.frames = OrderedDict()
    node.pending_frames = OrderedDict()
    node.fault = 'none'
    node.detection_counts = Counter()
    header = SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=2))
    msg = SimpleNamespace(header=header)
    node.detection(msg)
    assert captured == []
    node.receipt(header)
    assert captured == [msg]
    node.receipt(header)
    assert captured == [msg] and node.frames[10_000_000_002] == 1.04


def test_dynamic_pose_interpolation_yaw_wrap_and_gap():
    import math
    from dynamic_departure_v2 import interpolate

    rows = [dict(sim_s=1.,received_s=8.,x_m=0.,y_m=1.,heading_rad=3.13),
            dict(sim_s=1.04,received_s=8.04,x_m=.04,y_m=1.0,heading_rad=-3.13)]
    matrix, timing = interpolate(rows, [1.,1.04],1.02)
    assert abs(matrix[0,3]-.02) < 1e-8 and abs(timing-8.02) < 1e-8
    assert math.isclose(-matrix[0,1],-1.)
    rows[-1]['sim_s'] = 1.20
    assert interpolate(rows,[1.,1.20],1.10) is None

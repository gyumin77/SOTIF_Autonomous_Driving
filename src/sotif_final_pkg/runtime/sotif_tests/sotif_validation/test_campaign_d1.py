from campaign_d1 import progress
from d1_environment import persist
from d2_restricted import temporal

import numpy as np


def test_safe_stop_consumes_attempt_but_does_not_complete_laps(tmp_path):
    row={'case_id':'CASE_6003','arm':'D'}
    attempt=tmp_path/'attempts'/'CASE_6003'/'D'/'case1'
    (attempt/'evidence').mkdir(parents=True)
    persist(attempt/'attempt.json', {'wall_unix_s':1})
    persist(attempt/'evidence/result.json', {'outcome':'SAFE_STOP'})
    pending,stats=progress(tmp_path,[row],3)
    assert len(pending)==1 and stats[0]['valid']==1
    assert stats[0]['two_lap']==0 and stats[0]['safe_stop']==1
    pending,stats=progress(tmp_path,[row],1)
    assert pending==[] and stats[0]['two_lap']==0


def test_restricted_rejects_reused_frame_and_boundary_switch():
    dual=np.array([[100.,105.,110.],[300.,305.,310.]])
    assert temporal([(1.,1_000_000_000,dual),(1.05,1_050_000_000,dual),(1.10,1_100_000_000,dual)])
    assert not temporal([(1.,1_000_000_000,dual),(1.05,1_000_000_000,dual),(1.10,1_100_000_000,dual)])
    assert not temporal([(1.,1_000_000_000,dual),(1.05,1_050_000_000,dual),
                         (1.10,1_100_000_000,dual+15.)])

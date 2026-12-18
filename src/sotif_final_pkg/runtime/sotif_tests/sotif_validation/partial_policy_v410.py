"""Bounded right-only shadow estimate; never a control input or dual observation."""
from collections import deque
import math
import numpy as np
from core_v46 import ROWS, lane_points_sane
from right_probe_v410 import probe

class PartialPolicy:
    MAX_DUAL_AGE=.85
    MAX_GAP=.20
    MAX_DUAL_GAP=.45
    MAX_WIDTH_SPREAD=35.
    MAX_FIT_RMSE=2.
    def __init__(self): self.reset()
    def reset(self):
        self.history=deque(maxlen=3)
        self.dual=None; self.previous=None; self.latched=False; self.last_result=None
    def seed(self,lane,now,stamp):
        # Only callers' actually accepted, fully observed dual evidence is eligible.
        if lane.kind not in ('LOWER_DUAL','GLOBAL_DUAL') or lane.valid_rows!=3:
            return False
        if not all(math.isfinite(v) for v in (now,stamp,*lane.lefts,*lane.rights,*lane.widths)):
            self.reset(); return False
        if any(not (8<=l<r<=632 and 45<=w<=370 and abs(r-l-w)<.01) for l,r,w in zip(lane.lefts,lane.rights,lane.widths)):
            self.reset(); return False
        if self.dual is not None:
            t,s,_=self.dual
            if now<=t or stamp<=s: return False
            if now-t>self.MAX_DUAL_GAP or stamp-s>self.MAX_DUAL_GAP: self.history.clear()
        self.history.append(tuple(lane.widths))
        self.dual=(now,stamp,tuple(lane.widths))
        self.previous=(now,stamp,tuple(lane.rights))
        self.latched=False; self.last_result=None
        return True
    def reject(self,reason,**extra):
        self.latched=True; self.last_result=None
        return dict(state='UNAVAILABLE',reason=reason,**extra)
    def estimate(self,image,now,stamp):
        if not all(math.isfinite(v) for v in (now,stamp)): return self.reject('invalid_time')
        if self.dual is None: return self.reject('no_dual_seed')
        if self.latched: return dict(state='UNAVAILABLE',reason='requires_new_accepted_dual')
        t,s,width=self.dual; pt,ps,expected=self.previous
        age=now-t; src_age=stamp-s; gap=now-pt; src_gap=stamp-ps
        if not (0<age<=self.MAX_DUAL_AGE and 0<src_age<=self.MAX_DUAL_AGE): return self.reject('dual_age_expired',dual_age_s=age,source_dual_age_s=src_age)
        if not (0<gap<=self.MAX_GAP and 0<src_gap<=self.MAX_GAP): return self.reject('observation_gap_or_order',gap_s=gap,source_gap_s=src_gap)
        if len(self.history)<3: return self.reject('insufficient_dual_width_history')
        spread=np.ptp(np.asarray(self.history),axis=0)
        if max(spread)>self.MAX_WIDTH_SPREAD: return self.reject('unstable_dual_width',width_spread_px=spread.tolist())
        r=probe(image,expected)
        if r is None: return self.reject('no_right_evidence')
        if not math.isfinite(r['fit_rmse']) or r['fit_rmse']>self.MAX_FIT_RMSE: return self.reject('fit_residual')
        right=tuple(r['rights']); left=tuple(x-w for x,w in zip(right,width)); center=tuple(x-w/2 for x,w in zip(right,width))
        if not lane_points_sane(tuple(zip(center,ROWS))): return self.reject('invalid_inferred_center')
        # An inferred left coordinate may lie outside the image. Never clamp or pretend it is observed.
        self.previous=(now,stamp,right)
        self.last_result=dict(state='PARTIAL_TRACKING',reason='fresh_right_frozen_dual_width',dual_age_s=age,source_dual_age_s=src_age,rights=list(right),inferred_lefts=list(left),inferred_centers=list(center),widths=list(width),width_spread_px=spread.tolist(),fit_rmse_px=r['fit_rmse'],support=len(r['points']),left_outside_bev=any(x<0 or x>=640 for x in left),control_eligible=False)
        return self.last_result
    def status(self,now,stamp=None):
        if self.last_result is None or self.latched: return 'UNAVAILABLE'
        t,s,_=self.dual; pt,ps,_=self.previous
        if not (0<=now-t<=self.MAX_DUAL_AGE and 0<=now-pt<=self.MAX_GAP): return 'UNAVAILABLE'
        if stamp is not None and not (0<=stamp-s<=self.MAX_DUAL_AGE and 0<=stamp-ps<=self.MAX_GAP): return 'UNAVAILABLE'
        return 'PARTIAL_TRACKING'

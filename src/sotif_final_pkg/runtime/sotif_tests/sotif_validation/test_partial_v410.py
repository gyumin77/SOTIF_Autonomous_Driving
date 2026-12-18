import unittest
from unittest.mock import patch
import numpy as np
from core_v46 import LaneMeasure,H_INV
from partial_policy_v410 import PartialPolicy
import cv2

def lane(w=240,kind='LOWER_DUAL'):
    return LaneMeasure((350-w/2,)*3,(350-w,)*3,(350,)*3,(w,)*3,.9,3,kind)

def image(x=350):
    bev=np.full((480,640,3),50,np.uint8)
    if x is not None: cv2.line(bev,(x,300),(x,479),(210,210,210),7)
    return cv2.warpPerspective(bev,H_INV,(640,480))

class PartialTests(unittest.TestCase):
    def setUp(self):
        self.p=PartialPolicy()
        for t in (1.,1.1,1.2): self.assertTrue(self.p.seed(lane(),t,t))
    def test_valid(self):
        r=self.p.estimate(image(),1.3,1.3); self.assertEqual(r['state'],'PARTIAL_TRACKING'); self.assertFalse(r['control_eligible']); self.assertEqual(r['widths'],[240]*3)
        self.assertEqual(self.p.dual[0],1.2)
    def test_expiry_not_refreshed(self):
        for t in (1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0): self.assertEqual(self.p.estimate(image(),t,t)['state'],'PARTIAL_TRACKING')
        self.assertEqual(self.p.estimate(image(),2.1,2.1)['reason'],'dual_age_expired')
        self.assertEqual(self.p.estimate(image(),2.2,2.2)['state'],'UNAVAILABLE')
    def test_gap(self): self.assertEqual(self.p.estimate(image(),1.41,1.41)['reason'],'observation_gap_or_order')
    def test_source_gap(self): self.assertEqual(self.p.estimate(image(),1.3,1.45)['reason'],'observation_gap_or_order')
    def test_duplicate(self): self.assertEqual(self.p.estimate(image(),1.3,1.2)['reason'],'dual_age_expired')
    def test_no_evidence_latches(self):
        self.assertEqual(self.p.estimate(image(None),1.3,1.3)['reason'],'no_right_evidence')
        self.assertEqual(self.p.estimate(image(),1.4,1.4)['reason'],'requires_new_accepted_dual')
    def test_no_single_seed(self):
        self.p.reset(); self.assertFalse(self.p.seed(lane(kind='LOWER_SINGLE_RIGHT'),1.,1.));self.assertEqual(self.p.estimate(image(),1.1,1.1)['reason'],'no_dual_seed')
    def test_insufficient_history(self):
        self.p.reset();self.p.seed(lane(),1.,1.);self.assertEqual(self.p.estimate(image(),1.1,1.1)['reason'],'insufficient_dual_width_history')
    def test_width_spread(self):
        self.p.seed(lane(190),1.3,1.3);self.assertEqual(self.p.estimate(image(),1.4,1.4)['reason'],'unstable_dual_width')
    def test_new_dual_after_gap(self):
        self.p.estimate(image(),1.5,1.5);self.p.seed(lane(),2.,2.);self.assertEqual(len(self.p.history),1)
        self.p.seed(lane(),2.1,2.1);self.p.seed(lane(),2.2,2.2);self.assertEqual(self.p.estimate(image(),2.3,2.3)['state'],'PARTIAL_TRACKING')
    def test_inferred_left_offscreen_not_clamped(self):
        with patch('partial_policy_v410.probe',return_value=dict(rights=(235.,250.,260.),fit_rmse=.3,points=[0]*16)):
            r=self.p.estimate(image(),1.3,1.3)
        self.assertEqual(r['state'],'PARTIAL_TRACKING');self.assertEqual(r['inferred_lefts'][0],-5.);self.assertTrue(r['left_outside_bev']);self.assertFalse(r['control_eligible'])
    def test_status_expiry(self):
        self.p.estimate(image(),1.3,1.3);self.assertEqual(self.p.status(1.4,1.4),'PARTIAL_TRACKING');self.assertEqual(self.p.status(1.51,1.51),'UNAVAILABLE')
    def test_reset(self):
        self.p.reset();self.assertEqual(self.p.status(1.3),'UNAVAILABLE');self.assertIsNone(self.p.dual)
if __name__=='__main__': unittest.main(verbosity=2)

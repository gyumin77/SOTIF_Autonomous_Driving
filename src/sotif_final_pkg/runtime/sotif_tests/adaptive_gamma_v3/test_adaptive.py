#!/usr/bin/env python3
import unittest
import numpy as np
from effects_adaptive import AdaptiveGamma
class TestAdaptive(unittest.TestCase):
    def test_dark_gamma(self):
        g=AdaptiveGamma();im=np.full((120,160,3),30,dtype=np.uint8)
        out=g.enhance(im)
        self.assertAlmostEqual(g.gamma,1.8,places=4)
        self.assertEqual(out.shape,im.shape)
        self.assertEqual(out.dtype,np.uint8)
        self.assertGreater(float(out.mean()),float(im.mean()))
    def test_normal_identity_gamma(self):
        g=AdaptiveGamma();im=np.full((120,160,3),160,dtype=np.uint8)
        g.enhance(im)
        self.assertAlmostEqual(g.gamma,1.0,places=4)
    def test_input_not_modified(self):
        g=AdaptiveGamma();im=np.random.default_rng(5).integers(0,256,(90,100,3),dtype=np.uint8)
        original=im.copy();g.enhance(im)
        self.assertTrue(np.array_equal(im,original))
    def test_temporal_limited(self):
        g=AdaptiveGamma();g.enhance(np.full((60,90,3),20,dtype=np.uint8))
        old=g.gamma;g.enhance(np.full((60,90,3),200,dtype=np.uint8))
        self.assertLessEqual(abs(g.gamma-old),.121)
    def test_deterministic_independent(self):
        one=AdaptiveGamma();two=AdaptiveGamma()
        image=np.random.default_rng(22).integers(0,256,(70,90,3),dtype=np.uint8)
        self.assertTrue(np.array_equal(one.enhance(image),two.enhance(image)))
    def test_invalid_data(self):
        g=AdaptiveGamma()
        with self.assertRaises(ValueError):g.enhance(np.ones((5,5),dtype=np.uint8))
if __name__=='__main__':unittest.main()

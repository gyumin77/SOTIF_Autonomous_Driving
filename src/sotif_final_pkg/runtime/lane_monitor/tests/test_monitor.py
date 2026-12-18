import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_utils import load_json, validate_map, provenance_errors, pixel_to_world, world_to_pixel
from vehicle_geometry import inspect_vehicle, world_geometry
from monitor_core import Monitor, nearest_segment
from lane_monitor_node import Recorder

HERE = Path(__file__).resolve().parents[1]


class ActualAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_json(HERE/'data/lane_boundaries.json')
        cls.g = load_json(HERE/'data/vehicle_geometry.json')

    def test_provenance_and_topology(self):
        self.assertEqual(validate_map(self.m), [])
        self.assertEqual(provenance_errors(self.m), [])

    def test_affine_roundtrip(self):
        p = np.array([[0, 0], [1180, 884], [500.3, 123.9]])
        np.testing.assert_allclose(world_to_pixel(pixel_to_world(p, self.m), self.m), p, atol=1e-10)

    def test_plane_edges_and_rotation(self):
        w, h = self.m['source_image']['size_px']
        p = pixel_to_world([[-.5, -.5], [w-.5, h-.5]], self.m)
        size = self.m['ground_plane']['size_m']
        yaw = self.m['ground_plane']['pose_xyz_rpy'][5]
        c, s = math.cos(yaw), math.sin(yaw)
        expected = np.array([[-size[0]/2, size[1]/2], [size[0]/2, -size[1]/2]])@np.array([[c,s],[-s,c]])
        np.testing.assert_allclose(p, expected, atol=1e-10)

    def test_vehicle_dimensions(self):
        fresh = inspect_vehicle(Path(self.g['sdf_path']))
        self.assertAlmostEqual(fresh['wheelbase_m'], 2.86)
        self.assertAlmostEqual(fresh['front_track_m'], 1.52)
        self.assertAlmostEqual(fresh['rear_track_m'], 1.571994)
        for wheel in fresh['wheels'].values():
            self.assertEqual(wheel['collision_radius_m'], .31265)

    def test_vehicle_rotation_uses_negative_y_forward(self):
        wheels, _ = world_geometry(self.g, 10, 20, math.pi/2)
        np.testing.assert_allclose(wheels['front_left_wheel']['center'], [11.41, 20.759998], atol=1e-9)

    def test_estimates_never_certified(self):
        self.assertFalse(self.m['validation']['alignment_verified'])
        self.assertLess(self.m['boundaries']['center']['observed_fraction'], .7)
        self.assertTrue(all(b['status']=='estimated_unverified' for b in self.m['boundaries'].values()))

    def test_detect_corrupt_world_coordinates(self):
        m = json.loads(json.dumps(self.m))
        m['boundaries']['outer']['world_xy_m'][0][0] += 1
        self.assertTrue(validate_map(m))

    def test_reject_nonfinite_pose(self):
        with self.assertRaises(ValueError):
            Monitor(self.m, self.g).evaluate(float('nan'), 0, 0)


class AnalyticContacts(unittest.TestCase):
    def setUp(self):
        def square(a):
            return [[-a,-a],[a,-a],[a,a],[-a,a]]
        self.m = {'boundaries': {n: {'world_xy_m': square(a), 'marking_width_m': .2,
                  'uncertainty_m': .05, 'direct_white_support': [True]*4}
                  for n,a in [('outer',10),('center',7),('inner',4)]}}
        self.g = {'wheels': {'wheel': {'center_model_xyz':[0,0,0], 'collision_radius_m':.3}},
                  'conservative_hull_model_xy':square(.3)}

    def test_closing_segment(self):
        d, i = nearest_segment(np.array([-10., 0]), self.m['boundaries']['outer']['world_xy_m'])
        self.assertEqual(d, 0)
        self.assertEqual(i, 3)

    def test_projection_and_uncertainty_are_distinct(self):
        check = Monitor(self.m,self.g).evaluate(9.56,0,0)['wheels']['wheel']['boundaries']['outer']
        self.assertTrue(check['possible_contact'])
        self.assertFalse(check['nominal_projection_overlap'])
        self.assertAlmostEqual(check['projected_clearance_m'], .04)

    def test_crossed_boundary_stays_departure(self):
        result = Monitor(self.m,self.g).evaluate(11,0,0)
        self.assertTrue(result['selected_band_departure_candidate'])
        self.assertFalse(result['possible_contact'])
        self.assertAlmostEqual(result['min_selected_band_margin_m'], -1.3)

    def test_lane_band(self):
        self.assertFalse(Monitor(self.m,self.g,'outer_band').evaluate(8,0,0)['selected_band_departure_candidate'])
        self.assertTrue(Monitor(self.m,self.g,'inner_band').evaluate(8,0,0)['selected_band_departure_candidate'])

    def test_explicit_odom_transform(self):
        result = Monitor(self.m,self.g,odom_transform=[3,4,math.pi/2]).evaluate(1,0,0)
        np.testing.assert_allclose([result['world_pose']['x_m'],result['world_pose']['y_m']],[3,5])


if __name__ == '__main__':
    unittest.main(verbosity=2)

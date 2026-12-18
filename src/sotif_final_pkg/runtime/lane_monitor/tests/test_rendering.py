"""Rendering-only orientation regressions; world data must remain untouched."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lane_monitor_node import MAP_TOP, render
from map_utils import load_json, overlay, pixel_to_world
from monitor_core import Monitor

HERE = Path(__file__).resolve().parents[1]


class Rendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lane_map = load_json(HERE/'data/lane_boundaries.json')
        cls.geometry = load_json(HERE/'data/vehicle_geometry.json')

    def test_complete_map_is_exactly_rotated_without_cropping(self):
        original = overlay(self.lane_map, annotate=False)
        height, width = original.shape[:2]
        image = render(self.lane_map)
        self.assertEqual(image.shape, (height+MAP_TOP+29, width, 3))
        np.testing.assert_array_equal(image[MAP_TOP:MAP_TOP+height], original[::-1, ::-1])
        # Repeat updates start from native pixels, never the previous frame.
        np.testing.assert_array_equal(render(self.lane_map), image)
        # Fit at 960x720 (and smaller/larger sizes) preserves both full extents.
        for viewport in [(960, 720), (640, 480), (1200, 900)]:
            scale = min(viewport[0]/image.shape[1], viewport[1]/image.shape[0])
            self.assertLessEqual(image.shape[1]*scale, viewport[0]+1e-9)
            self.assertLessEqual(image.shape[0]*scale, viewport[1]+1e-9)

    def test_failure_at_independent_rotated_pixel(self):
        width, height = self.lane_map['source_image']['size_px']
        u, v = 150, 200
        x, y = pixel_to_world([[u, v]], self.lane_map)[0]
        event = {'position': {'x_m': x, 'y_m': y}}
        image = render(self.lane_map, failures=[event])
        np.testing.assert_array_equal(image[MAP_TOP+height-1-v, width-1-u], [0, 0, 255])

    def test_vehicle_diagnostics_labels_and_world_data(self):
        result = Monitor(self.lane_map, self.geometry).evaluate(2, -3, .7)
        before = copy.deepcopy((self.lane_map, result))
        # Suppressing glyphs isolates all geometry, including asymmetric wheel
        # symbols, raw axes, heading, hull and wheel disks.
        with patch('cv2.putText') as text:
            image = render(self.lane_map, result, diagnostic=True)
            labels = {call.args[1] for call in text.call_args_list}
            self.assertTrue({'FL', 'FR', 'RL', 'RR'} <= labels)
            self.assertTrue(all(call.args[3] == cv2.FONT_HERSHEY_SIMPLEX
                                for call in text.call_args_list))
        self.assertEqual((self.lane_map, result), before)
        with patch('cv2.rotate', side_effect=lambda im, _: im.copy()), patch('cv2.putText'):
            native = render(self.lane_map, result, diagnostic=True)
        height = self.lane_map['source_image']['size_px'][1]
        np.testing.assert_array_equal(image[MAP_TOP:MAP_TOP+height],
                                      native[MAP_TOP:MAP_TOP+height][::-1, ::-1])


if __name__ == '__main__':
    unittest.main()

"""Controlled visibility, curvature, and box-marking regressions."""
import cv2

from compare_geometry import evaluate, test_scenes as scenes


def test_experimental_geometry_on_controlled_frames():
    cv2.setNumThreads(1)
    for scene, _, image, anchor, truth in scenes():
        records = {row['algorithm']: row for row in evaluate(image, anchor, truth)}
        if scene == 'rectangle_only':
            assert not any(row['accepted'] for row in records.values())
        if scene in ('straight', 'curved', 'dashed', 'glare'):
            assert records['v48_curve']['accepted']
            assert records['v48_curve']['center_mae'] < 2.
        for base, refined in (('v46_global', 'v49_global'), ('v46_lower', 'v49_lower')):
            assert records[base]['accepted'] == records[refined]['accepted']
            if records[base]['center_mae'] is not None:
                assert records[refined]['center_mae'] <= records[base]['center_mae'] + 2.

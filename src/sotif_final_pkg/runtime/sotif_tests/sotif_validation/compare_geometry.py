"""Controlled identical-frame V4.6 / V4.8 geometry comparison."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import partial
from pathlib import Path
import time

import cv2
import numpy as np

from curve_search_v48 import search_curve
from core_v46 import H, H_INV, ROWS, ROI_START, LaneMeasure, search_lower_lane, search_lower_reacquire
from marking_guard_v46 import MarkingGuard
from refined_search_v49 import search_global_refined, search_lower_refined


def test_scenes():
    """Produce images and evaluator-only edge annotations from one fixed prior."""
    y = np.arange(480)
    t = (y - ROI_START - 90.) / 90.
    fixed_prior = LaneMeasure((320.,) * 3, (245.,) * 3, (395.,) * 3,
                              (150.,) * 3, .9, 3, 'PREVIOUS_FRAME')
    for scene in ('straight', 'curved', 'dashed', 'glare', 'rectangle', 'rectangle_only'):
        for variation in (-1, 0, 1):
            rng = np.random.default_rng(1200 + variation)
            road = np.clip(rng.normal(48., 2.8, (480, 640)), 0, 255).astype('uint8')
            curve = scene in ('curved', 'dashed', 'glare')
            offset = (25. * t * t + 24. * t if curve else 5. * t) * (variation or 1)
            offset = np.clip(offset, -80., 80.) + 7. * variation
            left = 245. + offset
            right = 395. + offset
            if scene != 'rectangle_only':
                for side, xs in enumerate((left, right)):
                    points = np.column_stack((np.rint(xs).astype(np.int32), y))
                    if scene == 'dashed':
                        for first in range(220 - side * 8, 479, 46):
                            cv2.polylines(road, [points[first:first + 27]], False, 216, 6)
                    else:
                        cv2.polylines(road, [points], False, 216, 6)
            if scene in ('rectangle', 'rectangle_only'):
                # Aligned with a plausible lane pair in the previous frame.
                cv2.rectangle(road, (244 + 3 * variation, 302), (397 + 3 * variation, 463), 248, 7)
            camera = cv2.warpPerspective(road, H_INV, (640, 480))
            if scene == 'glare':
                yy, xx = np.ogrid[:480, :640]
                glare = np.exp(-((xx - 325 - 35 * variation) / 100.)**2 - ((yy - 385) / 55.)**2)
                camera = np.clip(camera + 168 * glare, 0, 255).astype('uint8')
            rows = np.array(ROWS) + ROI_START
            truth = None if scene == 'rectangle_only' else (left[rows], right[rows])
            yield scene, variation, cv2.cvtColor(camera, cv2.COLOR_GRAY2BGR), fixed_prior, truth


def evaluate(image, anchor, truth):
    searches = [('v46_lower', search_lower_lane), ('v46_global', search_lower_reacquire),
                ('v48_curve', search_curve),
                ('v48_extended', partial(search_curve, extended_view=True)),
                ('v49_lower', search_lower_refined), ('v49_global', search_global_refined)]
    for name, search in searches:
        start = time.perf_counter_ns()
        counts = Counter()
        guard = MarkingGuard(image, H, anchor.widths)
        candidate = search(image, anchor, candidate_guard=guard, diagnostics=counts)
        row = dict(algorithm=name, accepted=int(candidate is not None),
                   milliseconds=round((time.perf_counter_ns() - start) / 1e6, 3),
                   left_mae=None, right_mae=None, center_mae=None, center_max=None,
                   false_accept=int(candidate is not None and truth is None),
                   missed=int(candidate is None and truth is not None),
                   reasons=dict(counts + guard.counts))
        if candidate is not None and truth is not None:
            left, right = truth
            center_error = np.abs(np.asarray(candidate.centers) - (left + right) / 2.)
            row.update(left_mae=float(np.abs(candidate.lefts - left).mean()),
                       right_mae=float(np.abs(candidate.rights - right).mean()),
                       center_mae=float(center_error.mean()), center_max=float(center_error.max()))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for scene, variant, image, anchor, truth in test_scenes():
        cv2.imwrite(str(args.output / f'{scene}_{variant}.png'), image)
        rows.extend(dict(scene=scene, variation=variant, **row)
                    for row in evaluate(image, anchor, truth))
    with (args.output / 'geometry.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scene'], row['algorithm']].append(row)
    for (scene, algorithm), group in grouped.items():
        error = [r['center_mae'] for r in group if r['center_mae'] is not None]
        center = f'{np.mean(error):.2f}px' if error else 'n/a'
        print(scene, algorithm, f'center MAE={center}',
              f'accepted={sum(r["accepted"] for r in group)}/{len(group)}',
              f'false={sum(r["false_accept"] for r in group)}',
              f'p50={np.median([r["milliseconds"] for r in group]):.2f}ms')


if __name__ == '__main__':
    main()

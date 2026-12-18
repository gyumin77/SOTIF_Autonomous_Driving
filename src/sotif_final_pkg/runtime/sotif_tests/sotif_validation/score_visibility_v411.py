"""Score visibility methods against independent visible-paint annotations."""
import argparse
import json
from pathlib import Path

import numpy as np

from visibility_v411 import METHODS


def label_metrics(frames, reference):
    aggregate = {}
    for method in METHODS:
        errors = {key: {} for key in ('left', 'right', 'dual_center', 'inferred_center')}
        claims = {'left': 0, 'right': 0}
        for item in reference:
            stamp = item['stamp_ns']
            prediction = frames.get(stamp, {}).get('methods', {}).get(method, {})
            for side in ('left', 'right'):
                boundary = prediction.get(side, {})
                if boundary.get('kind') != 'measured':
                    continue
                if item.get(f'{side}_unobservable') is True:
                    claims[side] += 1
                for row, (label, estimate) in enumerate(zip(item[side], boundary['xs'])):
                    if label is not None:
                        errors[side][(stamp,row)] = estimate - label
            evidence = prediction.get('evidence')
            if evidence not in ('dual_candidate', 'partial_hypothesis'):
                continue
            category = 'dual_center' if evidence == 'dual_candidate' else 'inferred_center'
            for row, (l, r, estimate) in enumerate(zip(item['left'], item['right'], prediction['centers'])):
                if l is not None and r is not None:
                    errors[category][(stamp,row)] = estimate - (l + r) / 2.
        aggregate[method] = (errors, claims)
    common = {key: set.intersection(*(set(errors[key]) for errors, _ in aggregate.values()))
              for key in ('left', 'right', 'dual_center', 'inferred_center')}
    def stat(numbers):
        if not numbers:
            return dict(rows=0, mae_px=None, rmse_px=None, max_px=None)
        return dict(rows=len(numbers), mae_px=float(np.mean(np.abs(numbers))),
                    rmse_px=float(np.sqrt(np.mean(np.square(numbers)))), max_px=float(np.max(np.abs(numbers))))
    return {method: dict(
        per_available_row={key: stat(list(table.values())) for key, table in errors.items()},
        common_rows={key: stat([table[row] for row in sorted(common[key])]) for key, table in errors.items()},
        side_reported_when_marked_unobservable=claims,
    ) for method, (errors, claims) in aggregate.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('labels', type=Path)
    args = parser.parse_args()
    frames = {x['stamp_ns']: x for x in map(json.loads, args.predictions.read_text().splitlines())}
    reference = json.loads(args.labels.read_text())['samples']
    print(json.dumps(dict(annotated_frames=len(reference), metrics=label_metrics(frames, reference),
                          classification='INCONCLUSIVE'), indent=2))


if __name__ == '__main__':
    main()

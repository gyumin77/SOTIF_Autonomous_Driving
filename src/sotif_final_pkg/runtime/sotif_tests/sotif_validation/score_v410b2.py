"""Score acquisition outputs against independently read visible BEV rows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def score(ref, prediction):
    left, right = ref['left'], ref['right']
    measured_left = prediction.get('measured_lefts')
    measured_right = prediction.get('measured_rights', prediction.get('rights'))
    inferred_left = prediction.get('inferred_lefts')
    inferred_center = prediction.get('inferred_centers')
    data = dict(measured_left=(left, measured_left), measured_right=(right, measured_right),
                inferred_left_visible_rows=(left, inferred_left))
    known_center = [(l + r) / 2 if l is not None and r is not None else None
                    for l, r in zip(left, right)]
    if measured_left and measured_right:
        data['dual_center'] = known_center, [(l + r) / 2 for l, r in zip(measured_left, measured_right)]
    data['inferred_center_visible_rows'] = known_center, inferred_center
    return {key: [p - a for p, a in zip(pred or [None] * 3, truth)
                  if a is not None and p is not None]
            for key, (truth, pred) in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    args = parser.parse_args()
    reference = json.loads(args.labels.read_text())
    replays = {}
    errors = defaultdict(list)
    frames = []
    for item in reference['samples']:
        replay = item['replay']
        if replay not in replays:
            replays[replay] = {x['stamp_ns']: x for x in map(json.loads, (
                args.labels.parent / replay / 'frames.jsonl').read_text().splitlines())}
        prediction = replays[replay][item['stamp_ns']]
        row_errors = score(item, prediction)
        for label, values in row_errors.items():
            errors[label].extend(values)
        frames.append(dict(stamp_ns=item['stamp_ns'], replay=replay, state=prediction['state'],
                           row_errors_px=row_errors))
    metrics = {key: dict(rows=len(vals), mae=float(np.mean(np.abs(vals))) if vals else None,
                         rmse=float(np.sqrt(np.mean(np.square(vals)))) if vals else None,
                         max=float(np.max(np.abs(vals))) if vals else None)
               for key, vals in errors.items()}
    print(json.dumps(dict(classification='INCONCLUSIVE', notes=reference['notes'],
                          annotated_frames=len(frames), metrics=metrics, frames=frames), indent=2))


if __name__ == '__main__':
    main()

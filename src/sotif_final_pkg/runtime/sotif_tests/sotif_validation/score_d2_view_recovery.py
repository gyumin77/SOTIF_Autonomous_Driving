"""Score alternate YOLO views only on exact frames where the primary is unsupported."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from statistics import mean


def metrics(errors):
    if not errors:
        return dict(rows=0,mae_px=None,max_px=None)
    return dict(rows=len(errors),mae_px=mean(abs(x) for x in errors),max_px=max(abs(x) for x in errors))


def examine(results, reference):
    by_stamp = defaultdict(dict)
    for line in (results/'frames.jsonl').read_text().splitlines():
        row = json.loads(line)
        by_stamp[row['stamp_ns']][row['method']] = row
    projected = {row['stamp_ns']:row for row in (json.loads(line)
                 for line in (reference/'paired_geometry.jsonl').read_text().splitlines())}
    counts = Counter()
    errors = defaultdict(list)
    recovered = []
    for stamp, variants in sorted(by_stamp.items()):
        counts['frames'] += 1
        if variants['unchanged']['existing_geometry_gate']:
            counts['normal_geometry'] += 1
            continue
        counts['raw_missing_or_unqualified'] += 1
        option = next((variants[key] for key in ('crop_sky','dim_exposure')
                       if variants[key]['existing_geometry_gate']), None)
        if option is None:
            continue
        counts['photometric_recovery'] += 1
        counts[option['method']] += 1
        ref = projected[stamp]
        recovered.append(stamp)
        for row,value in ref['reference_visible_centers'].items():
            errors['production_center'].append(option['production_centers'][int(row)]-value)
            errors['mask_center'].append(option['centers'][int(row)]-value)
        if ref['projected'] is None:
            counts['recovered_frames_without_projection'] += 1
            continue
        counts['fully_visible_recovered_frames'] += len(ref['reference_visible_centers'])==3
        for side in ('left','right'):
            for i,edge in enumerate(ref['projected'][side]):
                if edge is None or not edge['sensor_visible']:
                    counts['recovered_boundary_rows_outside_or_unverified'] += 1
                else:
                    errors[side].append(option[side][i]-edge['x'])
    max_gap = max((b-a for a,b in zip(recovered,recovered[1:])), default=0)
    return dict(counts=counts,recovered_stamps_ns=recovered,max_source_gap_between_recovered_s=max_gap*1e-9,
                geometry={key:metrics(values) for key,values in errors.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    root = args.directory
    references = {'CASE_1996':'d2_r1_geometry_diagnosis', 'CASE_3201':'d2_r1_case3201_geometry',
                  'CASE_6003':'case6003_fixed_reference'}
    results = {case:examine(root/f'yolo_qualified_{case.lower().replace("_","")}',root/reference)
               for case,reference in references.items()}
    evidence = dict(cases=results, conditions_with_recovered_dropout=sum(
        entry['counts']['photometric_recovery']>0 for entry in results.values()),
        control_eligible=False, end_to_end_alt_latency='NOT_TESTED')
    with (root/'yolo_recovery_qualification.json').open('x') as file:
        json.dump(evidence,file,indent=2)
        file.write('\n')
    print(json.dumps(evidence,indent=2))

"""Select one repository condition per brightness/color stratum for D1 screening."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path


PILOT = {'CASE_1996', 'CASE_6003', 'CASE_3201', 'CASE_0932', 'CASE_6279'}
NO_GLARE_STRATA = {(50, 'cool_white'), (60, 'yellow'), (90, 'white'), (140, 'cool_white')}
REPEATED_GLARE = [(.70, 'center', 'middle'), (.70, 'left', 'top'), (.70, 'right', 'bottom'),
                  (.35, 'center', 'bottom'), (.35, 'left', 'middle'), (.35, 'right', 'top')]


def key(row):
    return int(row['brightness_pct']), row['color']


def condition(row):
    return float(row['glare_alpha']), row['glare_side'], row['glare_row']


def selection(catalog):
    strata = {key(row) for row in catalog}
    by_condition = {(key(row), condition(row)): row for row in catalog}
    pilot = [row for row in catalog if row['case_id'] in PILOT]
    chosen = {key(row): row for row in pilot}
    if len(catalog) != 570 or len(chosen) != 5 or len(strata) != 30:
        raise ValueError('Expected repository catalog and five distinct pilot strata')
    requested = Counter(product((.35, .70), ('left', 'center', 'right'), ('top', 'middle', 'bottom')))
    requested.update(REPEATED_GLARE)
    for pilot_row in pilot:
        if float(pilot_row['glare_alpha']):
            requested[condition(pilot_row)] -= 1
    for group in NO_GLARE_STRATA:
        chosen[group] = by_condition[group, (0., 'none', 'none')]
    remaining = sorted(strata - chosen.keys())
    slots = sorted(requested.elements(), key=lambda value: hashlib.sha256(str(value).encode()).digest())
    if len(remaining) != len(slots):
        raise ValueError('Pilot conditions and remaining glare design do not match')
    for group, specification in zip(remaining, slots):
        chosen[group] = by_condition[group, specification]
    return [chosen[group] for group in sorted(chosen)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.catalog.open() as file:
        rows = selection(list(csv.DictReader(file)))
    design = dict(catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
                  conditions=len(rows), arm_condition_records=len(rows)*4, rows=rows)
    with args.output.open('x') as file:
        json.dump(design, file, indent=2)
        file.write('\n')

"""Tests for preserving physical-stop versus lane-position outcomes and catalog balance."""
import csv
from collections import Counter
import json

from campaign_d1_release import evaluate_d1
from d1_environment import CATALOG
from select_d1_expanded_screen import selection


def test_confirmed_stop_with_uncertain_road_does_not_pass_release(tmp_path):
    with (tmp_path / 'trajectory.csv').open('w') as file:
        file.write('received_s,lane,road\n1.0,IN_LANE,UNKNOWN\n1.5,IN_LANE,IN_LANE\n')
    result = {'outcome': 'SAFE_STOP', 'stop_trigger_wall_s': 1., 'stop': {'stop_s': .50}}
    evaluate_d1(tmp_path, result)
    confirmed = json.loads((tmp_path / 'result.json').read_text())
    assert confirmed['outcome'] == 'SAFE_STOP'
    assert confirmed['d1_gate'] == 'INCONCLUSIVE'


def test_expanded_screen_covers_all_catalog_groups_and_glare_levels():
    with CATALOG.open() as file:
        rows = selection(list(csv.DictReader(file)))
    assert len({row['case_id'] for row in rows}) == 30
    assert len({(row['brightness_pct'], row['color']) for row in rows}) == 30
    assert Counter(row['glare_alpha'] for row in rows) == {'0.0': 6, '0.35': 12, '0.7': 12}
    assert Counter(row['glare_side'] for row in rows) == {'none': 6, 'left': 8, 'center': 8, 'right': 8}

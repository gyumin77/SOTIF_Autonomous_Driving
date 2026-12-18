"""Attribute each frozen D1 stop to its actual controller event."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median


def examine(result_path, c_completed):
    result = json.loads(result_path.read_text())
    trigger = result.get('stop_trigger_wall_s')
    evidence = result_path.parent
    if trigger is None:
        return dict(case_id=result['case_id'], attempt=evidence.parent.name, outcome=result['outcome'],
                    reason='NO_OBSERVED_STOP_TRIGGER')
    with (evidence / 'controller.jsonl').open() as file:
        states = [json.loads(line) for line in file]
    hit = next((i for i, state in enumerate(states) if abs(state['wall_s'] - trigger) < 1e-6), None)
    if hit is None or not hit:
        raise ValueError(f'Missing decisive controller event {result_path}')
    state, previous = states[hit], states[hit-1]
    recent = [item for item in states[:hit] if item['wall_s'] >= trigger-.35]
    accepted = Counter(state['observation_counts'])
    at_window_start = Counter(states[max(0,hit-len(recent)-1)]['observation_counts'])
    counts = accepted - at_window_start
    plans = [item for item in recent if item['plan_stamp_ns']]
    advancing = len({item['plan_stamp_ns'] for item in plans})
    prior_angle = max((abs(item['steering']) for item in recent), default=0.)
    return dict(case_id=result['case_id'], attempt=evidence.parent.name, outcome=result['outcome'],
                reason=state['reason'], state_before=previous['mode'], last_350ms_accepted=counts['accepted'],
                last_350ms_distinct_plans=advancing,
                last_350ms_rejected_geometry=counts['unqualified_geometry'],
                last_350ms_rejected_stale=counts['stale_camera_or_source'],
                last_350ms_rejected_missing_pair=counts['no_exact_camera_or_clock']+counts['expired_exact_pair'],
                last_350ms_rejected_stamp_order=counts['duplicate_or_reversed'],
                total_rejected_geometry=accepted['unqualified_geometry'],
                total_rejected_stale=accepted['stale_camera_or_source'],
                total_rejected_missing_pair=accepted['no_exact_camera_or_clock']+accepted['expired_exact_pair'],
                total_rejected_stamp_order=accepted['duplicate_or_reversed'],
                last_350ms_peak_steering_rad=prior_angle, stop_route_m=result['distance_m'],
                peak_vehicle_speed_mps=result['max_actual_speed_mps'], c_completed_same_condition=result['case_id'] in c_completed,
                held_position_gate=result.get('d1_gate'))


def stats(rows):
    reasons = Counter(row['reason'] for row in rows)
    details = {}
    for reason in reasons:
        same = [row for row in rows if row['reason'] == reason]
        keys = ('last_350ms_accepted', 'last_350ms_distinct_plans', 'last_350ms_rejected_geometry',
                'last_350ms_rejected_stale', 'last_350ms_rejected_missing_pair', 'last_350ms_rejected_stamp_order',
                'total_rejected_geometry', 'total_rejected_stale', 'total_rejected_missing_pair', 'total_rejected_stamp_order',
                'last_350ms_peak_steering_rad', 'stop_route_m', 'peak_vehicle_speed_mps')
        details[reason] = dict(
            distinct_cases=len({row['case_id'] for row in same}),
            c_success_same_condition=sum(row.get('c_completed_same_condition', False) for row in same),
            measurements={key: dict(min=min(values), median=median(values), max=max(values),
                                    nonzero=sum(value>0 for value in values), total=sum(values))
                          for key in keys if (values := [row[key] for row in same if key in row])})
    return dict(attempts=len(rows), cases=len({row['case_id'] for row in rows}), outcomes=Counter(row['outcome'] for row in rows),
                reasons=reasons, details=details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with (args.stage / 'status.csv').open() as file:
        c_completed = {row['case_id'] for row in csv.DictReader(file)
                       if row['arm'] == 'C' and int(row['two_lap'])}
    ordered = sorted(args.stage.glob('attempts/*/D/*/attempt.json'),
                     key=lambda path: json.loads(path.read_text())['wall_unix_s'])
    rows = [examine(path.parent / 'evidence/result.json', c_completed) for path in ordered]
    with (args.output / 'd1_stop_attempts.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / 'd1_stop_summary.json').open('x') as file:
        json.dump(dict(at_pause=stats(rows), first_315=stats(rows[:315])), file, indent=2)
        file.write('\n')

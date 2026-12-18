"""Read durable D1 evidence without touching the experiment lock or the queues."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics


ARMS = ('A', 'B', 'C', 'D')
ENDPOINTS = ('TWO_LAPS_COMPLETE', 'SAFE_STOP', 'SAFE_STATIONARY', 'LANE_DEPARTURE',
             'UNSAFE_CONTINUED_MOTION', 'INVALID_SETUP')
SETUP_FAILURE = 'INVALID_SETUP'


def load_attempts(stage):
    results = []
    for identity in stage.glob('attempts/*/*/*/attempt.json'):
        result = identity.parent / 'evidence/result.json'
        if result.is_file():
            metadata = json.loads(identity.read_text())
            data = json.loads(result.read_text())
            results.append((metadata, data, str(result.relative_to(stage.parent))))
    return sorted(results, key=lambda item: item[0]['wall_unix_s'])


def collect(stage, rows, max_attempts):
    attempts = load_attempts(stage)
    per_record = {(row['case_id'], row['arm']): Counter() for row in rows}
    durations = []
    breakdown = {arm: {'outcomes': Counter(), 'perception_p95_ms': [], 'stop_distance_m': []}
                 for arm in ARMS}
    for meta, result, _ in attempts:
        arm, case = meta['arm'], meta['case_id']
        outcome = result['outcome']
        per_record[case, arm][outcome] += 1
        arm_summary = breakdown[arm]
        arm_summary['outcomes'][outcome] += 1
        if outcome == SETUP_FAILURE:
            continue
        durations.append(result['elapsed_s'])
        latency = result.get('image_to_detection_latency', {}).get('p95_ms')
        if latency is not None:
            arm_summary['perception_p95_ms'].append(latency)
        if outcome == 'SAFE_STOP':
            arm_summary['stop_distance_m'].append(result['stop']['stop_m'])

    terminal = {k for k, counts in per_record.items()
                if counts['TWO_LAPS_COMPLETE'] or sum(counts.values()) - counts[SETUP_FAILURE] >= max_attempts}
    for arm, summary in breakdown.items():
        outcomes = summary['outcomes']
        summary['condition_records_terminal'] = sum(record[1] == arm for record in terminal)
        summary['valid_attempts'] = sum(outcomes.values()) - outcomes[SETUP_FAILURE]
    cases = {case for case, _ in per_record}
    complete_cases = sorted(case for case in cases if all((case, arm) in terminal for arm in ARMS))
    summary = dict(records=len(rows), terminal=len(terminal), pending=len(rows)-len(terminal),
                   fully_matched_cases=complete_cases, valid_attempts=len(durations),
                   valid_duration_median_s=statistics.median(durations) if durations else None,
                   valid_duration_range_s=[min(durations), max(durations)] if durations else None,
                   arms=breakdown)
    return attempts, summary


def write_attempts(path, attempts):
    fields = ('case_id', 'arm', 'attempt', 'outcome', 'elapsed_s', 'laps', 'distance_m',
              'lane_departure_sim_s', 'road_departure_sim_s', 'lane_uncertain_n',
              'stop_s', 'stop_m', 'detection_latency_pairs', 'detection_latency_p95_ms', 'evidence')
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for meta, result, evidence in attempts:
            departure = result.get('departure', {})
            stop = result.get('stop') or {}
            latency = result.get('image_to_detection_latency', {})
            writer.writerow((meta['case_id'], meta['arm'], meta['id'], result['outcome'],
                             result.get('elapsed_s'), result.get('laps'), result.get('distance_m'),
                             departure.get('lane'), departure.get('road'),
                             result.get('lane_counts', {}).get('UNKNOWN'), stop.get('stop_s'),
                             stop.get('stop_m'), latency.get('n'), latency.get('p95_ms'), evidence))


def plot_attempts(path, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), layout='constrained')
    outcomes = list(ENDPOINTS)
    outcomes += sorted({outcome for data in summary['arms'].values() for outcome in data['outcomes']}
                       - set(ENDPOINTS))
    bottom = [0] * len(ARMS)
    for outcome in outcomes:
        counts = [summary['arms'][arm]['outcomes'][outcome] for arm in ARMS]
        if any(counts):
            axis.bar(ARMS, counts, bottom=bottom, label=outcome.replace('_', ' ').capitalize())
            bottom = [previous + count for previous, count in zip(bottom, counts)]
    axis.set_title(f"Observed environmental attempts · {summary['terminal']}/{summary['records']} records terminal")
    axis.set_ylabel('Attempts')
    axis.set_xlabel('D = conservative D1')
    if any(bottom):
        axis.legend(loc='upper left', bbox_to_anchor=(1, 1))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--phase', choices=('screen', 'final'), default='screen')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.directory / 'plan.json').read_text())
    screen = args.phase == 'screen'
    attempts, summary = collect(args.directory / args.phase,
                                plan['screen_rows' if screen else 'rows'],
                                1 if screen else plan['max_valid_attempts'])
    args.output.mkdir(exist_ok=True, parents=True)
    write_attempts(args.output / 'observed_attempts.csv', attempts)
    plot_attempts(args.output / 'observed_outcomes.png', summary)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()

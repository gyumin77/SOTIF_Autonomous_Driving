"""Summarize exact observer and blackout timestamps with bag coverage checks."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sqlite3
import struct

import numpy as np

from observe_gate import in_blackout


def jsonl(path):
    if path.is_file():
        with path.open() as stream:
            return [json.loads(line) for line in stream]
    return []


def values(lines, token):
    return [json.loads(line.split(token, 1)[1]) for line in lines if token in line]


def latency(values):
    if not values:
        return None
    median, p95 = np.percentile(values, [50, 95])
    return dict(count=len(values), p50=round(float(median), 3), p95=round(float(p95), 3),
                max=round(max(values), 3))


def cdr_stamp(header):
    if header[:2] in (b'\x00\x00', b'\x00\x01') and len(header) == 12:
        sec, ns = struct.unpack('<iI' if header[1] == 1 else '>iI', header[4:])
        return sec * 10**9 + ns
    return None


def bag_metrics(trial, frame_ids):
    db = (trial / 'input_bag/input_bag_0.db3').resolve()
    if not db.is_file():
        return {}, frame_ids, set()
    with sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True) as connection:
        counts = dict(connection.execute(
            'SELECT name, count(messages.id) FROM topics LEFT JOIN messages '
            'ON topics.id = messages.topic_id GROUP BY topics.id'))
        headers = connection.execute(
            'SELECT substr(data,1,12) FROM messages JOIN topics ON topics.id = messages.topic_id '
            'WHERE name = ?', ('/sotif/adaptive_gamma/enhanced_image_raw',))
        recorded = {cdr_stamp(header) for header, in headers}
        detection_headers = connection.execute(
            'SELECT substr(data,1,12) FROM messages JOIN topics ON topics.id = messages.topic_id '
            'WHERE name = ?', ('/detections',))
        detection_stamps = {cdr_stamp(header) for header, in detection_headers}
    return counts, frame_ids - recorded, detection_stamps


def window(start, end, timeline):
    durations = Counter()
    segments = []
    state = 'UNKNOWN'
    last = start
    for transition in timeline:
        stamp, current = transition['monotonic'], transition['current']
        if stamp <= start:
            state = current
        elif stamp >= end:
            break
        elif current != state:
            segments.append((state, last, stamp))
            durations[state] += stamp - last
            state, last = current, stamp
    segments.append((state, last, end))
    durations[state] += end - last
    lost = [(a, b) for mode, a, b in segments if mode == 'LOST']
    return {
        'durations_s': {mode: round(elapsed, 4) for mode, elapsed in durations.items()},
        'segments': [{'state': mode, 'start_s': round(a - start, 4),
                      'end_s': round(b - start, 4)} for mode, a, b in segments],
        'first_lost_s': round(lost[0][1] - lost[0][0], 4) if lost else None,
        'max_lost_s': round(max(b - a for a, b in lost), 4) if lost else 0.,
        'state_before_end': state,
    }


def summarize(trial):
    case_dirs = list(trial.glob('two_lap_*/CASE_6003'))
    if len(case_dirs) != 1 or not (case_dirs[0] / 'case_result.json').is_file():
        return {'trial': trial.name, 'classification': 'INCONCLUSIVE', 'reason': 'missing case result'}
    case = case_dirs[0]
    result = json.loads((case / 'case_result.json').read_text())
    metrics = {key: result[key] for key in ('outcome', 'reason', 'laps_completed',
                                           'distance_forward_m', 'camera_frames')}
    metrics['trial'] = trial.name
    if not (case / 'driving_stack.log').is_file():
        metrics['classification'] = 'INCONCLUSIVE'
        return metrics
    lines = (case / 'driving_stack.log').read_text(errors='replace').splitlines()
    boundaries = {event['event']: event for event in values(lines, 'V43_BLACKOUT_EVENT ')}
    frames = jsonl(trial / 'observer_frames.jsonl')
    transitions = [event for event in jsonl(trial / 'observer_events.jsonl') if event['type'] == 'mode']
    counts, missing, detections = bag_metrics(trial, {frame['stamp_ns'] for frame in frames})
    metrics.update(observer_frames=len(frames), bag_messages=counts,
                   observer_stamps_missing_in_bag=len(missing),
                   callback_latency_ms=latency([f['duration_ms'] for f in frames]),
                   search_callback_latency_ms=latency([f['duration_ms'] for f in frames if f['searches']]))
    if not {'START', 'END'} <= boundaries.keys():
        metrics.update(classification='INCONCLUSIVE', blackout='No complete blackout window')
        return metrics
    start, end = (boundaries[key]['time_monotonic'] for key in ('START', 'END'))
    measured = [frame for frame in frames if in_blackout(frame['monotonic_ns'] / 1e9, start, end)]
    counts_start = boundaries['START']['gate_counts']
    counts_end = boundaries['END']['gate_counts']
    blocked = {key: counts_end.get(key, 0) - counts_start.get(key, 0)
               for key in ('detection_blocked', 'lane_blocked')}
    accepts = values(lines, 'V46_YOLO_ACCEPT ')
    stamps = [event['stamp_ns'] for event in accepts if 'stamp_ns' in event]
    accepted_during = [e for e in accepts if in_blackout(e['monotonic'], start, end)]
    recovered = [e['monotonic'] for e in accepts if e['monotonic'] >= end]
    events = [e for e in values(lines, 'V46_REACQ_EVENT ') if in_blackout(e['monotonic'], start, end)]
    confirms = [e for e in events if e['event'] == 'CONFIRMED']
    states = window(start, end, transitions)
    after_confirm = window(confirms[0]['monotonic'], end, transitions) if confirms else None
    post_reacq_lost = after_confirm['durations_s'].get('LOST', 0.) if after_confirm else None
    # The observer publishes the TRACKING transition on its next timer tick.
    if after_confirm and after_confirm['segments'][0]['state'] == 'LOST':
        post_reacq_lost -= after_confirm['segments'][0]['end_s']
    post_reacq_lost = round(max(0., post_reacq_lost), 4) if post_reacq_lost is not None else None
    diagnostics = values(lines, 'V46_SEARCH_DIAG ')
    reasons = Counter()
    for entry in diagnostics:
        if in_blackout(entry['monotonic'], start, end):
            reasons.update(entry['search'])
            reasons.update(entry['marking'])
    metrics.update(
        blackout_s=round(end - start, 6), blocked=blocked, yolo_accepted=len(accepted_during),
        yolo_stamp_count=len(stamps), duplicate_yolo_stamps=len(stamps) - len(set(stamps)),
        yolo_stamps_missing_in_bag=len(set(stamps) - detections),
        yolo_return_s=round(recovered[0] - end, 4) if recovered else None,
        reacquisitions=len(confirms),
        first_reacq_s=round(confirms[0]['monotonic'] - start, 4) if confirms else None,
        blackout_camera_frames=len(measured),
        blackout_observer_stamps_missing=sum(f['stamp_ns'] in missing for f in measured),
        search_attempt_frames=sum(bool(f['searches']) for f in measured),
        search_accepted_frames=sum(f['counters'].get('search_accepted', 0) for f in measured),
        post_reacq_lost_s=post_reacq_lost,
        gate_decisions=dict(Counter(e['gate']['decision'] for e in events if e['event'] == 'GATE')),
        search_rejections=dict(reasons), **states,
    )
    if (not transitions or not measured or not all(blocked.values())
            or metrics['blackout_observer_stamps_missing']):
        metrics['classification'] = 'INCONCLUSIVE'
    else:
        timing = metrics['search_callback_latency_ms']
        passed = (not accepted_during and bool(confirms) and post_reacq_lost == 0.
                  and states['state_before_end'] == 'TRACKING' and timing and timing['p95'] <= 33.3)
        metrics['classification'] = 'PASS' if passed else 'FAIL'
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    print(json.dumps([summarize(trial) for trial in sorted(args.root.resolve().glob('trial_*'))],
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Summarize an OBSERVE trial while retaining the original acceptance criteria."""
import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_observe import jsonl, latency, values
from summarize_v410b2 import measure_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    case, = args.trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    events = {item['event']: item['time_monotonic'] for item in values(
        case.read_text(errors='replace').splitlines(), 'V43_BLACKOUT_EVENT ')}
    start, end = events['START'], events['END']
    rows = jsonl(args.trial / 'observer_frames.jsonl')
    blackout = [item for item in rows if start <= item['monotonic_ns'] * 1e-9 < end]
    measured = [item for item in blackout if 'v411_perspective' in item['partial']]
    counts = Counter(item['partial']['v411_perspective'].get('evidence', 'unavailable') for item in measured)
    states = Counter(item['partial']['v411_perspective']['state'] for item in measured)
    search = [item for item in blackout if item['searches']]
    baseline = measure_trial(args.trial)
    summary = dict(**baseline, v411=dict(perspective_blackout_frames=len(measured), evidence=counts,
                                       states=states, control_eligible=False,
                                       shadow_search_callback_ms=latency([item['duration_ms'] for item in search]),
                                       shadow_error_frames=sum(item['partial']['reason'] == 'shadow_error'
                                                               for item in rows)))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

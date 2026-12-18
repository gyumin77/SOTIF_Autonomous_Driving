"""Measure shadow initialization, expiry and coverage separately from V4.9."""
import argparse
from collections import Counter
import json
from pathlib import Path

from observe_gate import in_blackout
from partial_policy_v410 import PartialPolicy
from summarize_observe import jsonl, latency, summarize, values, window


def measure_trial(trial):
    original = summarize(trial)
    cases = list(trial.glob('two_lap_*/CASE_6003/driving_stack.log'))
    if len(cases) != 1:
        return dict(original=original, shadow=dict(classification='INVALID_SETUP'))
    lines = cases[0].read_text(errors='replace').splitlines()
    boundaries = {x['event']: x['time_monotonic']
                  for x in values(lines, 'V43_BLACKOUT_EVENT ')}
    if not {'START', 'END'} <= boundaries.keys():
        return dict(original=original, shadow=dict(classification='INVALID_SETUP'))
    start, end = (boundaries[key] for key in ('START', 'END'))
    frames = jsonl(trial / 'observer_frames.jsonl')
    detections = jsonl(trial / 'shadow_detections.jsonl')
    prep = [x for x in frames if x['monotonic_ns'] * 1e-9 < start
            and x['partial']['reason'] == 'normal_visual_dual']
    confirmed = [x for x in detections if x['monotonic'] < start
                 and x['result']['state'] == 'IMAGE_CONFIRMED']
    last_ready = next((x for x in reversed(prep) if x['partial']['ready']), None)
    age = start - last_ready['monotonic_ns'] * 1e-9 if last_ready else None
    normal_frames = [x for x in frames if x['authoritative_state'] == 'NORMAL']
    measured = [x for x in frames if in_blackout(x["monotonic_ns"] * 1e-9, start, end)]
    searched = [x for x in measured if x['searches']]
    no_candidate = [x for x in searched if not any(y['candidate'] for y in x['searches'])]
    partial = [x for x in measured if x['partial']['state'] == 'PARTIAL_TRACKING']
    prep_latency = latency([x['duration_ms'] for x in prep])
    search_latency = latency([x['duration_ms'] for x in searched])
    control = any(x['partial']['control_eligible'] for x in frames)
    classifications = {
        'init': bool(confirmed and age is not None and age <= PartialPolicy.MAX_GAP),
        'normal_preparation_timing': bool(prep_latency and prep_latency['p95'] <= 33.3),
        'search_timing': bool(search_latency and search_latency['p95'] <= 33.3),
        'observe_only': not control,
    }
    states = [{'monotonic': x['monotonic_ns'] * 1e-9, 'current': x['partial']['state']}
              for x in frames if x['partial']['state'] != 'SKIPPED']
    shadow = dict(
        classification='PASS' if all(classifications.values()) else 'FAIL',
        checks=classifications, preblackout_exact_visual_joins=len(confirmed),
        preblackout_ready_observations=sum(x['partial']['ready'] for x in prep),
        last_ready_age_at_start_s=age,
        valid_frames=sum(bool(x['counters'].get('camera_frames')) for x in measured),
        freq_wall_hz=sum(bool(x['counters'].get('camera_frames')) for x in measured) / (end - start),
        measurement_states=dict(Counter(x['partial']['state'] for x in measured)),
        reasons=dict(Counter(x['partial']['reason'] for x in measured)),
        search_frames_without_candidate=len(no_candidate),
        partial_on_exact_no_candidate_frame=sum(x['partial']['state'] == 'PARTIAL_TRACKING'
                                               for x in no_candidate),
        greatest_dual_age_s=max((x['partial']['dual_age_s'] for x in partial), default=None),
        state_timeline_sample_and_hold=window(start, end, states),
        callback_ms=latency([x['duration_ms'] for x in frames]),
        normal_callback_ms=latency([x['duration_ms'] for x in normal_frames]),
        exact_join_ms=latency([x['duration_ms'] for x in confirmed]),
        preparation_callback_ms=prep_latency, search_callback_ms=search_latency,
        partial_path_ms=latency([x['partial_duration_ms'] for x in partial]),
        shadow_errors=sum(x['partial']['reason'] == 'shadow_error' for x in frames),
        control_eligible=control)
    return dict(original=original, shadow=shadow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    args = parser.parse_args()
    report = [measure_trial(trial) for trial in sorted(args.batch.glob('trial_*'))]
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

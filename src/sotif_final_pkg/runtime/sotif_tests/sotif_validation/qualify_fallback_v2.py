"""Score existing fallback geometry against held-out simulator projections."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluate_projected_accuracy_v411 import (ROOT, camera_setup, distribution, p3d_series,
                                               reference)
from summarize_observe import jsonl, values


def read_candidates(trial, v411):
    stack, = trial.glob('two_lap_*/CASE_6003/driving_stack.log')
    entries = {x['event']: x['time_monotonic'] for x in values(stack.read_text().splitlines(),
                                                            'V43_BLACKOUT_EVENT ')}
    original = {}
    for frame in jsonl(trial/'observer_frames.jsonl'):
        if not entries['START'] <= frame['monotonic_ns']/1e9 < entries['END']:
            continue
        accepted = any(frame['counters'].get(k, 0) for k in (
            'search_local_dual_accepted', 'search_lower_dual_accepted', 'search_global_dual_accepted'))
        if accepted:
            candidate = next(x['candidate'] for x in frame['searches'] if x['candidate'] is not None)
            original[frame['stamp_ns']] = dict(
                left=candidate['lefts'], right=candidate['rights'], center=candidate['centers'])
    experimental = {}
    for frame in jsonl(v411):
        item = frame['methods']['perspective']
        if frame['phase'] == 'blackout' and item['state'] == 'TRACKING' and item['evidence'] == 'dual_candidate':
            experimental[frame['stamp_ns']] = dict(
                left=item['left']['xs'], right=item['right']['xs'], center=item['centers'])
    return {'V4.9_authoritative': original, 'V4.11_perspective_shadow': experimental}


def score(trial, v411, validation):
    criteria = json.loads(validation.read_text())
    if criteria['reference_classification'] != 'PASS':
        raise ValueError('The geometry reference did not pass the independent visible check')
    geometry = json.loads((ROOT/'lane_monitor/data/vehicle_geometry.json').read_text())
    boundaries = json.loads((ROOT/'lane_monitor/data/lane_boundaries.json').read_text())['boundaries']
    world = {side: np.asarray(boundaries[key]['world_xy_m'])
             for side,key in (('left','center'),('right','outer'))}
    camera, k = camera_setup()
    poses, stamps = p3d_series(trial/'input_bag/input_bag_0.db3', geometry)
    methods = {}
    for method, candidates in read_candidates(trial,v411).items():
        stats = defaultdict(list)
        visible_frames = 0
        missing = 0
        offscreen_claims = 0
        for stamp, candidate in candidates.items():
            ref = reference(stamp, poses, stamps, camera, k, world)
            if ref is None:
                missing += 1
                continue
            full_visible = all(x and x['sensor_visible'] for side in ('left','right') for x in ref[side])
            visible_frames += int(full_visible)
            for row,(left,right) in enumerate(zip(ref['left'],ref['right'])):
                for side, edge in (('left',left),('right',right)):
                    if edge and edge['sensor_visible']:
                        stats[side].append(candidate[side][row] - edge['x'])
                    elif edge:
                        offscreen_claims += 1
                if left and right and left['sensor_visible'] and right['sensor_visible']:
                    stats['center'].append(candidate['center'][row] - (left['x'] + right['x'])/2)
        methods[method] = dict(candidate_frames=len(candidates), fully_geometrically_visible_frames=visible_frames,
                               measured_rows_outside_original_sensor=offscreen_claims,
                               missing_reference_frames=missing,
                               visible_errors={key: distribution(stats[key]) for key in ('left','right','center')})
    return dict(classification='NOT_QUALIFIED', independent_environmental_conditions=1,
                geometry_reference='P3D and registered track projection; no training or control inputs',
                diagnostics=methods)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('v411',type=Path)
    p.add_argument('validation',type=Path)
    args=p.parse_args()
    print(json.dumps(score(args.trial,args.v411,args.validation),indent=2))


if __name__=='__main__':
    main()

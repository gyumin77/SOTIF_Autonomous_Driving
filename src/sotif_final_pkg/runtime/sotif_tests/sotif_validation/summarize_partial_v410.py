"""Supplemental V4.10-B shadow metrics; does not change the V4.9 continuity verdict."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from summarize_observe import values,jsonl,summarize

def report(trial):
    base=summarize(trial)
    logs=list(trial.glob('two_lap_*/CASE_6003/driving_stack.log'))
    if len(logs)!=1 or not (trial/'observer_frames.jsonl').is_file(): return dict(original=base,shadow='NO_DATA')
    events={e['event']:e['time_monotonic'] for e in values(logs[0].read_text(errors='replace').splitlines(),'V43_BLACKOUT_EVENT ')}
    if not {'START','END'}<=events.keys(): return dict(original=base,shadow='NO_COMPLETE_WINDOW')
    frames=[f for f in jsonl(trial/'observer_frames.jsonl') if events['START']<=f['monotonic_ns']/1e9<events['END'] and f['searches']]
    partial=[f for f in frames if f.get('partial',{}).get('reason')=='fresh_right_frozen_dual_width']
    missing=[f for f in frames if all(s['candidate'] is None for s in f['searches'])]
    return dict(original=base,shadow=dict(search_frames=len(frames),states=dict(Counter(f.get('partial',{}).get('state','MISSING') for f in frames)),reasons=dict(Counter(f.get('partial',{}).get('reason','MISSING') for f in frames)),no_candidate_frames=len(missing),partial_on_no_candidate=sum(f.get('partial',{}).get('reason')=='fresh_right_frozen_dual_width' for f in missing),offscreen_inferred_left=sum(f['partial']['left_outside_bev'] for f in partial),max_dual_age_s=max((f['partial']['dual_age_s'] for f in partial),default=None),shadow_p95_ms=float(np.percentile([f['partial_duration_ms'] for f in frames],95)) if frames else None,original_callback_p95_ms=float(np.percentile([f['original_duration_ms'] for f in frames],95)) if frames else None,control_eligible=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps([report(t) for t in sorted(a.root.glob('trial_*'))],indent=2,ensure_ascii=False))

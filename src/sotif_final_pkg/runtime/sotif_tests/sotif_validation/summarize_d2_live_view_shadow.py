"""Summarize fresh same-frame alternate-view evidence without authorizing control."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def describe(values):
    return dict(n=len(values),min=min(values),median=median(values),max=max(values)) if values else dict(n=0)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    base=args.folder
    rows=[json.loads(line) for line in (base/'live_views.jsonl').read_text().splitlines()]
    misses=[row for row in rows if row['original_target_present'] is False]
    eligible=[row for row in misses if any(view.get('role_ready',False) for view in row['alternate'].values())]
    candidates=[row for row in misses if any(view.get('centers') for view in row['alternate'].values())]
    ages=Counter()
    for row in candidates:
        for view in row['alternate'].values():
            if not view.get('centers'):
                continue
            if view.get('available_ms') is None or view['available_ms']>200.:
                ages['wall_age_exceeded']+=1
            if view.get('source_age_ms') is None or not 0<=view['source_age_ms']<=200.:
                ages['source_age_exceeded']+=1
    method={}
    for key in ('crop','dim'):
        seen=[row['alternate'][key] for row in rows if key in row['alternate']]
        method[key]=dict(completed_jobs=len(seen),errors=sum('error' in x for x in seen),
                         wall_camera_ms=describe([x['finished_ms'] for x in seen if 'finished_ms' in x]),
                         source_age_ms=describe([x['source_age_ms'] for x in seen if x.get('source_age_ms') is not None]))
    result=json.loads((base/'result.json').read_text())
    summary=dict(receipts=len(rows),paired_camera=sum(row['paired_camera'] for row in rows),
                 missing_primary_answer=sum(row['original_target_present'] is None for row in rows),
                 no_target=len(misses),geometric_alternatives_on_absence=len(candidates),
                 independently_timed_candidates_on_absence=len(eligible),rejected_candidate_age=ages,
                 methods=method,outcome=result['outcome'],laps=result.get('laps'),
                 original_controller_distance_m=result.get('distance_m'),control_eligible=False)
    (base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

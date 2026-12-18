#!/usr/bin/env python3
"""Summarize all 570 filter-only SOTIF cases across resumed three_lap_* runs.

Read-only on original results. A later retry supersedes an earlier run for the
same case; all duplicate case results are listed in JSON for audit.
"""
from __future__ import annotations
import argparse, collections, csv, json, pathlib
from datetime import datetime, timezone

HERE=pathlib.Path(__file__).resolve().parent

def analyze(result_root: pathlib.Path, cases_path: pathlib.Path):
    with cases_path.open(encoding='utf-8',newline='') as f: cases=list(csv.DictReader(f))
    if len(cases)!=570 or len({x['case_id'] for x in cases})!=570:
        raise ValueError('Expected exactly 570 distinct cases')
    valid_ids={x["case_id"] for x in cases}
    found=collections.defaultdict(list)
    for path in result_root.rglob('case_result.json'):
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            case=data.get('case_id')
            if case in valid_ids:
                found[case].append((path.stat().st_mtime_ns,str(path),data))
        except (ValueError,OSError,UnicodeDecodeError,TypeError) as e:
            print('WARNING: cannot read',path,e)
    rows=[];dupes={}
    for c in cases:
        k=c['case_id']; records=sorted(found.get(k,[]))
        if len(records)>1:dupes[k]=[x[1] for x in records]
        d=records[-1][2] if records else {}
        row={name:c[name] for name in ('case_id','brightness_pct','color','glare_row','glare_side','glare_alpha')}
        row.update(outcome=d.get('outcome','NOT_RUN'),laps_completed=d.get('laps_completed',''),
                   distance_forward_m=d.get('distance_forward_m',''),wall_seconds=d.get('wall_seconds',''),
                   camera_frames=d.get('camera_frames',''),camera_gaps_over_0_2=d.get('camera_gaps_over_0_2',''),
                   max_camera_gap_s=d.get('max_camera_gap_s',''),
                   camera_arrival_gaps_over_0_2=d.get('camera_arrival_gaps_over_0_2',''),
                   max_camera_arrival_gap_s=d.get('max_camera_arrival_gap_s',''),
                   lane_map_reviewed=d.get('lane_map_reviewed',''),
                   reason=d.get('reason',''),case_dir=d.get('case_dir',''),
                   source_file=records[-1][1] if records else '')
        rows.append(row)
    count=collections.Counter(x['outcome'] for x in rows)
    attempted=len(rows)-count['NOT_RUN']
    conditions_by_brightness={}
    for bright in sorted({int(x['brightness_pct']) for x in rows}):
        group=[x for x in rows if int(x['brightness_pct'])==bright]
        conditions_by_brightness[str(bright)]={k:v for k,v in sorted(collections.Counter(x['outcome'] for x in group).items())}
    summary={'total':570,'attempted':attempted,'not_run':count['NOT_RUN'],
             'outcomes':dict(sorted(count.items())),
             'three_laps_complete':count['THREE_LAPS_COMPLETE'],
             'four_wheels_out_provisional':count['FOUR_WHEELS_OUT'],
             'driving_failure':count['DRIVING_FAILURE'],
             'by_brightness':conditions_by_brightness,
             'duplicate_history':dupes,
             'warnings':['FOUR_WHEELS_OUT is provisional if the lane map has not been reviewed.',
                         'THREE_LAPS_COMPLETE is one uninterrupted 3-lap run, not 3 independent repeats.',
                         'A subsequent retry for a case replaces its outcome in this consolidated summary.']}
    return rows,summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=pathlib.Path,required=True,help='Parent containing one or more three_lap_* directories')
    p.add_argument('--output',type=pathlib.Path,help='Directory for summary CSV/JSON; defaults to --results')
    p.add_argument('--cases',type=pathlib.Path,default=HERE/'cases_570.csv')
    args=p.parse_args()
    if not args.results.is_dir():p.error(f'Result directory not found: {args.results}')
    out=args.output or args.results
    out.mkdir(parents=True,exist_ok=True)
    rows,summary=analyze(args.results,args.cases)
    with (out/'summary_570.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'summary_570.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('by_brightness','duplicate_history','warnings')},ensure_ascii=False,indent=2))
    print('CSV:',out/'summary_570.csv')
    print('JSON:',out/'summary_570.json')

if __name__=='__main__':main()

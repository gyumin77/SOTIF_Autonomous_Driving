#!/usr/bin/env python3
"""Reproducible four-arm presentation tables; refuses incomplete/mismatched comparisons.

4 arms: Filter only, Fixed Gamma+CLAHE, Adaptive Gamma+CLAHE,
Adaptive Gamma+CLAHE+camera-only LK/RANSAC lane keeping.
Primary: 1 successful 2-lap completion within max 3 total attempts.
Secondary: first-attempt success, any success, per-attempt outcomes, attempts used.
"""
import argparse,csv,json
from collections import Counter
from pathlib import Path
ARMS=('filter_only','fixed_gamma_clahe','adaptive_gamma_clahe','adaptive_gamma_lane_v3')
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,records,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
def main():
    p=argparse.ArgumentParser()
    for arm in ARMS:p.add_argument('--'+arm.replace('_','-'),type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();paths={arm:getattr(a,arm) for arm in ARMS}
    data={}
    for arm,d in paths.items():
        if not (d/'case_results.csv').is_file():p.error(f'Missing {d}/case_results.csv')
        manifest=d/'plan.json'
        if not manifest.is_file():p.error(f'Missing protocol manifest {manifest}')
        protocol=json.loads(manifest.read_text(encoding='utf-8'))
        if (protocol.get('variant')!=arm or protocol.get('per_attempt_laps')!=2 or
            protocol.get('max_attempts')!=3 or protocol.get('target_successful_attempts')!=1):
            p.error(f'Wrong experimental protocol in {manifest}')
        cases=rows(d/'case_results.csv');ats=rows(d/'attempts.csv')
        if any(r['variant']!=arm for r in cases+ats):p.error(f'Mismatched variant for {arm}')
        if len(cases)!=len({r['case_id'] for r in cases}):p.error('Duplicate case rows '+arm)
        if not a.allow_partial and any(int(r['complete_record'])!=1 for r in cases):
            p.error('Unfinished cases in '+arm+'; use --allow-partial ONLY for progress checking')
        data[arm]=(cases,ats,protocol)
    idsets={arm:{r['case_id'] for r in data[arm][0]} for arm in ARMS}
    if len({tuple(sorted(s)) for s in idsets.values()})!=1:
        p.error('Arms have different case IDs. Pairwise comparison invalid.')
    ids=sorted(next(iter(idsets.values())))
    settings=('stuck_timeout_s','wall_timeout_s')
    for field in settings:
        values={arm:data[arm][2].get(field) for arm in ARMS}
        if len(set(values.values()))!=1:p.error(f'Mismatched {field}: {values}')
    from collections import defaultdict
    index={arm:{r['case_id']:r for r in data[arm][0]} for arm in ARMS}
    detailed=[]
    for cid in ids:
        baseline=index[ARMS[0]][cid]
        row={k:baseline[k] for k in ('case_id','brightness_pct','color','glare_row','glare_side','glare_alpha')}
        for arm in ARMS:
            x=index[arm][cid]
            row[arm+'_success']=int(x['success_within_3'])
            row[arm+'_first']=int(x['first_attempt_success'])
            row[arm+'_any']=int(x['any_complete'])
            row[arm+'_attempts']=int(x['attempts'])
            row[arm+'_completions']=int(x['completions'])
        detailed.append(row)
    summary=[]
    for arm in ARMS:
        cases,attempts,_protocol=data[arm]
        finished=[r for r in cases if int(r['complete_record'])==1]
        valid_ids={r['case_id'] for r in finished}
        valid_attempts=[r for r in attempts if r['case_id'] in valid_ids]
        c=Counter(r['outcome'] for r in valid_attempts)
        summary.append(dict(arm=arm,cases_total=len(cases),cases_finalized=len(finished),
            success_within_3=sum(int(r['success_within_3']) for r in finished),
            success_rate_within_3_pct=round(100*sum(int(r['success_within_3']) for r in finished)/len(finished),2) if finished else '',
            first_attempt_success=sum(int(r['first_attempt_success']) for r in finished),
            first_attempt_rate_pct=round(100*sum(int(r['first_attempt_success']) for r in finished)/len(finished),2) if finished else '',
            any_success=sum(int(r['any_complete']) for r in finished),
            avg_attempts=round(sum(int(r['attempts']) for r in finished)/len(finished),3) if finished else '',
            attempts_logged=len(valid_attempts),successful_attempts=c['TWO_LAPS_COMPLETE'],
            provisional_four_out=c['FOUR_WHEELS_OUT'],driving_failure=c['DRIVING_FAILURE'],
            stuck_or_timeout=c['INCOMPLETE'],
            tracking_entries=sum(int(r['tracking_entries'] or 0) for r in valid_attempts),
            predictive_entries=sum(int(r['predictive_entries'] or 0) for r in valid_attempts),
            expired_entries=sum(int(r['expired_entries'] or 0) for r in valid_attempts)))
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/'presentation_summary.csv',summary,list(summary[0]))
    save(a.output/'paired_cases.csv',detailed,list(detailed[0]))
    by_group=[]
    for dimension in ('brightness_pct','color','glare_row','glare_side','glare_alpha'):
        groups=sorted({r[dimension] for r in detailed})
        for value in groups:
            rr=[r for r in detailed if r[dimension]==value]
            for arm in ARMS:
                by_group.append(dict(group_type=dimension,group_value=value,arm=arm,n=len(rr),
                  success_within_3=sum(r[arm+'_success'] for r in rr),
                  first_success=sum(r[arm+'_first'] for r in rr),
                  success_rate_within_3_pct=round(100*sum(r[arm+'_success'] for r in rr)/len(rr),2)))
    save(a.output/'presentation_by_environment.csv',by_group,list(by_group[0]))
    (a.output/'presentation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Saved:',a.output)
    for r in summary:print(r['arm'],r['success_within_3'],'/',r['cases_finalized'],'2-lap success within 3 attempts, first success',r['first_attempt_success'])
    if a.allow_partial:print('WARNING: provisional progress only, not valid final between-arm comparison')
if __name__=='__main__':main()

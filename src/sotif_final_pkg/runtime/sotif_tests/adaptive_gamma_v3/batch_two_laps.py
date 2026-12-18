#!/usr/bin/env python3
"""Run one SOTIF arm: 2-lap completion once, within max 3 total attempts.

Each ATTEMPT is one uninterrupted 2-lap trial with a fresh reset. A success
is TWO_LAPS_COMPLETE, not a single lap. Stop on FIRST successful attempt.
Original runner / Gazebo / model untouched. Interrupted/invalid infrastructure
is NOT counted as a valid failed attempt; stop the batch instead.
"""
import argparse,csv,json,os,re,subprocess,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
WS=HERE.parent.parent
RUNNER=WS/'sotif_tests/camera_filter_570/run_two_laps_stuck_v3.py'
CATALOG=WS/'sotif_tests/camera_filter_570/cases_570.csv'
VARIANTS=('filter_only','fixed_gamma_clahe','adaptive_gamma_clahe','adaptive_gamma_lane_v3')
SUCCESS='TWO_LAPS_COMPLETE'
TERMINAL={'TWO_LAPS_COMPLETE','FOUR_WHEELS_OUT','DRIVING_FAILURE','INCOMPLETE'}
ATTEMPT_FIELDS=['variant','case_id','brightness_pct','color','glare_row','glare_side','glare_alpha',
                'attempt','outcome','laps_completed','distance_forward_m','wall_seconds','camera_frames',
                'camera_gaps_over_0_2','max_camera_arrival_gap_s','lane_map_reviewed','reason','result_file','log_file',
                'tracking_entries','predictive_entries','expired_entries',
                'adaptive_metric_windows','adaptive_gamma_mean','adaptive_gamma_min','adaptive_gamma_max',
                'adaptive_processing_ms']
CASE_FIELDS=['variant','case_id','brightness_pct','color','glare_row','glare_side','glare_alpha',
             'attempts','completions','success_within_3','first_attempt_success','any_complete',
             'four_wheels_out','driving_failure','incomplete','complete_record','last_outcome']

def now():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
def writecsv(path,rows,fields):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)
def loadcsv(path):
    if not path.is_file():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def build_cases(path,ids_file=None,case_id=None,limit=0):
    with path.open(encoding='utf-8-sig',newline='') as f:cases=list(csv.DictReader(f))
    if len({c['case_id'] for c in cases})!=len(cases):raise ValueError('Duplicate CASE_ID in catalog')
    if ids_file:
        ids=[v.strip() for v in ids_file.read_text(encoding='utf-8-sig').splitlines() if v.strip() and not v.lstrip().startswith('#')]
        if not ids or len(set(ids))!=len(ids):raise ValueError('Empty or duplicate IDs')
        known={c['case_id'] for c in cases}
        if set(ids)-known:raise ValueError('Unknown IDs: '+str(sorted(set(ids)-known)[:8]))
        subset=set(ids);cases=[c for c in cases if c['case_id'] in subset]
    if case_id:
        cases=[c for c in cases if c['case_id']==case_id]
        if not cases:raise ValueError('Unknown or excluded CASE: '+case_id)
    if limit:cases=cases[:limit]
    return cases

def summarize(attempts,cases,variant,max_attempts,goal):
    grouped={}
    for a in attempts:grouped.setdefault(a['case_id'],[]).append(a)
    rows=[]
    for c in cases:
        rr=sorted(grouped.get(c['case_id'],[]),key=lambda x:int(x['attempt']))
        success=sum(r['outcome']==SUCCESS for r in rr)
        counts=Counter(r['outcome'] for r in rr)
        rows.append(dict(variant=variant,case_id=c['case_id'],brightness_pct=c['brightness_pct'],
          color=c['color'],glare_row=c['glare_row'],glare_side=c['glare_side'],glare_alpha=c['glare_alpha'],
          attempts=len(rr),completions=success,success_within_3=int(success>=goal),
          first_attempt_success=int(bool(rr) and rr[0]['outcome']==SUCCESS),any_complete=int(success>0),
          four_wheels_out=counts['FOUR_WHEELS_OUT'],driving_failure=counts['DRIVING_FAILURE'],
          incomplete=counts['INCOMPLETE'],complete_record=int(success>=goal or len(rr)>=max_attempts),
          last_outcome=rr[-1]['outcome'] if rr else 'NOT_RUN'))
    return rows

def validate_profile(profile,variant):
    d=json.loads(profile.read_text(encoding='utf-8'))
    launch=Path(d['stack_launch_file']).resolve()
    expected={
      'filter_only':'stack_original.launch.py',
      'fixed_gamma_clahe':'stack_gamma_only.launch.py',
      'adaptive_gamma_clahe':'stack_adaptive_only.launch.py',
      'adaptive_gamma_lane_v3':'stack_adaptive_tracking.launch.py',
    }[variant]
    if launch.name!=expected or not launch.is_file():raise ValueError('Variant/launch mismatch '+str(launch))
    src=launch.read_text(encoding='utf-8')
    if variant=='adaptive_gamma_clahe' and 'lane_tracking_bridge.py' in src:raise ValueError('Tracking accidentally enabled in adaptive-only')
    if variant=='adaptive_gamma_lane_v3' and 'lane_tracking_bridge.py' not in src:raise ValueError('No tracking in combined launch')
    if variant=='fixed_gamma_clahe' and 'lane_tracking_bridge.py' in src:raise ValueError('Tracking enabled in fixed-only')
    return launch

def extract_runtime_metrics(stack_log):
    """Read-only summaries derived from original ROS stdout, no additional runtime node.

    Adaptive mean approximated from reporting windows, not guaranteed identical
    to all camera frames.  Non-tracking arms leave mode fields blank.
    """
    output=dict(tracking_entries='',predictive_entries='',expired_entries='',
       adaptive_metric_windows=0,adaptive_gamma_mean='',adaptive_gamma_min='',
       adaptive_gamma_max='',adaptive_processing_ms='')
    if not stack_log.is_file():return output
    counts=Counter()
    gamma_weighted=ms_weighted=total_n=0.0
    minimum=maximum=None
    with stack_log.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            match=re.search(r'Lane mode [A-Z_]+ -> (NORMAL|TRACKING|PREDICTIVE|EXPIRED)',line)
            if match:counts[match.group(1)]+=1
            if 'ADAPTIVE_METRIC' in line:
                attrs=dict(re.findall(r'(?<![A-Za-z0-9_])(n|gamma_mean|gamma_min|gamma_max|process_ms)=([0-9.]+)',line))
                if len(attrs)==5:
                    n=float(attrs['n'])
                    total_n+=n
                    gamma_weighted+=n*float(attrs['gamma_mean'])
                    ms_weighted+=n*float(attrs['process_ms'])
                    gmin,gmax=float(attrs['gamma_min']),float(attrs['gamma_max'])
                    minimum=gmin if minimum is None else min(minimum,gmin)
                    maximum=gmax if maximum is None else max(maximum,gmax)
                    output['adaptive_metric_windows']+=1
    if sum(counts.values()):
        output.update(tracking_entries=counts['TRACKING'],predictive_entries=counts['PREDICTIVE'],
                      expired_entries=counts['EXPIRED'])
    if total_n>0:
        output.update(adaptive_gamma_mean=round(gamma_weighted/total_n,4),
            adaptive_gamma_min=minimum,adaptive_gamma_max=maximum,
            adaptive_processing_ms=round(ms_weighted/total_n,3))
    return output

def run_attempt(case,n,profile,root,timeout,motion_wait,stuck_timeout):
    attempt_root=root/'attempts'/case['case_id']/f'attempt_{n:02d}'
    attempt_root.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,'-u',str(RUNNER),'run','--case-id',case['case_id'],
      '--profile',str(profile),'--confirm-world-reset','--force-sidecar-baseline',
      '--case-wall-timeout',str(timeout),'--motion-wait',str(motion_wait),
      '--stuck-timeout',str(stuck_timeout),'--output',str(attempt_root)]
    log=attempt_root/'runner.log'
    print(f'  {case["case_id"]} attempt {n}: starting',flush=True)
    with log.open('w',encoding='utf-8',buffering=1) as f:
        proc=subprocess.Popen(cmd,cwd=WS,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in proc.stdout:
                f.write(line)
                if ('RESULT:' in line or 'lap ' in line or 'status lap=' in line or 'STOPPING BATCH' in line):
                    print('    '+line.strip(),flush=True)
            code=proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(__import__('signal').SIGINT)
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise
    candidates=list(attempt_root.glob('two_lap_*/'+case['case_id']+'/case_result.json'))
    if len(candidates)!=1:
        raise RuntimeError(f'Missing/duplicate case_result.json for {case["case_id"]} attempt {n}; log={log}; rc={code}')
    result=json.loads(candidates[0].read_text(encoding='utf-8'))
    if result.get('case_id')!=case['case_id']:
        raise RuntimeError('Case ID mismatch in result JSON')
    if result.get('outcome') not in TERMINAL:
        raise RuntimeError(f'Infrastructure / invalid outcome {result.get("outcome")}; please repair then restart; log={log}')
    out={k:result.get(k,'') for k in ATTEMPT_FIELDS}
    out.update(variant='',case_id=case['case_id'],attempt=n,
               result_file=str(candidates[0]),log_file=str(log))
    out.update(extract_runtime_metrics(candidates[0].parent/'driving_stack.log'))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','run','summary'])
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--profile',type=Path,default=None)
    p.add_argument('--cases',type=Path,default=CATALOG)
    p.add_argument('--ids-file',type=Path)
    p.add_argument('--case-id')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--max-retries',type=int,default=2,help='Maximum retries AFTER initial attempt: 2 => 3 total')
    p.add_argument('--target-successes',type=int,default=1)
    p.add_argument('--case-wall-timeout',type=float,default=300)
    p.add_argument('--motion-wait',type=float,default=50)
    p.add_argument('--stuck-timeout',type=float,default=20)
    p.add_argument('--between-attempt-s',type=float,default=2)
    p.add_argument('--output',type=Path,help='Existing output root to resume, or new output root')
    p.add_argument('--confirm-world-reset',action='store_true')
    a=p.parse_args()
    if a.max_retries<0 or a.target_successes<1 or a.target_successes>a.max_retries+1:
        p.error('Invalid max-retries / target-successes')
    if a.max_retries!=2 or a.target_successes!=1:
        p.error('Protocol fixed: one successful 2-lap attempt, maximum 3 attempts (2 retries).')
    if a.limit<0:p.error('--limit must be >=0')
    if not RUNNER.is_file():p.error('Missing runner: '+str(RUNNER))
    profile=(a.profile or HERE/'profiles'/f'{a.variant}.json').expanduser().resolve()
    if not profile.is_file():p.error('Missing profile: '+str(profile)+'; run make_profiles.py')
    launch=validate_profile(profile,a.variant)
    cases=build_cases(a.cases.resolve(),a.ids_file.resolve() if a.ids_file else None,a.case_id,a.limit)
    max_attempts=a.max_retries+1
    plan={'variant':a.variant,'cases':len(cases),'per_attempt_laps':2,
      'target_successful_attempts':a.target_successes,'max_retries':a.max_retries,
      'max_attempts':max_attempts,'max_trials':len(cases)*max_attempts,
      'success_definition':SUCCESS,'stop_early_at_goal':True,
      'stuck_timeout_s':a.stuck_timeout,'wall_timeout_s':a.case_wall_timeout,
      'profile':str(profile),'launch':str(launch),'ids':[c['case_id'] for c in cases]}
    if a.command=='plan':
        print(json.dumps({k:v for k,v in plan.items() if k!='ids'},indent=2,ensure_ascii=False));print('First IDs:',plan['ids'][:8]);return
    if not a.output:p.error('--output is required for run/summary')
    root=a.output.expanduser().resolve()
    if a.command=='run' and not a.confirm_world_reset:p.error('--confirm-world-reset required')
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'plan.json'
    if manifest.is_file():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if old!=plan:p.error('Existing result root uses DIFFERENT plan/options: choose new --output')
    elif a.command=='run':manifest.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    attempts_path=root/'attempts.csv';cases_path=root/'case_results.csv'
    attempts=loadcsv(attempts_path)
    if a.command=='summary':
        rows=summarize(attempts,cases,a.variant,max_attempts,a.target_successes)
        writecsv(cases_path,rows,CASE_FIELDS)
        print('SUCCESS WITHIN 3 ATTEMPTS:',sum(int(r['success_within_3']) for r in rows),'/',len(rows));return
    print('RUNNING:',a.variant,'CASES',len(cases),'max_attempts',max_attempts,'goal',a.target_successes)
    for i,c in enumerate(cases,1):
        prev=[r for r in attempts if r['case_id']==c['case_id']]
        taken={int(r['attempt']) for r in prev}
        if len(taken)!=len(prev) or taken!=set(range(1,len(prev)+1)):
            raise RuntimeError('Duplicate/nonconsecutive attempts in '+c['case_id'])
        successes=sum(r['outcome']==SUCCESS for r in prev)
        if successes>=a.target_successes or len(prev)>=max_attempts:
            continue
        print(f'[{i}/{len(cases)}] {c["case_id"]}: previous {successes} successes / {len(prev)} attempts',flush=True)
        for n in range(len(prev)+1,max_attempts+1):
            if successes>=a.target_successes:break
            # Prevent silent overwrite of an interrupted/incomplete attempt folder.
            attempt_dir=root/'attempts'/c['case_id']/f'attempt_{n:02d}'
            if attempt_dir.exists():
                raise RuntimeError(f'Unrecorded attempt folder {attempt_dir}. Inspect before resuming; no overwrite.')
            try:
                r=run_attempt(c,n,profile,root,a.case_wall_timeout,a.motion_wait,a.stuck_timeout)
            except KeyboardInterrupt:
                print('User interrupted; finished attempts saved in attempts.csv. Current attempt may be incomplete.',flush=True)
                raise
            r['variant']=a.variant
            attempts.append(r)
            writecsv(attempts_path,attempts,ATTEMPT_FIELDS)
            successes+=int(r['outcome']==SUCCESS)
            writecsv(cases_path,summarize(attempts,cases,a.variant,max_attempts,a.target_successes),CASE_FIELDS)
            print(f'  -> {r["outcome"]}; successes {successes}/{a.target_successes} after {n} attempts',flush=True)
            if successes>=a.target_successes:
                print('  GOAL REACHED: next case',flush=True)
                break
            time.sleep(a.between_attempt_s)
    rows=summarize(attempts,cases,a.variant,max_attempts,a.target_successes)
    writecsv(cases_path,rows,CASE_FIELDS)
    summary={'variant':a.variant,'cases_planned':len(rows),
       'cases_finalized':sum(int(r['complete_record']) for r in rows),
       'success_within_3':sum(int(r['success_within_3']) for r in rows),
       'first_attempt_success':sum(int(r['first_attempt_success']) for r in rows),
       'any_complete':sum(int(r['any_complete']) for r in rows),
       'attempts':len(attempts),'outcomes':dict(Counter(r['outcome'] for r in attempts)),
       'caveat':'FOUR_WHEELS_OUT provisional until lane map reviewed; each success = one uninterrupted 2-lap run.'}
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('SUMMARY:',summary,flush=True)

if __name__=='__main__':main()

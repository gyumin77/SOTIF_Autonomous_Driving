#!/usr/bin/env python3
"""570-case R7 campaign: two continuous laps, up to three valid attempts per case."""
import argparse, collections, csv, fcntl, hashlib, json, os, signal, socket, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT/'sotif_tests/camera_filter_570'
RUNNER = ORIGINAL/'run_two_laps_r7.py'
GOAL = 2
MAX_ATTEMPTS = 3
SUCCESS = 'TWO_LAPS_COMPLETE'
CATALOG = ORIGINAL/'cases_570.csv'
PROFILE = ORIGINAL/'profile_final.json'
VALID = {SUCCESS,'FOUR_WHEELS_OUT','DRIVING_FAILURE','INCOMPLETE'}

def read_json(p): return json.loads(p.read_text(encoding='utf-8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p, data):
    tmp = p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); tmp.replace(p)
def now(): return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def selection():
    with CATALOG.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ids=[r['case_id'] for r in rows]
    if len(ids)!=570 or len(set(ids))!=570 or not all(s.startswith('CASE_') and s[5:].isdigit() for s in ids):
        raise ValueError('Expected exactly 570 distinct CASE IDs in original catalog')
    return rows

def attempts(root, cid):
    found=[]
    for p in sorted((root/'runs'/cid).glob('attempt_*/completion.json')):
        d=read_json(p)
        if d.get('case_id')!=cid or d.get('outcome') not in VALID or d.get('returncode')!=0 or d.get('goal_laps')!=GOAL:
            raise RuntimeError('Invalid attempt record: '+str(p))
        laps=d.get('laps_completed')
        if type(laps) is not int or laps<0 or (d['outcome']==SUCCESS and laps!=GOAL) or laps>GOAL:
            raise RuntimeError('Invalid lap count: '+str(p))
        if d.get('attempt')!=len(found)+1 or len(found)>=MAX_ATTEMPTS or any(x['outcome']==SUCCESS for x in found):
            raise RuntimeError('Unexpected attempt sequence: '+str(p))
        found.append(d)
    return found

def completed(root,cid):
    a=attempts(root,cid)
    return bool(a and (a[-1]['outcome']==SUCCESS or len(a)==MAX_ATTEMPTS))

def save_csv(p, rows, fields):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(p)

def report(root, rows):
    result=[]; all_attempts=[]
    for row in rows:
        cid=row['case_id']; a=attempts(root,cid); d=a[-1] if a else {}
        success=bool(a and d['outcome']==SUCCESS)
        status='PASS' if success else 'FAIL' if len(a)==MAX_ATTEMPTS else 'RETRY_PENDING' if a else 'NOT_RUN'
        result.append({**row,'status':status,'attempts':len(a),'success_within_3':int(success),'first_attempt_success':int(success and len(a)==1),'success_attempt':len(a) if success else '', 'last_outcome':d.get('outcome',''),'best_laps':max((x['laps_completed'] for x in a),default=0),'result_file':d.get('result_file','')})
        all_attempts.extend({**row,**x} for x in a)
    save_csv(root/'cases_summary.csv',result,list(result[0]))
    fields=list(dict.fromkeys([*rows[0], 'attempt','goal_laps','outcome','laps_completed','returncode','result_file','r7_requests','r7_upper_requests','r7_nonzero_output_transitions']))
    save_csv(root/'attempts.csv',all_attempts,fields)
    counts=collections.Counter(r['status'] for r in result)
    data={'total_cases':len(rows),'outcomes':dict(counts),'completed':counts['PASS']+counts['FAIL'],'two_laps_complete':counts['PASS'],'failed_after_three':counts['FAIL'],'first_attempt_success':sum(r['first_attempt_success'] for r in result),'success_rate_all_cases_pct':round(100*counts['PASS']/len(rows),2),'success_rate_completed_pct':round(100*counts['PASS']/(counts['PASS']+counts['FAIL']),2) if counts['PASS']+counts['FAIL'] else None,'valid_attempts':len(all_attempts),'laps_per_attempt':GOAL,'max_attempts_per_case':MAX_ATTEMPTS,'lane_map_certification':'See original per-case results','r7_control_qualified':False}
    write_json(root/'summary.json',data); print(json.dumps(data,ensure_ascii=False),flush=True)

def event(root,**data):
    with (root/'batch_events.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps({'utc':now(),**data})+'\n')

def run_child(cmd, env, log):
    with log.open('x',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1,start_new_session=True)
        try:
            for line in p.stdout:
                f.write(line); f.flush(); print(line,end='',flush=True)
            return p.wait()
        except KeyboardInterrupt:
            print('Stopping owned two-lap runner; Gazebo remains intact.',flush=True)
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
                try: p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    try: p.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        raise RuntimeError('Runner shutdown not confirmed; inspect owned processes before restart')
            raise
        finally: p.stdout.close()

def validate_runtime():
    required=(RUNNER,PROFILE,ROOT/'best.pt',ORIGINAL/'filter_camera.py',ROOT/'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py',ROOT/'sotif_tests/sotif_validation/d2_r7/r7_core.py',ROOT/'sotif_tests/sotif_validation/d2_r7/r7_shadow.py')
    for p in required:
        if not p.is_file(): raise FileNotFoundError(str(p))
    # Check the installed runner actually supports the original wrapper interface.
    helptext=subprocess.run([sys.executable,str(RUNNER),'--help'],capture_output=True,text=True,timeout=30,check=True).stdout
    for flag in ('--profile','--case-id','--force-sidecar-baseline','--confirm-world-reset','--output','--case-wall-timeout','--motion-wait','--stuck-timeout'):
        if flag not in helptext: raise RuntimeError('Installed runner interface missing '+flag)
    if (os.getenv('ROS_DOMAIN_ID'),os.getenv('GAZEBO_MASTER_URI'))!=('96','http://127.0.0.1:11396'): raise RuntimeError('Expected domain 96 / port 11396')
    with socket.create_connection(('127.0.0.1',11396),timeout=2): pass

def metrics(path):
    counts=collections.Counter(); guard=0
    p=path/'r7.jsonl'
    if not p.is_file(): raise RuntimeError('Missing R7 controller evidence')
    for line in p.read_text().splitlines():
        try: d=json.loads(line)
        except ValueError: continue
        if d.get('event')=='COMMAND_REQUEST':
            counts['requests']+=1
            if d.get('mode')=='R7_PREDICTED' and d.get('speed',0)>0:
                counts['r7']+=1; counts['upper']+=bool(d.get('upper'))
    g=path/'guard.log'
    if not g.is_file() or not counts['requests']: raise RuntimeError('Missing command/guard evidence')
    for line in g.read_text().splitlines():
        try: d=json.loads(line)
        except ValueError: continue
        if d.get('event')=='GUARD_OUTPUT' and d.get('source')=='R7_PREDICTED' and d.get('speed',0)>0: guard+=1
    return dict(r7_requests=counts['r7'],r7_upper_requests=counts['upper'],r7_nonzero_output_transitions=guard)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','run','report']); p.add_argument('--output',type=Path,default=HERE/'results_r7_2laps_3tries'); p.add_argument('--confirm-world-reset',action='store_true'); p.add_argument('--limit',type=int,default=0); p.add_argument('--case-id'); p.add_argument('--start-case'); p.add_argument('--order',choices=['original','reverse'],default='original'); p.add_argument('--case-wall-timeout',type=float,default=900); p.add_argument('--motion-wait',type=float,default=50); p.add_argument('--shadow',action='store_true'); p.add_argument('--device',choices=['auto','cpu','cuda:0'],default='auto'); args=p.parse_args()
    rows=selection(); ids=[r['case_id'] for r in rows]
    if args.case_id and args.case_id not in ids: p.error('Unknown CASE')
    if args.start_case and args.start_case not in ids: p.error('Unknown start CASE')
    if args.limit<0 or args.case_wall_timeout<=0 or args.motion_wait<=0: p.error('Invalid limit/timeout')
    pending=ids[::-1] if args.order=='reverse' else ids[:]
    if args.start_case: pending=pending[pending.index(args.start_case):]
    if args.case_id: pending=[args.case_id]
    root=args.output.resolve()
    if not (root.parent==HERE or HERE in root.parents or ROOT/'validation_results' in root.parents): p.error('Use a dedicated output directory under this package or validation_results')
    if root==HERE: p.error('Output must be a separate result directory')
    if args.command=='plan':
        print(json.dumps({'catalog':str(CATALOG),'total_cases':len(ids),'laps_per_attempt':GOAL,'max_attempts_per_case':MAX_ATTEMPTS,'max_planned_attempts':len(ids)*MAX_ATTEMPTS,'selected':(pending[:args.limit] if args.limit else pending),'r7_mode':'shadow' if args.shadow else 'experimental'},indent=2)); return 0
    if args.command=='report':
        if not root.is_dir(): p.error('Result directory missing')
        if not (root/'campaign.json').is_file() or read_json(root/'campaign.json').get('goal_laps')!=GOAL: p.error('Not a two-lap campaign directory')
        report(root,rows); return 0
    if not args.confirm_world_reset: p.error('--confirm-world-reset is required: each CASE resets the existing world')
    validate_runtime()
    root.mkdir(parents=True,exist_ok=True)
    if not (root/'campaign.json').exists() and any(root.iterdir()): raise RuntimeError('Output directory is not empty; use a new campaign directory')
    with (HERE/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prof=read_json(PROFILE); prof['stack_launch_file']=str(HERE/'stack_adaptive_r7.launch.py')
        prof['disallowed_running_nodes']=list(dict.fromkeys(prof.get('disallowed_running_nodes',[])+['r7_manual_guard','r7_manual_controller']))
        for key in ('sidecar_script','lane_map','trajectory','vehicle_sdf','yolo_model'):
            if isinstance(prof.get(key),str) and not Path(prof[key]).is_absolute():
                prof[key]=str(ROOT/prof[key])
        config={'goal_laps':GOAL,'max_attempts':MAX_ATTEMPTS,'stuck_timeout':20,'catalog_sha256':digest(CATALOG),'original_profile_sha256':digest(PROFILE),'runner_sha256':digest(RUNNER),'control':not args.shadow,'device':args.device,'case_wall_timeout':args.case_wall_timeout,'motion_wait':args.motion_wait,'code_hashes':{x.name:digest(x) for x in sorted(HERE.glob('*.py'))},'r7_core_sha256':digest(ROOT/'sotif_tests/sotif_validation/d2_r7/r7_core.py'),'r7_shadow_sha256':digest(ROOT/'sotif_tests/sotif_validation/d2_r7/r7_shadow.py')}
        if (root/'campaign.json').exists() and read_json(root/'campaign.json')!=config: raise RuntimeError('Existing campaign settings differ; use a new output directory')
        write_json(root/'campaign.json',config); write_json(root/'profile_r7.json',prof)
        pending=[cid for cid in pending if not completed(root,cid)]
        if args.limit: pending=pending[:args.limit]
        print(f'TOTAL=570 TO_RUN={len(pending)} OUTPUT={root}',flush=True)
        try:
            for i,cid in enumerate(pending,1):
                while not completed(root,cid):
                    n=len(attempts(root,cid))+1
                    attempt=root/'runs'/cid/('attempt_'+now()); attempt.mkdir(parents=True,exist_ok=False)
                    stackout=attempt/'r7_stack'; env=os.environ.copy(); env.update(R7_BATCH_CASE=cid,R7_BATCH_STACK_OUTPUT=str(stackout),R7_BATCH_CONTROL='0' if args.shadow else '1',R7_BATCH_DEVICE=args.device)
                    cmd=[sys.executable,'-u',str(RUNNER),'run','--case-id',cid,'--profile',str(root/'profile_r7.json'),'--force-sidecar-baseline','--confirm-world-reset','--case-wall-timeout',str(args.case_wall_timeout),'--motion-wait',str(args.motion_wait),'--stuck-timeout','20','--output',str(attempt)]
                    write_json(attempt/'command.json',cmd); event(root,event='started',case_id=cid,attempt_dir=str(attempt)); print(f'\n=== R7 {i}/{len(pending)} {cid} TRY {n}/{MAX_ATTEMPTS} ===',flush=True)
                    rc=run_child(cmd,env,attempt/'terminal.log')
                    files=list(attempt.glob('two_lap_*/'+cid+'/case_result.json'))
                    if rc or len(files)!=1: raise RuntimeError(f'{cid}: runner failed or result missing (rc={rc}); see {attempt}')
                    d=read_json(files[0]); outcome=d.get('outcome')
                    if d.get('case_id')!=cid or outcome not in VALID: raise RuntimeError('Invalid result: '+str(files[0]))
                    laps=d.get('laps_completed')
                    if type(laps) is not int or laps<0 or laps>GOAL or (outcome==SUCCESS and laps!=GOAL): raise RuntimeError('Invalid two-lap result: '+str(files[0]))
                    m=metrics(stackout)
                    record={'case_id':cid,'attempt':n,'goal_laps':GOAL,'outcome':outcome,'laps_completed':d.get('laps_completed'),'returncode':rc,'result_file':str(files[0]),**m}
                    write_json(attempt/'completion.json',record); event(root,event='finished',**record); report(root,rows)
        except KeyboardInterrupt:
            event(root,event='interrupted'); return 130
        finally: report(root,rows)
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        print('STOP:',exc,file=sys.stderr); sys.exit(2)

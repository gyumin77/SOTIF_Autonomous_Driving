#!/usr/bin/env python3
"""570-case, three-continuous-lap R7 campaign using the unchanged original runner."""
import argparse, collections, csv, fcntl, hashlib, json, os, signal, socket, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT/'sotif_tests/camera_filter_570'
RUNNER = ORIGINAL/'run_three_laps_r7.py'
CATALOG = ORIGINAL/'cases_570.csv'
PROFILE = ORIGINAL/'profile_final.json'
VALID = {'THREE_LAPS_COMPLETE','FOUR_WHEELS_OUT','DRIVING_FAILURE','INCOMPLETE'}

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

def completed(root, cid):
    found=[]
    for p in sorted((root/'runs'/cid).glob('attempt_*/completion.json')):
        try:
            d=read_json(p)
            if d['case_id']==cid and d['outcome'] in VALID and d['returncode']==0: found.append(d)
        except (OSError,ValueError,KeyError): continue
    return found[-1] if found else None

def report(root, rows):
    result=[]
    for row in rows:
        cid=row['case_id']; d=completed(root,cid)
        result.append({**row, 'outcome':d['outcome'] if d else 'NOT_RUN', 'laps_completed':d.get('laps_completed','') if d else '', 'r7_requests':d.get('r7_requests','') if d else '', 'r7_upper_requests':d.get('r7_upper_requests','') if d else '', 'r7_nonzero_output_transitions':d.get('r7_nonzero_output_transitions','') if d else '', 'result_file':d.get('result_file','') if d else ''})
    p=root/'cases_summary.csv'; tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    tmp.replace(p)
    counts=collections.Counter(r['outcome'] for r in result)
    data={'total_cases':len(rows),'outcomes':dict(counts),'completed':len(rows)-counts['NOT_RUN'],'three_laps_complete':counts['THREE_LAPS_COMPLETE'],'laps_per_case':3,'lane_map_certification':'See original per-case results','r7_control_qualified':False}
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
            print('Stopping owned three-lap runner; Gazebo remains intact.',flush=True)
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
    for flag in ('--profile','--case-id','--force-sidecar-baseline','--confirm-world-reset','--output','--case-wall-timeout','--motion-wait'):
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
    p.add_argument('command',choices=['plan','run','report']); p.add_argument('--output',type=Path,default=HERE/'results_r7'); p.add_argument('--confirm-world-reset',action='store_true'); p.add_argument('--limit',type=int,default=0); p.add_argument('--case-id'); p.add_argument('--start-case'); p.add_argument('--order',choices=['original','reverse'],default='original'); p.add_argument('--case-wall-timeout',type=float,default=900); p.add_argument('--motion-wait',type=float,default=50); p.add_argument('--shadow',action='store_true'); p.add_argument('--device',choices=['auto','cpu','cuda:0'],default='auto'); p.add_argument('--no-resume',action='store_true'); args=p.parse_args()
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
        print(json.dumps({'catalog':str(CATALOG),'total_cases':len(ids),'laps_per_case':3,'max_planned_laps':1710,'selected':(pending[:args.limit] if args.limit else pending),'r7_mode':'shadow' if args.shadow else 'experimental'},indent=2)); return 0
    if args.command=='report':
        if not root.is_dir(): p.error('Result directory missing')
        report(root,rows); return 0
    if not args.confirm_world_reset: p.error('--confirm-world-reset is required: each CASE resets the existing world')
    validate_runtime()
    root.mkdir(parents=True,exist_ok=True)
    with (HERE/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prof=read_json(PROFILE); prof['stack_launch_file']=str(HERE/'stack_adaptive_r7.launch.py')
        prof['disallowed_running_nodes']=list(dict.fromkeys(prof.get('disallowed_running_nodes',[])+['r7_manual_guard','r7_manual_controller']))
        for key in ('sidecar_script','lane_map','trajectory','vehicle_sdf','yolo_model'):
            if isinstance(prof.get(key),str) and not Path(prof[key]).is_absolute():
                prof[key]=str(ROOT/prof[key])
        config={'catalog_sha256':digest(CATALOG),'original_profile_sha256':digest(PROFILE),'runner_sha256':digest(RUNNER),'control':not args.shadow,'device':args.device,'case_wall_timeout':args.case_wall_timeout,'motion_wait':args.motion_wait,'code_hashes':{x.name:digest(x) for x in sorted(HERE.glob('*.py'))},'r7_core_sha256':digest(ROOT/'sotif_tests/sotif_validation/d2_r7/r7_core.py'),'r7_shadow_sha256':digest(ROOT/'sotif_tests/sotif_validation/d2_r7/r7_shadow.py')}
        if (root/'campaign.json').exists() and read_json(root/'campaign.json')!=config: raise RuntimeError('Existing campaign settings differ; use a new output directory')
        write_json(root/'campaign.json',config); write_json(root/'profile_r7.json',prof)
        if not args.no_resume: pending=[cid for cid in pending if not completed(root,cid)]
        if args.limit: pending=pending[:args.limit]
        print(f'TOTAL=570 TO_RUN={len(pending)} OUTPUT={root}',flush=True)
        try:
            for i,cid in enumerate(pending,1):
                attempt=root/'runs'/cid/('attempt_'+now()); attempt.mkdir(parents=True,exist_ok=False)
                stackout=attempt/'r7_stack'; env=os.environ.copy(); env.update(R7_BATCH_CASE=cid,R7_BATCH_STACK_OUTPUT=str(stackout),R7_BATCH_CONTROL='0' if args.shadow else '1',R7_BATCH_DEVICE=args.device)
                cmd=[sys.executable,'-u',str(RUNNER),'run','--case-id',cid,'--profile',str(root/'profile_r7.json'),'--force-sidecar-baseline','--confirm-world-reset','--case-wall-timeout',str(args.case_wall_timeout),'--motion-wait',str(args.motion_wait),'--output',str(attempt)]
                write_json(attempt/'command.json',cmd); event(root,event='started',case_id=cid,attempt_dir=str(attempt)); print(f'\n=== R7 {i}/{len(pending)} {cid} ===',flush=True)
                rc=run_child(cmd,env,attempt/'terminal.log')
                files=list(attempt.glob('three_lap_*/'+cid+'/case_result.json'))
                if rc or len(files)!=1: raise RuntimeError(f'{cid}: runner failed or result missing (rc={rc}); see {attempt}')
                d=read_json(files[0]); outcome=d.get('outcome')
                if d.get('case_id')!=cid or outcome not in VALID: raise RuntimeError('Invalid result: '+str(files[0]))
                m=metrics(stackout)
                record={'case_id':cid,'outcome':outcome,'laps_completed':d.get('laps_completed'),'returncode':rc,'result_file':str(files[0]),**m}
                write_json(attempt/'completion.json',record); event(root,event='finished',**record); report(root,rows)
        except KeyboardInterrupt:
            event(root,event='interrupted'); return 130
        finally: report(root,rows)
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        print('STOP:',exc,file=sys.stderr); sys.exit(2)

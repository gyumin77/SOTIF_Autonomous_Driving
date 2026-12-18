"""Persistent matched D1 campaign. Screening and official results have separate ledgers."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

from d1_environment import (ROOT,HERE,STACKS,MAP,REFERENCE,BASE_MODEL,CATALOG,SIDECAR,
                            TRIAL_LIMIT_S, clean_owned, once, persist)

SOURCE_PLAN = ROOT/'validation_results/sotif_completion_20261207/campaign/plan.json'
SCREEN_IDS = ('CASE_1996','CASE_6003','CASE_3201','CASE_0932','CASE_6279')
ARMS = ('A','B','C','D')
COMPLETE = 'TWO_LAPS_COMPLETE'
MISSING = 'INVALID_SETUP'
SAFETY_FAILURES = {'UNSAFE_CONTINUED_MOTION','LANE_DEPARTURE'}
UNIT_GATE = ROOT/'validation_results/sotif_assist_v2_20261207/verified_summary.json'
ENDURANCE = ROOT/'validation_results/sotif_d1_d2_20261207/d1_endurance_nominal_retry/result.json'
BINARY_NAME = 'libsotif_guard_v2.so'
PROTOCOL = ROOT/'validation_results/sotif_d1_d2_20261207/PROTOCOL_KO.md'


def sha(path):
    with Path(path).open('rb') as file:
        digest=hashlib.sha256()
        while block:=file.read(1<<20):
            digest.update(block)
    return digest.hexdigest()


def configuration_files(plugin):
    return [*STACKS.values(), MAP, REFERENCE, BASE_MODEL, CATALOG, SIDECAR, PROTOCOL,
            ROOT/'best.pt', ROOT/'src/simulation_pkg/worlds/track.world', plugin,
            ROOT/'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py',
            ROOT/'sotif_tests/gamma_only_ablation/camera_recovery_node.py',
            *(HERE/name for name in ('campaign_d1.py','d1_environment.py','conservative_assist_v2.py',
                                     'conservative_assist_v21.py','assist_policy_v2.py',
                                     'safety_supervisor_v1.py','command_watchdog.py',
                                     'dynamic_departure_v2.py','launch_actuator_v2.py',
                                     'yolo_receipt_v21.py','audit_departure_bag.py'))]


def prepare(directory, library):
    directory.mkdir(parents=True,exist_ok=False)
    library.resolve(strict=True)
    plugin=directory/BINARY_NAME
    shutil.copy2(library,plugin)
    source=json.loads(SOURCE_PLAN.read_text())
    if len(source['rows'])!=2280 or source['unique_cases']!=570:
        raise ValueError('Unexpected repository scenario catalog')
    rows=source['rows']
    assert all(set(v['arm'] for v in rows if v['case_id']==i)==set(ARMS) for i in SCREEN_IDS)
    screening=[next(row for row in rows if row['case_id']==case and row['arm']==arm)
               for case in SCREEN_IDS for arm in ARMS]
    plan=dict(selected_candidate='D1_V2.1_0.40_mps',limit_s=TRIAL_LIMIT_S,
              scope='matched environmental conditions, no artificial faults', unique_cases=570,
              max_valid_attempts=3, first_success_stops_case=True, arms=list(ARMS),
              screen_rows=screening,rows=rows,repository_manifest_sha256=sha(SOURCE_PLAN),
              sha256={str(p):sha(p) for p in configuration_files(plugin)})
    persist(directory/'plan.json',plan)
    persist(directory/'pending.json',rows)
    persist(directory/'screen_pending.json',screening)
    print(f'{len(screening)} screening arm/conditions, {len(rows)} official records')


def guard(plan):
    verified=json.loads(UNIT_GATE.read_text())
    endurance=json.loads(ENDURANCE.read_text())
    if (verified['guard_matrix']['passes']!=10 or verified['integration']['pass']!=10
            or not verified['guard_matrix']['stop_trajectory_all_in_lane']
            or endurance['outcome']!='ENDURANCE_COMPLETE' or endurance['departure']['road']):
        raise ValueError('D1 independent stopping or nominal endurance gate unmet')
    for path,expected in plan['sha256'].items():
        if sha(path)!=expected:
            raise ValueError('Candidate source hash changed: '+path)


def attempts(stage,row):
    root=stage/'attempts'/row['case_id']/row['arm']
    records=[]
    for attempt in sorted(root.glob('*')):
        identity=attempt/'attempt.json'
        if not identity.is_file():
            continue
        final=attempt/'evidence/result.json'
        if not final.is_file():
            final.parent.mkdir(exist_ok=True)
            clean_owned(final.parent)
            persist(final,dict(outcome=MISSING,reason='previous attempt interrupted before final result'))
        when=json.loads(identity.read_text()).get('wall_unix_s',0.)
        records.append((when,json.loads(final.read_text())))
    return [item for _,item in sorted(records,key=lambda row:row[0])]


def progress(stage,rows,max_valid):
    pending=[]
    status=[]
    for row in rows:
        counts=Counter(x['outcome'] for x in attempts(stage,row))
        valid=sum(counts.values())-counts[MISSING]
        complete=bool(counts[COMPLETE]) or valid>=max_valid
        if not complete:
            pending.append(row)
        status.append(dict(case_id=row['case_id'],arm=row['arm'],valid=valid,
                           invalid=counts[MISSING],two_lap=counts[COMPLETE],safe_stop=counts['SAFE_STOP'],
                           safe_stationary=counts['SAFE_STATIONARY'],lane_departure=counts['LANE_DEPARTURE'],
                           unsafe=counts['UNSAFE_CONTINUED_MOTION'],terminal=complete))
    persist(stage/'pending.json',pending)
    with (stage/'status.csv.tmp').open('w',newline='') as file:
        out=csv.DictWriter(file,fieldnames=tuple(status[0]))
        out.writeheader()
        out.writerows(status)
    (stage/'status.csv.tmp').replace(stage/'status.csv')
    return pending, status


def freeze(directory, plan):
    guard(plan)
    screen=directory/'screen'
    remaining, status=progress(screen,plan['screen_rows'],1)
    if remaining:
        raise ValueError(f'{len(remaining)} screening records still pending')
    if any(x['arm']=='D' and (x['unsafe'] or x['lane_departure']) for x in status):
        raise ValueError('D1 safety gate failed in a representative condition')
    freeze_file=directory/'freeze.json'
    if freeze_file.exists():
        raise ValueError('An existing freeze is immutable')
    persist(freeze_file,dict(candidate=plan['selected_candidate'],plan_sha256=sha(directory/'plan.json'),
                             screening_sha256=sha(screen/'status.csv'),source_sha256=plan['sha256'],
                             official_records=len(plan['rows']),created_unix_s=time.time()))
    print('D1 freeze saved after matched representative screen')


def run(directory,phase,budget):
    plan=json.loads((directory/'plan.json').read_text())
    guard(plan)
    if phase=='final':
        freeze=json.loads((directory/'freeze.json').read_text())
        if (freeze['plan_sha256']!=sha(directory/'plan.json')
                or freeze['screening_sha256']!=sha(directory/'screen/status.csv')):
            raise ValueError('Frozen plan or screening ledger changed')
    rows=plan['screen_rows'] if phase=='screen' else plan['rows']
    stage=directory/phase
    stage.mkdir(exist_ok=True)
    max_valid=1 if phase=='screen' else plan['max_valid_attempts']
    count=0
    with (directory/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            pending,_=progress(stage,rows,max_valid)
            if not pending or budget and count>=budget:
                print(f'{phase} remaining {len(pending)} arm/conditions')
                return
            item=pending[0]
            if shutil.disk_usage(stage).free<12*1024**3:
                raise RuntimeError('Free disk space below 12 GiB')
            before=attempts(stage,item)
            if sum(x['outcome']==MISSING for x in before)>=2 and all(x['outcome']==MISSING for x in before[-2:]):
                raise RuntimeError(f'Repeated invalid setup {item["arm"]} {item["case_id"]}')
            unique=uuid4().hex
            run_dir=stage/'attempts'/item['case_id']/item['arm']/unique
            run_dir.mkdir(parents=True,exist_ok=False)
            persist(run_dir/'attempt.json',dict(id=unique,case_id=item['case_id'],arm=item['arm'],
                                               wall_unix_s=time.time(),catalog_sha256=sha(CATALOG)))
            result=once(run_dir/'evidence',item['case_id'],item['arm'],directory/BINARY_NAME,
                        plan['limit_s'])
            count+=1
            print(json.dumps(result),flush=True)
            # Each result is durable before checking the safety gate or budget.
            progress(stage,rows,max_valid)
            if item['arm']=='D' and result['outcome'] in SAFETY_FAILURES:
                raise RuntimeError(f'D1 safety gate rejected {item["case_id"]}: {result["outcome"]}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    for name in ('prepare','run','freeze'):
        part=sub.add_parser(name)
        part.add_argument('directory',type=Path)
        if name=='prepare':
            part.add_argument('--plugin',required=True,type=Path)
        if name=='run':
            part.add_argument('--phase',choices=('screen','final'),required=True)
            part.add_argument('--attempt-budget',type=int,default=0)
    args=parser.parse_args()
    directory=args.directory.resolve()
    if args.mode=='prepare':
        prepare(directory,args.plugin)
    elif args.mode=='freeze':
        with (directory/'experiment.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            freeze(directory,json.loads((directory/'plan.json').read_text()))
    else:
        run(directory,args.phase,args.attempt_budget)


if __name__=='__main__':
    main()

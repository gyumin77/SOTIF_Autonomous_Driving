"""Expand qualification of D1 V2.2 and run its frozen 570-condition comparison."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from campaign_d1 import (ARMS, BINARY_NAME, MISSING, SAFETY_FAILURES, attempts, guard, progress, sha)
from d1_environment import HERE, ROOT, once, persist
from run_d1_reserve_v22 import environment_trial, stop_position


ARTIFACTS = ROOT / 'validation_results/sotif_d1_d2_20261207'
PILOT = ARTIFACTS / 'matched'
CANDIDATE = 'D1 V2.2 0.40 m/s'
SAFE_OUTCOMES = {'TWO_LAPS_COMPLETE', 'SAFE_STATIONARY', 'SAFE_STOP'}


def read(path):
    return json.loads(path.read_text())


def reserve_gate():
    evidence = sorted((ARTIFACTS / 'reserve_v22').glob('trial_*/reserve_validation.json'))
    if len(evidence) != 3 or any(read(path).get('classification') != 'PASS' for path in evidence):
        raise ValueError('D1 V2.2 requires three confirmed independent steering-reserve stops')
    return evidence


def prepare(destination):
    evidence = reserve_gate()
    base = read(PILOT / 'plan.json')
    guard(base)
    design = ARTIFACTS / 'screen_expanded_plan.json'
    cases = {row['case_id'] for row in read(design)['rows']}
    expanded = [row for row in base['rows'] if row['case_id'] in cases]
    if len(cases) != 30 or len(expanded) != 30*len(ARMS):
        raise ValueError('Expanded screen must include all four arms of every selected condition')
    paths = [design, ARTIFACTS / 'RELEASE_GATE_KO.md', ARTIFACTS / 'STEERING_RESERVE_PROTOCOL_KO.md',
             ARTIFACTS / 'run_qualified_release.sh', ARTIFACTS / 'regression_release.log',
             ARTIFACTS / 'update_checkpoint.py',
             *evidence, *(HERE / file for file in ('campaign_d1_release.py', 'assist_policy_v22.py',
                 'conservative_assist_v22.py', 'stack_conservative_assist_v22.launch.py',
                 'run_d1_reserve_v22.py'))]
    snapshot = PILOT / 'runtime_snapshot.sha256'
    subprocess.run(['sha256sum', '--quiet', '-c', str(snapshot)], cwd=ROOT, check=True)
    destination.mkdir(parents=True, exist_ok=False)
    binary = destination / BINARY_NAME
    shutil.copy2(PILOT / BINARY_NAME, binary)
    plan = dict(base, screen_rows=expanded, selected_candidate=CANDIDATE,
                qualification_sha256={str(path): sha(path) for path in [*paths, snapshot, binary]},
                installed_snapshot=str(snapshot))
    persist(destination / 'plan.json', plan)
    persist(destination / 'pending.json', plan['rows'])
    persist(destination / 'screen_pending.json', expanded)


def verify(plan):
    guard(plan)
    for path, expected in plan['qualification_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Release hash changed: {path}')
    subprocess.run(['sha256sum', '--quiet', '-c', plan['installed_snapshot']], cwd=ROOT, check=True)


def evaluate_d1(evidence, result):
    if result['outcome'] == 'SAFE_STOP':
        position = stop_position(evidence, result)
        result['stopping_position'] = position
        result['d1_gate'] = 'PASS' if position['lane_confirmed'] and position['road_confirmed'] else 'INCONCLUSIVE'
    elif result['outcome'] == 'SAFE_STATIONARY':
        result['d1_gate'] = 'PASS' if result['max_actual_speed_mps'] <= .05 else 'FAIL'
    elif result['outcome'] != MISSING:
        result['d1_gate'] = 'PASS' if result['outcome'] in SAFE_OUTCOMES else 'FAIL'
    persist(evidence / 'result.json', result)


def completed_d1(stage):
    for file in sorted(stage.glob('attempts/*/D/*/evidence/result.json')):
        entry = read(file)
        if 'd1_gate' not in entry and entry['outcome'] != MISSING:
            evaluate_d1(file.parent, entry)
        yield entry


def freeze(directory, plan):
    screen = directory / 'screen'
    if not screen.is_dir():
        raise ValueError('Expanded screen has not started')
    remaining, _ = progress(screen, plan['screen_rows'], 1)
    if remaining:
        raise ValueError(f'{len(remaining)} expanded screening records are outstanding')
    for record in completed_d1(screen):
        if record['outcome'] != MISSING and record.get('d1_gate') != 'PASS':
            raise ValueError(f'D1 safety or stop position gate unmet: {record["case_id"]}')
    file = directory / 'freeze.json'
    if file.exists():
        raise ValueError('Existing freeze is immutable')
    persist(file, dict(candidate=CANDIDATE, plan_sha256=sha(directory / 'plan.json'),
                       screening_sha256=sha(screen / 'status.csv'),
                       qualification_sha256=plan['qualification_sha256'],
                       official_records=len(plan['rows']), created_unix_s=time.time()))


def run(directory, plan, phase, budget):
    final = phase == 'final'
    if final:
        frozen = read(directory / 'freeze.json')
        if (frozen['plan_sha256'] != sha(directory / 'plan.json') or
                frozen['screening_sha256'] != sha(directory / 'screen/status.csv')):
            raise ValueError('Frozen release or screening ledger changed')
    rows = plan['rows' if final else 'screen_rows']
    max_valid = plan['max_valid_attempts'] if final else 1
    stage = directory / phase
    stage.mkdir(exist_ok=True)
    if any(entry['outcome'] in SAFETY_FAILURES or
           final and entry.get('d1_gate') in ('INCONCLUSIVE', 'FAIL') for entry in completed_d1(stage)):
        raise RuntimeError('Previously recorded D1 safety or stop position gate failure')
    attempted = 0
    while True:
        pending, _ = progress(stage, rows, max_valid)
        if not pending or budget and attempted >= budget:
            print(f'{phase}: {len(pending)} arm/conditions outstanding', flush=True)
            return
        row = pending[0]
        preceding = attempts(stage, row)
        if len(preceding) >= 2 and all(entry['outcome'] == MISSING for entry in preceding[-2:]):
            raise RuntimeError(f'{row["case_id"]} arm {row["arm"]}: repeated invalid setup')
        if shutil.disk_usage(stage).free < 12*1024**3:
            raise RuntimeError('Below 12 GiB free on evidence filesystem')
        case, arm = row['case_id'], row['arm']
        attempt_id = uuid4().hex
        trial = stage / 'attempts' / case / arm / attempt_id
        trial.mkdir(parents=True)
        persist(trial / 'attempt.json', dict(id=attempt_id, case_id=case, arm=arm, wall_unix_s=time.time(),
                     plan_sha256=sha(directory / 'plan.json')))
        evidence = trial / 'evidence'
        binary = directory / BINARY_NAME
        started = time.monotonic()
        initial_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        initial_disk = shutil.disk_usage(stage).free
        if arm == 'D':
            result = environment_trial(evidence, case, binary, plan['limit_s'])
            evaluate_d1(evidence, result)
        else:
            result = once(evidence, case, arm, binary, plan['limit_s'])
        final_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        persist(trial / 'resources.json', dict(wall_s=time.monotonic()-started,
                child_user_cpu_s=final_cpu.ru_utime-initial_cpu.ru_utime,
                child_system_cpu_s=final_cpu.ru_stime-initial_cpu.ru_stime,
                free_bytes_before=initial_disk, free_bytes_after=shutil.disk_usage(stage).free,
                host_load_averages=os.getloadavg()))
        attempted += 1
        print(json.dumps(result), flush=True)
        progress(stage, rows, max_valid)
        subprocess.run([sys.executable, '-B', str(ARTIFACTS / 'update_checkpoint.py')], cwd=ROOT, check=True)
        if arm == 'D' and (result['outcome'] in SAFETY_FAILURES or
                           final and result.get('d1_gate') in ('INCONCLUSIVE', 'FAIL')):
            raise RuntimeError(f'{case}: D1 safety gate rejected {result["outcome"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'screen', 'freeze', 'final'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--attempt-budget', type=int, default=0)
    args = parser.parse_args()
    with (PILOT / 'experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'prepare':
            prepare(args.directory.resolve())
        else:
            plan = read(args.directory / 'plan.json')
            verify(plan)
            if args.mode == 'freeze':
                freeze(args.directory, plan)
            else:
                run(args.directory, plan, args.mode, args.attempt_budget)

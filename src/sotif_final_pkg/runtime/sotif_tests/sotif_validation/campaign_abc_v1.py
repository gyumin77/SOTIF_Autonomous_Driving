"""Continue the frozen A/B/C treatments without further D1 runs."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time
from uuid import uuid4

from campaign_d1 import BINARY_NAME, COMPLETE, MISSING, attempts, sha
from campaign_d1_release import ARTIFACTS, PILOT, read, verify
from d1_environment import BASE_MODEL, ROOT, SIDECAR, STACKS, once, persist

ARMS = ('A', 'B', 'C')
OLD = ARTIFACTS / 'release_v22'
OLD_STAGE = OLD / 'final'
WORLD = ROOT / 'src/simulation_pkg/worlds/track.world'
PAUSE_RECEIPT = ROOT / 'validation_results/sotif_recovery_20261208/pause_receipt.json'
LOCK = PILOT / 'experiment.lock'


def old_config():
    plan = read(OLD / 'plan.json')
    frozen = read(OLD / 'freeze.json')
    if (frozen['plan_sha256'] != sha(OLD / 'plan.json')
            or frozen['screening_sha256'] != sha(OLD / 'screen/status.csv')):
        raise ValueError('Frozen campaign metadata differs')
    verify(plan)
    if plan['max_valid_attempts'] != 3 or not plan['first_success_stops_case']:
        raise ValueError('Unknown retry policy')
    return plan, frozen['plan_sha256']


def import_attempts(rows, source_hash):
    keys = {(row['case_id'], row['arm']) for row in rows}
    imported = []
    with (OLD_STAGE / 'status.csv').open() as file:
        expected = {(row['case_id'], row['arm']): int(row['valid'])
                    for row in csv.DictReader(file) if row['arm'] in ARMS}
    counts = Counter()
    for arm in ARMS:
        for metadata in sorted(OLD_STAGE.glob(f'attempts/*/{arm}/*/attempt.json')):
            attempt = read(metadata)
            key = attempt['case_id'], attempt['arm']
            if key not in keys or key != (metadata.parents[2].name, arm):
                raise ValueError(f'Unexpected provenance {metadata}')
            evidence = metadata.parent / 'evidence'
            result_file = evidence / 'result.json'
            result = read(result_file)
            if result['outcome'] == MISSING:
                continue
            stack = read(evidence / 'stack_command.json')
            sidecar = read(evidence / 'condition_command.json')
            world, spawn = read(evidence / 'launch_commands.json')
            if (attempt.get('plan_sha256') != source_hash or
                (result['case_id'], result['arm']) != key or result['artificial_fault_injected'] is not False or
                stack != ['ros2', 'launch', str(STACKS[arm]), 'camera_topic:=/sotif/camera/image_raw'] or
                sidecar != ['/usr/bin/python3', '-B', str(SIDECAR), '--case-id', key[0]] or
                world != ['gzserver', '--pause', str(WORLD), '-s', 'libgazebo_ros_init.so', '-s', 'libgazebo_ros_factory.so'] or
                spawn != ['ros2', 'run', 'gazebo_ros', 'spawn_entity.py', '-file', str(BASE_MODEL),
                          '-entity', 'ego_vehicle', '-x', '-2.535', '-y', '-22.704', '-z', '.015',
                          '-Y', '1.56369', '-timeout', '20']):
                raise ValueError(f'Incompatible baseline attempt {metadata}')
            imported.append(dict(case_id=key[0], arm=arm, id=attempt['id'], outcome=result['outcome'],
                                 at=attempt['wall_unix_s'], result_path=str(result_file),
                                 result_sha256=sha(result_file)))
            counts[key] += 1
    if any(counts[key] != expected[key] for key in keys):
        raise ValueError('Validated baseline attempt counts disagree with checkpointed ledger')
    if len({entry['id'] for entry in imported}) != len(imported):
        raise ValueError('Duplicate baseline attempt IDs')
    return imported


def prepare(directory):
    if not PAUSE_RECEIPT.is_file():
        raise ValueError('Original campaign pause receipt is required')
    plan, source_hash = old_config()
    rows = [row for row in plan['rows'] if row['arm'] in ARMS]
    if len(rows) != len({(row['case_id'], row['arm']) for row in rows}) or len(rows) != 1710:
        raise ValueError('Expected 570 unique conditions per arm')
    imported = import_attempts(rows, source_hash)
    directory.mkdir(parents=True, exist_ok=False)
    imports = directory / 'imports.json'
    persist(imports, imported)
    manifest = dict(version='ABC_CONTINUATION_V1', source_release=str(OLD),
                    source_plan_sha256=source_hash, source_freeze_sha256=sha(OLD / 'freeze.json'),
                    imports_sha256=sha(imports), runner_sha256=sha(Path(__file__)),
                    limit_s=plan['limit_s'], max_valid_attempts=plan['max_valid_attempts'], rows=rows)
    persist(directory / 'plan.json', manifest)
    checkpoint(directory, manifest, index(imported))
    print(f'{len(imported)} compatible original A/B/C attempts imported by reference', flush=True)


def index(imported):
    by_key = defaultdict(Counter)
    for item in imported:
        by_key[item['case_id'], item['arm']][item['outcome']] += 1
    return by_key


def checkpoint(directory, plan, copied):
    pending, table = [], []
    totals = {arm: Counter() for arm in ARMS}
    for row in plan['rows']:
        key = row['case_id'], row['arm']
        original = copied.get(key, Counter())
        new = Counter(entry['outcome'] for entry in attempts(directory, row))
        total = original + new
        valid = sum(total.values()) - total[MISSING]
        done = total[COMPLETE] > 0 or valid >= plan['max_valid_attempts']
        if not done:
            pending.append(dict(row, remaining_valid_attempts=plan['max_valid_attempts']-valid))
        table.append(dict(case_id=key[0], arm=key[1], imported=sum(original.values()),
                          new_valid=sum(new.values())-new[MISSING], invalid=new[MISSING],
                          two_laps=total[COMPLETE], lane_departure=total['LANE_DEPARTURE'],
                          valid=valid, terminal=done))
        metrics = totals[key[1]]
        metrics['terminal'] += done
        metrics['valid'] += valid
        metrics['original'] += sum(original.values())
        metrics['new_valid'] += sum(new.values())-new[MISSING]
        metrics['invalid'] += new[MISSING]
        metrics['two_laps'] += total[COMPLETE]
    persist(directory / 'pending.json', pending)
    temporary = directory / 'status.csv.tmp'
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=tuple(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temporary.replace(directory / 'status.csv')
    persist(directory / 'checkpoint.json', dict(records=len(table), terminal=len(table)-len(pending),
            pending=len(pending), arms=totals, official_d1_attempts=0,
            next_condition=pending[0] if pending else None))
    return pending


def run(directory, budget):
    current, source_hash = old_config()
    plan = read(directory / 'plan.json')
    imports_path = directory / 'imports.json'
    if (plan['source_plan_sha256'] != source_hash or plan['source_freeze_sha256'] != sha(OLD / 'freeze.json')
            or plan['runner_sha256'] != sha(Path(__file__)) or plan['imports_sha256'] != sha(imports_path)
            or plan['rows'] != [row for row in current['rows'] if row['arm'] in ARMS]
            or plan['limit_s'] != current['limit_s'] or plan['max_valid_attempts'] != current['max_valid_attempts']):
        raise ValueError('Continuation manifest differs from the original compatibility contract')
    imported = read(imports_path)
    if any(sha(item['result_path']) != item['result_sha256'] for item in imported):
        raise ValueError('An imported frozen outcome changed')
    copied = index(imported)
    count = 0
    while True:
        pending = checkpoint(directory, plan, copied)
        if not pending or budget and count >= budget or (directory / 'pause.request').exists():
            print(f'A/B/C checkpoint: {len(pending)} unfinished condition records', flush=True)
            return
        row = pending[0]
        case, arm = row['case_id'], row['arm']
        prior = attempts(directory, row)
        if len(prior) >= 2 and all(item['outcome'] == MISSING for item in prior[-2:]):
            raise RuntimeError(f'Repeated invalid setup for {case} arm {arm}')
        if shutil.disk_usage(directory).free < 12 * 1024**3:
            raise RuntimeError('Below 12 GiB free on evidence filesystem')
        run_id = uuid4().hex
        trial = directory / 'attempts' / case / arm / run_id
        trial.mkdir(parents=True)
        persist(trial / 'attempt.json', dict(id=run_id, case_id=case, arm=arm,
                wall_unix_s=time.time(), plan_sha256=sha(directory / 'plan.json')))
        result = once(trial / 'evidence', case, arm, OLD / BINARY_NAME, plan['limit_s'])
        print(json.dumps(result), flush=True)
        count += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--attempt-budget', type=int, default=0)
    args = parser.parse_args()
    with LOCK.open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'prepare':
            prepare(args.directory.resolve())
        else:
            run(args.directory.resolve(), args.attempt_budget)

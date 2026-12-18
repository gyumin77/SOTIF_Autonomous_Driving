"""Prepare or resume the repository's sequential four-arm SOTIF campaign."""
import argparse
from collections import Counter
import csv
import time
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / 'sotif_tests/adaptive_gamma_v3'
sys.path.insert(0, str(BASELINES))
from batch_two_laps import CATALOG, RUNNER, SUCCESS, TERMINAL, build_cases, validate_profile

PROFILES = {'A': 'filter_only', 'B': 'fixed_gamma_clahe', 'C': 'adaptive_gamma_clahe', 'D': None}
MAX_ATTEMPTS = 3


def write_json(path, value):
    swap = path.with_suffix('.tmp')
    swap.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    swap.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select_pilot(cases):
    historical = (BASELINES / 'pilot_cases.txt').read_text().splitlines()
    known = {row['case_id']: row for row in cases}
    anchors = {line.strip() for line in historical if line.strip() in known}
    chosen = set(anchors)
    # Approximately thirty cases are chosen deterministically, covering no glare and
    # 0.35/0.70 strengths, all colors, and low/mid/high brightness.
    for intensity in ('30', '70', '100'):
        for color in ('white', 'yellow', 'cool_white'):
            for row, side, alpha in (('none', 'none', '0.0'),
                                     ('top', 'left', '0.35'),
                                     ('middle', 'center', '0.7')):
                chosen.add(next(item['case_id'] for item in cases if
                           (item['brightness_pct'], item['color'], item['glare_row'],
                            item['glare_side'], float(item['glare_alpha'])) ==
                           (intensity, color, row, side, float(alpha))))
    ranked = [item['case_id'] for item in cases if item['case_id'] in chosen - anchors]
    # Preserve the factorial coverage. Retain extra historical cases if the sets differ.
    return sorted(anchors | set(ranked))


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=False)
    cases = build_cases(CATALOG)
    profiles = {}
    files = [CATALOG, RUNNER, ROOT / 'best.pt',
             ROOT / 'lane_monitor/data/lane_boundaries.json',
             ROOT / 'src/simulation_pkg/worlds/track.world']
    for arm, variant in PROFILES.items():
        if variant is None:
            continue
        profile = BASELINES / 'profiles' / f'{variant}.json'
        launch = validate_profile(profile, variant)
        profiles[arm] = str(profile)
        files.extend((profile, launch))
    plan = dict(protocol='repository two-lap per-case comparison', catalog=str(CATALOG),
                unique_cases=len(cases), variants=list(PROFILES), max_valid_attempts=MAX_ATTEMPTS,
                first_success_ends_case=True, no_shadows_in_catalog=True,
                profiles=profiles, pilot_ids=select_pilot(cases),
                source_sha256={str(path): sha256(path) for path in files},
                rows=[dict(arm=arm, **case) for case in cases for arm in PROFILES])
    write_json(directory / 'plan.json', plan)
    write_json(directory / 'pending.json', plan['rows'])
    print(f"{plan['unique_cases']} conditions, {len(plan['rows'])} arm/condition records, "
          f"{len(plan['pilot_ids'])} screening IDs")


def frozen_configuration(plan, freeze, stage):
    if freeze.get('perception_and_closed_loop') != 'PASS' or freeze.get('evaluator') != 'PASS':
        raise ValueError('Independent perception, closed-loop and evaluator gates must pass.')
    if stage == 'final' and freeze.get('representative_screening') != 'PASS':
        raise ValueError('Representative screening must pass.')
    hashes = freeze['sha256']
    for path, digest in [*plan['source_sha256'].items(), *hashes.items()]:
        if sha256(Path(path)) != digest:
            raise ValueError(f'Frozen source mismatch: {path}')
    finalized = {}
    for arm, source in plan['profiles'].items():
        profile = Path(freeze['profiles'][arm]).resolve()
        data = json.loads(profile.read_text())
        baseline = json.loads(Path(source).read_text())
        # Use one reviewed map across arms and preserve baseline perception/control.
        if {**data, 'lane_map': baseline['lane_map']} != baseline:
            raise ValueError(f'{arm} may change only the evaluation map.')
        finalized[arm] = profile
    finalized['D'] = Path(freeze['d_profile']).resolve()
    maps = set()
    for arm, profile in finalized.items():
        options = json.loads(profile.read_text())
        launch = (ROOT / options['stack_launch_file']).resolve()
        lane_map = (ROOT / options['lane_map']).resolve()
        if any(str(path) not in hashes for path in (profile, launch, lane_map)):
            raise ValueError(f'Freeze the profile, launch and evaluator map for {arm}.')
        maps.add(lane_map)
    if len(maps) != 1:
        raise ValueError('Use the same reviewed evaluation map for each arm.')
    return {arm: str(profile) for arm, profile in finalized.items()}


def classify_case(attempt, case_id):
    candidates = list(attempt.glob(f'two_lap_*/{case_id}/case_result.json'))
    if len(candidates) != 1:
        return dict(outcome='INVALID_SETUP', reason='missing or ambiguous complete raw result')
    result = json.loads(candidates[0].read_text())
    if (result.get('case_id') != case_id or result.get('outcome') not in TERMINAL
            or not result.get('lane_map_reviewed')):
        return dict(outcome='INVALID_SETUP', reason='invalid result or unreviewed trial map',
                    original_outcome=result.get('outcome'))
    return dict(outcome=result['outcome'], raw_result=str(candidates[0]))


def recover(directory, arm, case_id):
    records = []
    for attempt in sorted((directory / 'attempts' / arm / case_id).glob('*')):
        manifest = attempt / 'attempt.json'
        if not manifest.is_file():
            continue
        started = json.loads(manifest.read_text())
        finished = attempt / 'result.json'
        if not finished.is_file():
            # The old runner writes case_result.json only after the attempt.
            write_json(finished, classify_case(attempt, case_id))
        records.append({**started, **json.loads(finished.read_text())})
    return records


def run_attempt(directory, item, profile):
    case, arm = item['case_id'], item['arm']
    unique = uuid4().hex
    attempt = directory / 'attempts' / arm / case / unique
    attempt.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', '-u', str(RUNNER), 'run', '--cases', str(CATALOG),
               '--case-id', case, '--profile', profile, '--confirm-world-reset',
               '--force-sidecar-baseline', '--case-wall-timeout', '300', '--motion-wait', '50',
               '--stuck-timeout', '20', '--output', str(attempt)]
    write_json(attempt / 'attempt.json', dict(id=unique, case_id=case, arm=arm, command=command,
                                             free_bytes=shutil.disk_usage(attempt).free,
                                             load_averages=os.getloadavg()))
    started = time.monotonic()
    env = dict(os.environ, ROS_LOG_DIR=str(attempt / 'ros'), YOLO_CONFIG_DIR=str(attempt / 'yolo'),
               MPLCONFIGDIR=str(attempt / 'matplotlib'), PYTHONDONTWRITEBYTECODE='1')
    with (attempt / 'runner.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            process.wait(timeout=340)
            result = classify_case(attempt, case)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            # Preserve and reconcile any complete result on the next invocation.
            if isinstance(exc, KeyboardInterrupt):
                raise
            result = dict(outcome='INVALID_SETUP', reason='outer wall timeout')
    result.update(elapsed_wall_s=time.monotonic() - started, free_bytes_end=shutil.disk_usage(attempt).free)
    write_json(attempt / 'result.json', result)
    return result


def status(directory, rows):
    pending, summary = [], []
    for item in rows:
        records = recover(directory, item['arm'], item['case_id'])
        counts = Counter(x['outcome'] for x in records)
        valid = sum(counts[x] for x in TERMINAL)
        if not counts[SUCCESS] and valid < MAX_ATTEMPTS:
            pending.append(item)
        summary.append(dict(arm=item['arm'], case_id=item['case_id'], valid_attempts=valid,
                            invalid_setup=counts['INVALID_SETUP'], completions=counts[SUCCESS],
                            terminal=bool(counts[SUCCESS] or valid >= MAX_ATTEMPTS)))
    write_json(directory / 'pending.json', pending)
    with (directory / 'case_progress.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (directory / 'case_progress.tmp').replace(directory / 'case_progress.csv')
    return pending


def run(directory, freeze_path, stage):
    plan = json.loads((directory / 'plan.json').read_text())
    freeze = json.loads(freeze_path.read_text())
    if freeze.get('plan_sha256') != sha256(directory / 'plan.json'):
        raise ValueError('The campaign plan must match the frozen SHA-256.')
    profiles = frozen_configuration(plan, freeze, stage)
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('GAZEBO_MASTER_URI')) != (
            '96', 'http://127.0.0.1:11396'):
        raise ValueError('Use the dedicated domain-96 simulation.')
    rows = [item for item in plan['rows']
            if stage == 'final' or item['case_id'] in plan['pilot_ids']]
    output = directory / stage
    output.mkdir(exist_ok=True)
    with (directory / 'world.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        copy = output / 'freeze.json'
        if copy.is_file() and json.loads(copy.read_text()) != freeze:
            raise ValueError('Resume requires the same freeze record.')
        if not copy.is_file():
            write_json(copy, freeze)
        while pending := status(output, rows):
            if shutil.disk_usage(output).free < 10 * 1024**3:
                raise RuntimeError('Less than 10 GiB available. Pending queue saved.')
            first = pending[0]
            retries = 0
            while run_attempt(output, first, profiles[first['arm']])['outcome'] == 'INVALID_SETUP':
                retries += 1
                if retries >= 2:
                    status(output, rows)
                    raise RuntimeError('Two consecutive invalid setups. Pending queue saved.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('directory', type=Path)
    runner = sub.add_parser('run')
    runner.add_argument('directory', type=Path)
    runner.add_argument('--freeze', type=Path, required=True)
    runner.add_argument('--stage', required=True, choices=('screen', 'final'))
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.directory.resolve())
    else:
        run(args.directory.resolve(), args.freeze.resolve(), args.stage)


if __name__ == '__main__':
    main()

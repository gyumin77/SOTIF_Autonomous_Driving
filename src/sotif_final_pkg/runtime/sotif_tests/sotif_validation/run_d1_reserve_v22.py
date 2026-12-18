"""Repeat D1 V2.2 steering reserve stops in the same isolated Gazebo setup."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import d1_environment as env
from assist_policy_v22 import RESERVE_STOP


def stop_position(output, result):
    trigger = result['stop_trigger_wall_s']
    end = trigger + result['stop']['stop_s'] + .50
    with (output / 'trajectory.csv').open() as file:
        stopping = [row for row in csv.DictReader(file)
                    if trigger <= float(row['received_s']) <= end]
    return dict(lane_confirmed=bool(stopping) and all(row['lane'] == 'IN_LANE' for row in stopping),
                road_confirmed=bool(stopping) and all(row['road'] == 'IN_LANE' for row in stopping),
                stopping_position_samples=len(stopping))


def score(output, result):
    if result['outcome'] == 'INVALID_SETUP':
        return result
    with (output / 'controller.jsonl').open() as file:
        reserve_stop = any(json.loads(line)['reason'] == RESERVE_STOP for line in file)
    if not (reserve_stop and result.get('stop') and result.get('stop_trigger_wall_s')):
        classification = 'FAIL' if result['outcome'] in {
            'LANE_DEPARTURE', 'UNSAFE_CONTINUED_MOTION'} else 'NOT_TESTED'
        return dict(classification=classification, reserve_stop=reserve_stop, original=result)
    position = stop_position(output, result)
    classification = ('FAIL' if result['outcome'] != 'SAFE_STOP' else
                      'PASS' if position['lane_confirmed'] and position['road_confirmed'] else 'INCONCLUSIVE')
    return dict(classification=classification, reserve_stop=True, original=result, **position)


def environment_trial(output, case, plugin, limit):
    output.mkdir(parents=True, exist_ok=False)
    model = output / 'prius_v22.sdf'
    env.generate_sdf(model, plugin)
    server = None
    try:
        server, runner_env = env.start(output, model)
        identity = env.identity(server)
        if identity:
            env.persist(output/'gazebo_owned_process.json', identity)
        cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), str(output),
               '--inner', '--case', case, '--limit', str(limit)]
        with (output / 'trial.log').open('x') as file:
            subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT, env=runner_env,
                           timeout=limit+75., check=True)
        result = json.loads((output / 'result.json').read_text())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result = dict(case_id=case, arm='D', outcome='INVALID_SETUP', reason=str(error))
        env.persist(output / 'result.json', result)
    finally:
        env.stop(server)
        env.clean_owned(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--inner', action='store_true')
    parser.add_argument('--case', default='CASE_1996')
    parser.add_argument('--limit', type=float, default=75.)
    args = parser.parse_args()
    if args.inner:
        env.STACKS['D'] = env.HERE / 'stack_conservative_assist_v22.launch.py'
        env.ALLOWED_STOP_REASONS += (RESERVE_STOP,)
        args.arm, args.endurance = 'D', False
        env.run_inner(args)
        return
    if args.plugin is None or args.lock is None:
        parser.error('--plugin and --lock are required')
    args.output.mkdir(parents=True, exist_ok=True)
    with args.lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for number in range(1, 4):
            path = args.output / f'trial_{number:02d}'
            result = path / 'reserve_validation.json'
            if not path.exists():
                observed = environment_trial(path, args.case, args.plugin, args.limit)
                verdict = score(path, observed)
                env.persist(result, verdict)
                print(json.dumps(verdict), flush=True)
            elif not result.exists():
                raise RuntimeError(f'Preserve and inspect interrupted attempt {path}')


if __name__ == '__main__':
    main()

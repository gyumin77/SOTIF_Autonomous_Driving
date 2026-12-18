"""Run the D2 nominal qualification on the shared dedicated Gazebo instance."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import d1_environment as env

LOCK = env.ROOT / 'validation_results/sotif_d1_d2_20261207/matched/experiment.lock'


def trial(output, case, limit, plugin):
    output.mkdir(parents=True, exist_ok=False)
    server = None
    model = output / 'prius_d2.sdf'
    env.generate_sdf(model, plugin)
    try:
        server, child_env = env.start(output, model)
        if identity := env.identity(server):
            env.persist(output/'gazebo_owned_process.json', identity)
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), str(output),
                   '--inner', '--case', case, '--limit', str(limit)]
        env.persist(output/'inner_command.json', command)
        with (output / 'trial.log').open('x') as log:
            subprocess.run(command, env=child_env, cwd=env.ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=limit+90.)
        result = json.loads((output/'result.json').read_text())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result = dict(outcome='INVALID_SETUP', case_id=case, arm='D', reason=str(exc))
        env.persist(output/'result.json', result)
    finally:
        env.stop(server)
        env.clean_owned(output)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument('--inner', action='store_true')
    parser.add_argument('--case', default='CASE_1996')
    parser.add_argument('--limit', type=float, default=900.)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.inner:
        env.STACKS['D'] = env.HERE / 'stack_d2_nominal_r1.launch.py'
        args.arm, args.endurance = 'D', False
        env.run_inner(args)
    else:
        if args.plugin is None:
            parser.error('--plugin is required')
        with LOCK.open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            trial(args.output, args.case, args.limit, args.plugin.resolve(strict=True))

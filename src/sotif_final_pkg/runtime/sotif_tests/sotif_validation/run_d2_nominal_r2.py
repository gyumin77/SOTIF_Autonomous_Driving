"""Nominal-only D2 R2 verification with the existing fixed Gamma/CLAHE front end."""
import argparse
from pathlib import Path
import fcntl
import json
import subprocess
import sys

import d1_environment as env
from run_d2_nominal_r1 import LOCK


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = out/'prius_d2_r2.sdf'
    env.generate_sdf(model, args.plugin)
    server = None
    try:
        server, child_env = env.start(out, model)
        command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),str(out),'--inner',
                   '--case',args.case,'--limit',str(args.limit)]
        env.persist(out/'inner_command.json',command)
        with (out/'trial.log').open('x') as file:
            subprocess.run(command, env=child_env, cwd=env.ROOT, stdout=file, stderr=subprocess.STDOUT,
                           check=True, timeout=args.limit+90.)
        result = json.loads((out/'result.json').read_text())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        result = dict(arm='D', case_id=args.case, outcome='INVALID_SETUP', reason=str(error))
        env.persist(out/'result.json',result)
    finally:
        env.stop(server)
        env.clean_owned(out)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--case',default='CASE_1996')
    parser.add_argument('--limit',type=float,default=900.)
    parser.add_argument('--plugin',type=Path)
    parser.add_argument('--inner',action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.inner:
        env.STACKS['D'] = env.HERE/'stack_d2_nominal_r2.launch.py'
        args.arm,args.endurance = 'D',False
        env.run_inner(args)
    else:
        if args.plugin is None:
            parser.error('--plugin is required')
        args.plugin = args.plugin.resolve(strict=True)
        with LOCK.open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args)

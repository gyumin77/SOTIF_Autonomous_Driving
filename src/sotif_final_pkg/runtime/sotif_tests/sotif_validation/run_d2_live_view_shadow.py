"""Run one matched live shadow diagnostic on the dedicated Gazebo instance."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import d1_environment as env
from run_d2_nominal_r1 import LOCK

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plugin',type=Path)
    parser.add_argument('--inner',action='store_true')
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.inner:
        env.STACKS['D'] = env.HERE/'stack_d2_live_view_shadow.launch.py'
        original_child=env.child
        def with_shadow_path(output,label,command):
            if label=='stack':
                command=[*command,f'shadow_output:={output/"live_views.jsonl"}']
            return original_child(output,label,command)
        env.child=with_shadow_path
        args.arm,args.case,args.limit,args.endurance='D','CASE_1996',105.,False
        env.run_inner(args)
    else:
        if args.plugin is None:
            parser.error('--plugin is required')
        with LOCK.open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            args.output.mkdir(parents=True)
            sdf=args.output/'prius_d2_shadow.sdf'
            env.generate_sdf(sdf,args.plugin.resolve(strict=True))
            server=None
            try:
                server, child_env=env.start(args.output,sdf)
                command=[sys.executable,'-B','-u',str(Path(__file__).resolve()),str(args.output),'--inner']
                with (args.output/'trial.log').open('x') as file:
                    subprocess.run(command,env=child_env,cwd=env.ROOT,stdout=file,stderr=subprocess.STDOUT,
                                   check=True,timeout=190.)
            finally:
                env.stop(server)
                env.clean_owned(args.output)

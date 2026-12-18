#!/usr/bin/env python3
"""Generate immutable profiles for FOUR matched SOTIF comparison arms."""
import argparse,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
WS=HERE.parent.parent
STACKS={
 'filter_only': WS/'sotif_tests/camera_filter_570/stack_original.launch.py',
 'fixed_gamma_clahe': WS/'sotif_tests/gamma_only_ablation/stack_gamma_only.launch.py',
 'adaptive_gamma_clahe': HERE/'stack_adaptive_only.launch.py',
 'adaptive_gamma_lane_v3': HERE/'stack_adaptive_tracking.launch.py',
}
def build(base_path,out):
    base=json.loads(base_path.read_text(encoding='utf-8'))
    out.mkdir(parents=True,exist_ok=True)
    for key,launch in STACKS.items():
        if not launch.is_file():raise FileNotFoundError(f'Missing launch for {key}: {launch}')
        profile=dict(base)
        profile['stack_launch_file']=str(launch.resolve())
        nodes=list(profile.get('disallowed_running_nodes',[]))
        for name in ('sotif_adaptive_gamma_v3','sotif_camera_recovery','sotif_lane_tracking_v3_bridge',
                     'sotif_lane_tracking_v2_bridge','sotif_lane_prediction_bridge'):
            if name not in nodes:nodes.append(name)
        profile['disallowed_running_nodes']=nodes
        text=json.dumps(profile,ensure_ascii=False,indent=2)+'\n'
        target=out/f'{key}.json'
        if target.is_file():
            if target.read_text(encoding='utf-8')!=text:
                raise RuntimeError(f'Refusing overwrite changed profile: {target}')
        else:target.write_text(text,encoding='utf-8')
        print(f'{key:<28} {target}')
    print('BASE_SHA256',hashlib.sha256(base_path.read_bytes()).hexdigest())
    print('All four groups share identical world/vehicle/camera settings; only stack_launch_file differs.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=WS/'sotif_tests/camera_filter_570/profile_final.json')
    p.add_argument('--out',type=Path,default=HERE/'profiles')
    a=p.parse_args();build(a.base.expanduser().resolve(),a.out.expanduser().resolve())
if __name__=='__main__':main()

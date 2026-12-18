"""Plot actual measured speed, steering and authority states across one fault."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    trial = args.trial
    result = json.loads((trial/'result.json').read_text())
    event = result['fault_wall_s']
    controller = [json.loads(line) for line in (trial/'controller.jsonl').read_text().splitlines()]
    actuator = [json.loads(line) for line in (trial/'actuator_status.jsonl').read_text().splitlines()]
    with (trial/'odometry.csv').open() as stream:
        poses = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    fig, axes = plt.subplots(3,1,figsize=(9,6.5),sharex=True,
                             gridspec_kw={'height_ratios':[1.2,1.,1.]})
    axes[0].plot([x['received_s']-event for x in poses],
                 [x['p3d_speed_mps'] for x in poses], label='P3D speed')
    axes[0].plot([x['monotonic_ns']/1e9-event for x in actuator],
                 [x['speed'] for x in actuator], ls='--',label='Actuator output')
    axes[1].plot([x['monotonic_ns']/1e9-event for x in actuator], [x['steering'] for x in actuator])
    states = ('STOPPED','RECOVERY_PENDING','STOPPING','DEGRADED','NORMAL')
    axes[2].step([x['wall_s']-event for x in controller],
                 [states.index(x['mode']) for x in controller], where='post', color='#945849')
    axes[2].set_yticks(range(len(states)), labels=states)
    axes[0].set_ylabel('Speed (m/s)')
    axes[1].set_ylabel('Steering (rad)')
    axes[2].set_xlabel('Seconds from perception fault')
    for axis in axes:
        axis.axvline(0,color='#555',ls=':')
        axis.set_xlim(-1.9,4.5)
        axis.grid(alpha=.25)
    axes[0].legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(args.output,dpi=155)


if __name__ == '__main__':
    main()

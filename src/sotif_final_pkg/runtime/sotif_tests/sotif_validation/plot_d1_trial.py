"""Plot measured motion, commanded motion and perception state for one D1 trial."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def plot_trial(directory, output):
    trajectory = read_rows(directory / 'trajectory.csv')
    command = read_rows(directory / 'command.csv')
    with (directory / 'controller.jsonl').open() as file:
        controller = [json.loads(line) for line in file]
    result = json.loads((directory / 'result.json').read_text())
    if not trajectory:
        raise ValueError('Independent motion samples are unavailable')
    start = float(trajectory[0]['received_s'])
    times = [float(row['received_s'])-start for row in trajectory]
    x, y = ([float(row[key]) for row in trajectory] for key in ('x_m', 'y_m'))
    command_t = [float(row['wall_s'])-start for row in command]
    controller_t = [row['wall_s']-start for row in controller]
    states = list(dict.fromkeys(row['mode'] for row in controller))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    path, speed, steer, state = axes.flat
    path.plot(x, y, color='#2869a6', label='P3D')
    for status, color in (('UNKNOWN', '#d98e04'), ('PARTIAL', '#ac6a01'), ('FULL', '#bb311b')):
        flagged = [i for i, row in enumerate(trajectory) if row['lane'] == status]
        if flagged:
            path.scatter([x[i] for i in flagged], [y[i] for i in flagged], s=8,
                         label=f'Lane {status.lower()}', color=color)
    path.set(xlabel='World x (m)', ylabel='World y (m)', title='Vehicle trajectory', aspect='equal')
    path.legend()
    speed.plot(times, [float(row['p3d_speed_mps']) for row in trajectory], label='P3D measured')
    speed.plot(command_t, [float(row['speed']) for row in command], label='Actuator command', alpha=.7)
    speed.set(ylabel='Speed (m/s)', title='Vehicle speed')
    speed.legend()
    steer.plot(command_t, [float(row['steering']) for row in command])
    steer.set(xlabel='Elapsed wall time (s)', ylabel='Steering command (rad)', title='Actuator steering')
    state.step(controller_t, [states.index(row['mode']) for row in controller], where='post')
    state.set(xlabel='Elapsed wall time (s)', title='Controller state')
    state.set_yticks(range(len(states)), states)
    if result.get('stop_trigger_wall_s') is not None:
        for axis in (speed, steer, state):
            axis.axvline(result['stop_trigger_wall_s']-start, color='#b64823', ls='--')
    fig.suptitle(f"{result['case_id']} · {result['arm']} · {result['outcome'].replace('_', ' ')}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot_trial(args.evidence, args.output)

"""Produce bench measurements and plots from recorded safety runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def summary(batch, output):
    results = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    trace_dir = batch / '06_0.8_lost'
    for folder in sorted(batch.glob('[0-9]*')):
        row = json.loads((folder / 'result.json').read_text())
        if row['classification'] == 'INVALID_SETUP':
            continue
        start = row['fault_wall_s']
        color = f'C{len(results) % 5}'
        group = 0 if row['speed_request_mps'] == .4 else 1
        plots = [(axes[group, 0], read_csv(folder / 'odometry.csv'), 'received_s',
                  'p3d_speed_mps'), (axes[group, 1], read_csv(folder / 'commands.csv'),
                                      'wall_s', 'speed')]
        for plot, raw, time, speed in plots:
            plot.plot([float(x[time]) - start for x in raw], [float(x[speed]) for x in raw],
                      label=row['fault'], color=color, alpha=.75)
        joints = read_csv(folder / 'joints.csv')
        steering_wheel = [float(x['position_rad']) for x in joints if x['joint'] == 'steering_joint']
        results.append({**row, 'steering_wheel_angle_range_rad': (
            [min(steering_wheel), max(steering_wheel)] if steering_wheel else None)})
    for group in range(2):
        for axis, description in zip(axes[group], ('Measured vehicle speed', 'Commanded speed')):
            axis.axvline(0, color='#666', ls='--')
            axis.set(title=f'{description} · {(.4, .8)[group]:.2f} m/s request',
                     xlim=(-.7, 3.), xlabel='Wall seconds from fault injection', ylabel='m/s')
            axis.grid(alpha=.25)
    axes[0, 0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output / 'stop_speed_traces.png', dpi=160)
    plt.close(fig)
    if trace_dir.is_dir():
        trace = read_csv(trace_dir / 'joints.csv')
        cmd = read_csv(trace_dir / 'commands.csv')
        odom = read_csv(trace_dir / 'odometry.csv')
        fault = json.loads((trace_dir / 'result.json').read_text())['fault_wall_s']
        synced = min(odom, key=lambda row: abs(float(row['received_s']) - fault))
        sim_origin = float(synced['sim_s'])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].plot([float(r['wall_s']) - fault for r in cmd], [float(r['steering']) for r in cmd])
        for joint in sorted({x['joint'] for x in trace}):
            items = [x for x in trace if x['joint'] == joint]
            axes[1].plot([float(x['sim_s']) - sim_origin for x in items],
                         [float(x['position_rad']) for x in items], label=joint)
        for axis, title, label in zip(axes, ('Steering request after LOST', 'Measured steering joint'),
                                      ('Wall seconds from fault injection', 'Sim seconds from nearest P3D sample')):
            axis.axvline(0, color='#666', ls='--')
            axis.set(title=title, xlabel=label, ylabel='rad', xlim=(-1.5, 2.2))
            axis.grid(alpha=.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output / 'stop_steering.png', dpi=160)
        plt.close(fig)
    fields = ('speed_request_mps', 'fault', 'classification', 'initial_velocity_mps', 'response_s',
              'stop_time_s', 'stopping_distance_m', 'lateral_displacement_m',
              'peak_sampled_deceleration_mps2', 'post_recovery_residual_m',
              'steering_wheel_angle_range_rad')
    with (output / 'stopping.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary(args.batch, args.output)


if __name__ == '__main__':
    main()

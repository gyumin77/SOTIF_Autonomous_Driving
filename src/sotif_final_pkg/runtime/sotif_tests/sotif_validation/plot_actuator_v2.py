"""Plot measured speed, lease response, and independent lane classification."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def csv_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    args = p.parse_args()
    root = args.evidence
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.5), sharex=True)
    source = root/'original_terminal_kill'
    original = json.loads((source/'result.json').read_text())
    base = csv_rows(source/'odometry.csv')
    t0 = original['fault_wall_s']
    cutoff = original['observation_time_s']
    ax[0,0].plot([float(row['received_s'])-t0 for row in base if float(row['received_s']) <= t0+cutoff],
                 [float(row['p3d_speed_mps']) for row in base if float(row['received_s']) <= t0+cutoff],
                 '--', label='Original after SIGKILL', color='#45404a')
    table = []
    for case in sorted((root/'guard_matrix').glob('*/evidence')):
        result = json.loads((case/'result.json').read_text())
        index = 0 if result['speed_request_mps'] == .4 else 1
        event = result['fault_wall_s']
        poses = csv_rows(case/'odometry.csv')
        ax[index,0].plot([float(r['received_s'])-event for r in poses],
                         [float(r['p3d_speed_mps']) for r in poses], label=result['fault'])
        status = [json.loads(line) for line in (case/'actuator_status.jsonl').read_text().splitlines()]
        ax[index,1].plot([s['monotonic_ns']/1e9-event for s in status],
                         [s['speed'] for s in status], label=result['fault'])
        table.append(result)
    for index in range(2):
        for col, title in enumerate(('P3D actual velocity', 'Guard output')):
            axis = ax[index,col]
            axis.axvline(0, color='#777', alpha=.55)
            if not col:
                axis.axhline(.05, color='#999', ls=':')
            axis.set(title=f'{title} · {(.4,.8)[index]:.2f} m/s request', ylabel='m/s', xlim=(-.5,3.3))
            axis.grid(alpha=.2)
    for axis in ax[-1]:
        axis.set_xlabel('Wall seconds from fault')
    ax[0,0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root/'stop_comparison.png', dpi=160)
    plt.close(fig)
    fields = ('speed_request_mps','fault','classification','initial_velocity_mps','latch_latency_s',
              'stop_time_s','stopping_distance_m','final_observed_speed_mps','max_lateral_m')
    with (root/'stopping_results.csv').open('x',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(table)
    trajectory = csv_rows(root/'dynamic_crossing_eval/wheel_samples_01.csv')
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    colors = {'IN_LANE':'#267a68','UNKNOWN':'#8a8a8a','PARTIAL':'#dd972b','FULL':'#bb3f54'}
    for a, region in zip(axes, ('selected_lane','whole_road')):
        for status,color in colors.items():
            subset = [row for row in trajectory if row[region+'_reference'] == status]
            if subset:
                a.scatter([float(r['chassis_x_m']) for r in subset],
                          [float(r['chassis_y_m']) for r in subset], s=9, label=status, color=color)
        a.set_title(region.replace('_',' ').title())
        a.set_xlabel('Chassis X (m)')
        a.set_ylabel('Chassis Y (m)')
        a.set_aspect('equal')
        a.grid(alpha=.2)
        a.legend()
    fig.tight_layout()
    fig.savefig(root/'dynamic_lane_trajectory.png',dpi=160)


if __name__ == '__main__':
    main()

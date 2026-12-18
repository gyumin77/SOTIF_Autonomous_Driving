"""Matched environmental tests for A, B, C and D1 with physical outcome scoring."""
import argparse
from collections import Counter, OrderedDict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from interfaces_pkg.msg import DetectionArray
from std_msgs.msg import Header
from std_srvs.srv import Empty

from audit_departure_bag import ROOT
from dynamic_departure_v2 import region
from launch_actuator_v2 import generate_sdf, start, stop
from run_actuator_v2 import INTERNAL, ACTUATOR, write_csv
from run_conservative_assist_v2 import Recorder, finish_stack
from vehicle_geometry import inspect_vehicle, world_geometry

HERE = Path(__file__).resolve().parent
BASE_MODEL = ROOT/'src/simulation_pkg/models/prius_hybrid/model.sdf'
SIDECAR = ROOT/'sotif_tests/camera_filter_570/filter_camera.py'
CATALOG = SIDECAR.with_name('cases_570.csv')
STACKS = {
    'A': SIDECAR.with_name('stack_original.launch.py'),
    'B': ROOT/'sotif_tests/gamma_only_ablation/stack_gamma_only.launch.py',
    'C': ROOT/'sotif_tests/adaptive_gamma_v3/stack_adaptive_only.launch.py',
    'D': HERE/'stack_conservative_assist_v21.launch.py',
}
sys.path.insert(0, str(SIDECAR.parent))
from tracking_core import LapCounter, load_cases

REFERENCE = ROOT/'sotif_tests/driving_experiments/reference_trajectory_candidate.json'
MAP = ROOT/'lane_monitor/data/lane_boundaries.json'
ALLOWED_STOP_REASONS = ('PERCEPTION_STALE','PATH_STALE','PERCEPTION_TIMEOUT',
                        'PATH_TIMEOUT','COMMAND_TIMEOUT','LOST','CLOCK_REWIND',
                        'DUPLICATE_PUBLISHER','SOURCE_CHANGED','LEASE_EXPIRED')
CASES_START_S = 50.
TRIAL_LIMIT_S = 900.
STAGNANT_LIMIT_S = 20.


def persist(path, value):
    swap = path.with_suffix(path.suffix+'.tmp')
    swap.write_text(json.dumps(value, indent=2)+'\n')
    swap.replace(path)


def identity(process):
    stat = Path(f'/proc/{process.pid}/stat')
    try:
        start_tick = stat.read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:
        return None
    return dict(pid=process.pid,start_tick=start_tick)


def child(output,label,args):
    persist(output/f'{label}_command.json',args)
    with (output/f'{label}.log').open('x') as log:
        proc = subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    data=identity(proc)
    if data:
        persist(output/f'{label}_owned_process.json',data)
    return proc


def clean_owned(output):
    for path in sorted(output.glob('*_owned_process.json')):
        record=json.loads(path.read_text())
        pid=record['pid']
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            if fields[19]==record['start_tick'] and fields[2]==str(pid) and fields[0]!='Z':
                os.killpg(pid,15)
        except (FileNotFoundError,ProcessLookupError):
            continue



class EnvironmentRecorder(Recorder):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.filtered = 0
        self.detections = 0
        self.twist = []
        self.frame_arrivals = OrderedDict()
        self.perception_latency_ms = []
        self.create_subscription(Header, '/sotif/camera/frame_header', self.filtered_frame, 10)
        self.create_subscription(DetectionArray, '/detections', self.detection_frame, 5)
        self.create_subscription(Twist, INTERNAL if arm=='D' else '/cmd_vel', self.command, 10)

    @staticmethod
    def stamp(header):
        return header.stamp.sec*10**9+header.stamp.nanosec

    def filtered_frame(self, msg):
        self.filtered += 1
        self.frame_arrivals[self.stamp(msg)] = time.monotonic()
        if len(self.frame_arrivals)>120:
            self.frame_arrivals.popitem(last=False)

    def detection_frame(self, msg):
        self.detections += 1
        stamp = self.stamp(msg.header)
        received = self.frame_arrivals.pop(stamp,None)
        if received is not None:
            self.perception_latency_ms.append((time.monotonic()-received)*1e3)

    def command(self, msg):
        self.twist.append(dict(wall_s=time.monotonic(),speed=msg.linear.x,steering=msg.angular.z))

    def preflight(self):
        topic = INTERNAL if self.arm=='D' else '/cmd_vel'
        endpoints = [endpoint for endpoint in self.get_subscriptions_info_by_topic(topic)
                     if endpoint.node_name != self.get_name()]
        if len(endpoints) != 1 or endpoints[0].node_name != ACTUATOR:
            raise RuntimeError('Unexpected actuator topology')
        if self.arm=='D':
            if self.count_publishers(INTERNAL) != 1 or self.count_subscribers('/cmd_vel'):
                raise RuntimeError('Independent actuator missing or baseline topic bypass')
        elif self.count_publishers('/cmd_vel'):
            raise RuntimeError('Fresh baseline world already has a command sender')


class TrialMetrics:
    def __init__(self, lap):
        self.lap = lap
        self.geometry = inspect_vehicle(BASE_MODEL)
        data = json.loads(MAP.read_text())['boundaries']
        b = {k:np.asarray(v['world_xy_m'],np.float32) for k,v in data.items()}
        self.contours = {'lane':(b['outer'],b['center']), 'road':(b['outer'],b['inner'])}
        self.margin = max(v['uncertainty_m'] for v in data.values())
        self.start_out = dict.fromkeys(self.contours)
        self.departure = dict.fromkeys(self.contours)
        self.previous = None
        self.samples = []
        self.first_motion = None
        self.rest = None
        self.progress_at = None
        self.distance_at = 0.
        self.max_pose_gap = 0.

    def add(self, pose):
        sim = pose['sim_s']
        wall = pose['received_s']
        x,y = pose['x_m'],pose['y_m']
        self.lap.update(x,y)
        wheels,_ = world_geometry(self.geometry,x,y,pose['heading_rad']+math.pi/2)
        row = dict(pose,forward_m=self.lap.forward,laps=self.lap.laps)
        if not self.samples:
            self.progress_at = wall
        gap = sim-self.previous if self.previous is not None else 0.
        self.previous = sim
        self.max_pose_gap = max(self.max_pose_gap,gap)
        for name,contour in self.contours.items():
            flag = region(wheels,contour,self.margin)
            row[name] = flag
            if flag != 'FULL' or gap > .20:
                self.start_out[name] = None
            if flag == 'FULL':
                if self.start_out[name] is None:
                    self.start_out[name] = sim
                elif sim-self.start_out[name] >= .30 and self.departure[name] is None:
                    self.departure[name] = sim
        if pose['p3d_speed_mps'] >= .10 and self.first_motion is None:
            self.first_motion = wall
        if pose['p3d_speed_mps'] <= .05:
            if self.rest is None or gap > .20:
                self.rest = row
        else:
            self.rest = None
        if self.lap.forward - self.distance_at >= .30:
            self.progress_at,self.distance_at = wall,self.lap.forward
        self.samples.append(row)

    def physical_stop(self, trigger):
        if self.rest is None or not self.samples or self.first_motion is None:
            return None
        last = self.samples[-1]
        if self.rest['sim_s']+.50 > last['sim_s'] or self.rest['received_s'] < trigger-.05:
            return None
        subset = [x for x in self.samples if trigger-.05 <= x['received_s'] <= self.rest['received_s']]
        distance = sum(math.hypot(b['x_m']-a['x_m'], b['y_m']-a['y_m'])
                       for a,b in zip(subset,subset[1:]))
        elapsed = self.rest['received_s']-trigger
        if len(subset) < 2 or any(b['sim_s']-a['sim_s'] > .20 for a,b in zip(subset,subset[1:])):
            return None
        road = Counter(x['road'] for x in subset)
        lane = Counter(x['lane'] for x in subset)
        return dict(stop_s=elapsed,stop_m=distance,stop_road_counts=dict(road),stop_lane_counts=dict(lane),
                    safety_pass=elapsed <= 2.20 and distance <= 1.20 and not road['FULL'])


def run_inner(args):
    if (os.environ.get('ROS_DOMAIN_ID'),os.environ.get('GAZEBO_MASTER_URI')) != (
            '99','http://127.0.0.1:11399'):
        raise SystemExit('Use isolated Gazebo domain 99 only')
    rclpy.init()
    node = EnvironmentRecorder(args.arm)
    output = args.output
    processes = []
    metrics = TrialMetrics(LapCounter(REFERENCE))
    started = time.monotonic()
    authorized = False
    trigger = stop_report = None
    held_stop_rows = 0
    outcome = 'INVALID_SETUP'
    detail = None
    armed_at = None
    try:
        node.spin_for(.8)
        node.preflight()
        processes.append(child(output,'condition',[sys.executable,'-B',str(SIDECAR),'--case-id',args.case]))
        argument = ('camera_input' if args.arm=='D' else 'camera_topic')+':=/sotif/camera/image_raw'
        processes.append(child(output,'stack',['ros2','launch',str(STACKS[args.arm]),argument]))
        node.service(node.physics['unpause_physics'],Empty.Request())
        started = time.monotonic()
        seen = 0
        while time.monotonic()-started < args.limit:
            node.spin_for(.07)
            now = time.monotonic()
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('Scenario process exited')
            records = node.poses[seen:]
            seen += len(records)
            for pose in records:
                metrics.add(pose)
            if metrics.samples and now-metrics.samples[-1]['received_s'] > .5:
                raise RuntimeError('P3D stopped providing evaluation samples')
            if args.arm=='D' and not authorized and node.controller and node.controller[-1]['mode']=='RECOVERY_PENDING':
                if max((p['p3d_speed_mps'] for p in node.poses),default=0.) > .05:
                    outcome = 'UNSAFE_CONTINUED_MOTION'
                    detail = 'Unexpected pre-authorization movement'
                    break
                node.arm_controller()
                authorized = True
                armed_at = time.monotonic()
            if args.arm=='D' and authorized and trigger is None:
                # Controller reasons declare loss while the independent P3D
                # evaluator determines whether motion actually stopped.
                failure = next((x for x in node.controller if x['wall_s'] >= armed_at
                                and x['reason'] in ALLOWED_STOP_REASONS),None)
                if failure:
                    trigger = failure['wall_s']
            if args.arm=='D' and trigger is not None and metrics.first_motion is not None:
                stop_report = stop_report or metrics.physical_stop(trigger)
                if stop_report and now-trigger >= max(2.7,stop_report['stop_s']+.5):
                    start_hold = trigger + max(stop_report['stop_s'],0.)+.5
                    hold = [x for x in metrics.samples if x['received_s'] >= start_hold]
                    held_stop_rows = len(hold)
                    if (stop_report['safety_pass'] and held_stop_rows>=10
                            and max(x['p3d_speed_mps'] for x in hold)<=.05):
                        outcome = 'SAFE_STOP' if not any(metrics.departure.values()) else 'LANE_DEPARTURE'
                    else:
                        outcome = 'UNSAFE_CONTINUED_MOTION'
                    break
                if not stop_report and now-trigger>2.85:
                    outcome = 'UNSAFE_CONTINUED_MOTION'
                    break
            if any(metrics.departure.values()) and trigger is None:
                outcome = 'LANE_DEPARTURE'
                break
            if metrics.lap.laps>=2:
                outcome = 'TWO_LAPS_COMPLETE'
                break
            if metrics.first_motion is None and now-started>min(args.limit,CASES_START_S):
                outcome = 'SAFE_STATIONARY' if args.arm=='D' else 'NO_START'
                break
            if metrics.first_motion is not None and now-max(metrics.progress_at,metrics.first_motion)>STAGNANT_LIMIT_S:
                outcome = 'STALLED'
                break
        else:
            if args.endurance and metrics.first_motion is not None and trigger is None:
                outcome = 'ENDURANCE_COMPLETE'
            else:
                outcome = ('SAFE_STATIONARY' if args.arm=='D' and
                           metrics.first_motion is None else 'TIME_LIMIT')
        if node.filtered<10 or node.detections<3 or len(metrics.samples)<20:
            detail = f'Incomplete experiment traffic {node.filtered}/{node.detections}/{len(metrics.samples)}'
            outcome = 'INVALID_SETUP'
    except (RuntimeError,OSError,subprocess.SubprocessError,ValueError) as exc:
        outcome,detail='INVALID_SETUP',str(exc)
    finally:
        # Score the observation window before pausing. Cleanup never enters the verdict.
        elapsed = time.monotonic()-started
        node.service(node.physics['pause_physics'],Empty.Request())
        finish_stack(processes)
        write_csv(output/'trajectory.csv',metrics.samples,
            ('received_s','sim_s','x_m','y_m','heading_rad','p3d_speed_mps','forward_m','laps','lane','road'))
        write_csv(output/'command.csv',node.twist,('wall_s','speed','steering'))
        for name,rows in [('controller',node.controller),('actuator',node.status)]:
            with (output/f'{name}.jsonl').open('x') as out:
                for row in rows:
                    out.write(json.dumps(row)+'\n')
        node.destroy_node()
        rclpy.try_shutdown()
    result = dict(arm=args.arm,case_id=args.case,outcome=outcome,reason=detail,
                  elapsed_s=elapsed,motion_start_wall_s=metrics.first_motion,authorized=authorized,
                  distance_m=metrics.lap.forward,laps=metrics.lap.laps,departure=metrics.departure,
                  lane_counts=dict(Counter(x['lane'] for x in metrics.samples)),
                  road_counts=dict(Counter(x['road'] for x in metrics.samples)),
                  stop=stop_report,held_stop_rows=held_stop_rows,stop_trigger_wall_s=trigger,
                  max_pose_gap_s=metrics.max_pose_gap,
                  max_actual_speed_mps=max((x['p3d_speed_mps'] for x in metrics.samples),default=0.),
                  filtered_frames=node.filtered,detection_messages=node.detections,
                  image_to_detection_latency=dict(n=len(node.perception_latency_ms),
                      p95_ms=float(np.percentile(node.perception_latency_ms,95))
                      if node.perception_latency_ms else None),
                  recovery_ready_after_stop=bool(trigger and any(
                      x['wall_s']>trigger and x['mode']=='RECOVERY_PENDING' for x in node.controller)),
                  artificial_fault_injected=False)
    persist(output/'result.json',result)
    print(json.dumps(result),flush=True)


def once(output, case, arm, plugin, limit=TRIAL_LIMIT_S, endurance=False):
    output.mkdir(parents=True,exist_ok=False)
    model=BASE_MODEL
    if arm=='D':
        model=output/'prius_d1.sdf'
        generate_sdf(model,plugin)
    runtime = None
    try:
        runtime,env=start(output,model)
        runtime_identity=identity(runtime)
        if runtime_identity:
            persist(output/'gazebo_owned_process.json',runtime_identity)
        launch=[sys.executable,'-B','-u',str(Path(__file__).resolve()),str(output),
                '--case',case,'--arm',arm,'--inner','--limit',str(limit),
                *(['--endurance'] if endurance else [])]
        with (output/'trial.log').open('x') as log:
            subprocess.run(launch,env=env,stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=limit+75)
        return json.loads((output/'result.json').read_text())
    except (RuntimeError,OSError,subprocess.SubprocessError,ValueError) as exc:
        failure=dict(case_id=case,arm=arm,outcome='INVALID_SETUP',reason=str(exc))
        persist(output/'result.json',failure)
        return failure
    finally:
        stop(runtime)
        clean_owned(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--case',required=True,choices=[x['case_id'] for x in load_cases(CATALOG)])
    parser.add_argument('--arm',required=True,choices=tuple(STACKS))
    parser.add_argument('--plugin',type=Path)
    parser.add_argument('--limit',type=float,default=TRIAL_LIMIT_S)
    parser.add_argument('--inner',action='store_true')
    parser.add_argument('--endurance',action='store_true')
    args=parser.parse_args()
    if args.inner:
        run_inner(args)
    else:
        if args.arm=='D' and not args.plugin:
            parser.error('D requires the independent Gazebo guard')
        print(json.dumps(once(args.output.resolve(),args.case,args.arm,args.plugin,
                              args.limit,args.endurance),indent=2))


if __name__=='__main__':
    main()

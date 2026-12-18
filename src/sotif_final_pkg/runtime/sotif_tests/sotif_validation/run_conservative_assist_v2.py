"""Operate and evaluate the isolated conservative NORMAL-to-stop candidate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from conservative_assist_v2 import ARM, FAULT, IMAGE, STATE
from launch_actuator_v2 import generate_sdf, start, stop
from run_actuator_v2 import (Empty, Measurements, ROOT, assess, garage, save_json,
                             terminate, write_csv)

HERE = Path(__file__).resolve().parent
SCENARIOS = ('nominal', 'perception', 'path', 'command', 'sender', 'short', 'curve', 'recovery')


class Recorder(Measurements):
    def __init__(self):
        super().__init__()
        self.controller = []
        self.create_subscription(String, STATE, self.on_state, 10)
        self.inject = self.create_publisher(String, FAULT, 5)
        self.armer = self.create_client(Trigger, ARM)

    def on_state(self, msg):
        self.controller.append(json.loads(msg.data))

    def arm_controller(self):
        reply = self.service(self.armer, Trigger.Request())
        if not reply.success:
            raise RuntimeError(reply.message)


def child(path, name, command):
    save_json(path/f'{name}_command.json', command)
    with (path/f'{name}.log').open('x') as stream:
        return subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)


def finish_stack(processes):
    for proc in reversed(processes):
        stop(proc)


def evaluate_nominal(node, since):
    recent = [x for x in node.poses if x['received_s'] >= since]
    states = [x for x in node.controller if x['wall_s'] >= since]
    intervals = [b['wall_s'] - a['wall_s'] for a, b in zip(states, states[1:])
                 if a['mode'] == b['mode'] == 'NORMAL' and a['speed'] > .30 and b['speed'] > .30
                 and 0 < b['wall_s'] - a['wall_s'] <= .075]
    pre_fault_stop = any(a['mode'] == 'STOPPING' for a in states)
    if not recent:
        raise RuntimeError('Missing actual odometry')
    moving = sum(x['p3d_speed_mps'] >= .26 for x in recent)
    elapsed = sum(intervals)
    return dict(classification='PASS' if elapsed >= 2. and moving >= 40 and not pre_fault_stop else 'FAIL',
                normal_coverage_s=elapsed, moving_pose_samples=moving, pre_fault_stop=pre_fault_stop,
                peak_speed_mps=max(x['p3d_speed_mps'] for x in recent),
                driving_laps=0, observation_samples=len(recent))


def run(args):
    rclpy.init()
    node = Recorder()
    processes = []
    native = media = None
    path = args.output
    try:
        garage(node, True)
        if args.scenario == 'curve':
            node.service(node.physics['pause_physics'], Empty.Request())
            subprocess.run(['gz','model','-m','ego_vehicle','-x','15.72368','-y','-15.63643',
                            '-z','.011641','-Y','2.56694'], check=True, timeout=6., capture_output=True)
            node.service(node.physics['unpause_physics'], Empty.Request())
            node.poses.clear()
        input_topic = '/camera/image_raw'
        if args.condition == 'CASE_6003':
            sidecar = ROOT/'sotif_tests/camera_filter_570/filter_camera.py'
            processes.append(child(path, 'filter', [sys.executable, '-B', str(sidecar),
                                                    '--case-id', args.condition]))
            input_topic = '/sotif/camera/image_raw'
        adaptive = ROOT/'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py'
        processes.append(child(path, 'camera', [sys.executable, '-B', str(adaptive),
                                                '--input', input_topic, '--output', IMAGE]))
        yolo = ([sys.executable, '-B', str(HERE/'yolo_receipt_v21.py')] if args.receipt else
                ['ros2','run','camera_perception_pkg','yolov8_node'])
        processes.append(child(path, 'yolo', [
            *yolo, '--ros-args', '-p', f'model:={ROOT/"best.pt"}', '-p','device:=cpu',
            '-r',f'camera/image_raw:={IMAGE}']))
        controller = 'conservative_assist_v21.py' if args.receipt else 'conservative_assist_v2.py'
        command = [sys.executable, '-B', '-u', str(HERE/controller)]
        sender = child(path, 'controller', command)
        processes.append(sender)
        node.wait_until(lambda: bool(node.controller) and node.controller[-1]['mode']=='RECOVERY_PENDING',
                        'No qualified YOLO or recovery-ready controller', timeout=28.)
        prearm_max = max(x['p3d_speed_mps'] for x in node.poses)
        if prearm_max > .05:
            raise RuntimeError(f'Vehicle moved before explicit arm: {prearm_max}')
        media = (path/'native_poses.csv').open('x')
        native = subprocess.Popen([str(args.native), '720'], stdout=media)
        start_time = time.monotonic()
        node.arm_controller()
        node.spin_for(4.1)
        nominal = evaluate_nominal(node, start_time)
        if args.scenario == 'nominal' or nominal['classification'] != 'PASS':
            result = dict(**nominal, prearm_peak_speed_mps=prearm_max, scenario=args.scenario)
        else:
            event = time.monotonic()
            if args.scenario == 'sender':
                sender.kill()
                sender.wait(timeout=4.)
            else:
                node.inject.publish(String(data='perception' if args.scenario in ('short', 'curve', 'recovery') else args.scenario))
            if args.scenario == 'short':
                node.spin_for(.10)
                node.inject.publish(String(data='none'))
                node.spin_for(2.90)
                following = [x for x in node.controller if x['wall_s'] >= event]
                result = dict(classification='PASS' if following and all(
                    x['mode'] in ('NORMAL','DEGRADED') for x in following) else 'FAIL',
                    scenario=args.scenario, fault_wall_s=event, baseline_nominal=nominal,
                    stop_policy_activated=any(x['mode'] == 'STOPPING' for x in following),
                    mechanism='normal observation lease only')
            else:
                node.spin_for(3.12)
                restart = time.monotonic()
                if args.scenario == 'sender':
                    processes.append(child(path, 'controller_restart', command))
                    node.wait_until(lambda: bool(node.controller) and node.controller[-1]['wall_s'] > restart,
                                    'Replacement controller did not publish state')
                else:
                    node.inject.publish(String(data='none'))
                node.spin_for(1.60)
                proof = assess(node.poses, event, .4, node.status, False, restart)
                reaction = next((x['wall_s'] - event for x in node.controller
                                 if x['wall_s'] >= event and x['mode'] in ('STOPPING', 'STOPPED')
                                 and x['wall_s'] < restart), None)
                if args.scenario == 'sender':
                    reaction = proof.get('latch_latency_s')
                if proof['classification'] == 'PASS' and (reaction is None or reaction > .35):
                    proof['classification'] = 'FAIL'
                result = dict(**proof, scenario=args.scenario, supervisor_response_s=reaction,
                              baseline_nominal=nominal, prearm_peak_speed_mps=prearm_max)
        if args.scenario == 'recovery' and result['classification'] == 'PASS':
            node.wait_until(lambda: node.controller[-1]['mode'] == 'RECOVERY_PENDING',
                            'No fresh perception for explicit re-arm', timeout=3.0)
            arm_at = time.monotonic()
            node.arm_controller()
            node.spin_for(2.4)
            recovered = [x for x in node.poses if x['received_s'] >= arm_at]
            moving = max((x['p3d_speed_mps'] for x in recovered), default=0.)
            result['explicit_recovery_wall_s'] = arm_at
            result['recovered_actual_speed_mps'] = moving
            if not .26 <= moving <= .48:
                result['classification'] = 'FAIL'
        result['condition'] = args.condition
        result['frame_receipt'] = args.receipt
        save_json(path/'result.json', result)
        print(json.dumps(result), flush=True)
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
        save_json(path/'result.json', dict(classification='INVALID_SETUP', scenario=args.scenario,
                                          reason=str(exc)))
    finally:
        finish_stack(processes)
        node.spin_for(1.0)
        node.service(node.physics['pause_physics'], Empty.Request())
        terminate(native)
        if media:
            media.close()
        write_csv(path/'odometry.csv', node.poses, (
            'received_s','sim_s','x_m','y_m','heading_rad','p3d_speed_mps'))
        for file, rows in [('controller.jsonl',node.controller),('actuator_status.jsonl',node.status)]:
            with (path/file).open('x') as stream:
                for row in rows:
                    stream.write(json.dumps(row)+'\n')
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--plugin', required=True, type=Path)
    p.add_argument('--native', required=True, type=Path)
    p.add_argument('--scenarios', choices=SCENARIOS, nargs='+', default=SCENARIOS)
    p.add_argument('--condition', choices=('nominal','CASE_6003'), default='nominal')
    p.add_argument('--receipt', action='store_true')
    p.add_argument('--child', action='store_true')
    p.add_argument('--scenario', choices=SCENARIOS)
    args = p.parse_args()
    if args.child:
        run(args)
        return
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    model = out/'prius_guarded_v2.sdf'
    generate_sdf(model, args.plugin)
    with (out/'trials.jsonl').open('x', buffering=1) as journal:
        for index, scenario in enumerate(args.scenarios, 1):
            case = out/(scenario if args.scenarios.count(scenario) == 1 else f'{index:02d}_{scenario}')
            case.mkdir()
            runtime = None
            try:
                runtime, env = start(case,model)
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(case),
                                '--plugin',str(args.plugin),'--native',str(args.native),
                                '--scenario',scenario,'--condition',args.condition,'--child',
                                *(['--receipt'] if args.receipt else [])], env=env, timeout=65.,check=True)
                rec = json.loads((case/'result.json').read_text())
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                rec = dict(classification='INVALID_SETUP', scenario=scenario, reason=str(exc))
            finally:
                stop(runtime)
            journal.write(json.dumps(rec)+'\n')
            print(json.dumps(rec),flush=True)


if __name__ == '__main__':
    main()

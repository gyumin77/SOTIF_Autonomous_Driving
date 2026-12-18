#!/usr/bin/env python3
"""Gazebo-only experimental stack for original three-lap runner. No simulator spawn/reset or online odometry."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from collections import OrderedDict

ROOT = next((p for p in Path(__file__).resolve().parents
             if (p / "sotif_tests").is_dir()), Path.home()/"AI_driving")
HERE = Path(__file__).resolve().parent
VALIDATION = ROOT / "sotif_tests/sotif_validation"
R7_EXISTING = VALIDATION / "d2_r7"
sys.path.append(str(R7_EXISTING))
CAM = '/sotif/adaptive_gamma/enhanced_image_raw'
REQ = '/sotif/r7_manual/command_requested'
AGE = 0.28
LEASE = 0.18
IMAGE_AGE = 0.10
# These are the uploaded original motor and sender settings, not D2 low-speed settings.
# Verified against r7_original_logic.py inside the controller.
NORMAL_SPEED = 225.0 / 255.0 * 5.0
R7_SPEED = NORMAL_SPEED
MAX_STEER = 0.6458
RUN = True


def stop(signum, frame):
    global RUN
    RUN = False


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def set_stamp(msg, ns):
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(ns), 10**9)


def check_env():
    if (os.getenv('ROS_DOMAIN_ID'), os.getenv('GAZEBO_MASTER_URI')) != ('96', 'http://127.0.0.1:11396'):
        raise RuntimeError('Requires manual Gazebo domain 96 / port 11396')
    with socket.create_connection(('127.0.0.1', 11396), timeout=2):
        pass


def ros_init():
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    return rclpy


def run_guard(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist, TwistStamped
    from rosgraph_msgs.msg import Clock

    class Guard(Node):
        def __init__(self):
            super().__init__('r7_manual_guard')
            self.pub = self.create_publisher(Twist, '/cmd_vel', 1)
            self.create_subscription(TwistStamped, REQ, self.request, 1)
            self.create_subscription(Clock, '/clock', self.clock_cb, qos_profile_sensor_data)
            self.req = None
            self.clock_ns = None
            self.clock_wall = -math.inf
            self.fault = False
            self.last_output = None
            self.last_valid_drive = None

        def clock_cb(self, msg):
            ns = msg.clock.sec * 10**9 + msg.clock.nanosec
            if self.clock_ns is not None and ns < self.clock_ns:
                self.req = None
                self.fault = True
            self.clock_ns = ns
            self.clock_wall = time.monotonic()

        def request(self, msg):
            self.req = (msg, time.monotonic())

        def tick(self):
            now = time.monotonic()
            out = Twist()
            output_source = None
            if self.count_publishers('/cmd_vel') > 1 or self.count_publishers(REQ) > 1:
                if not self.fault:
                    print('GUARD: conflicting publisher; latched stop', flush=True)
                self.fault = True
            if (not self.fault and self.req is not None and self.clock_ns is not None
                    and now - self.clock_wall <= LEASE
                    and self.count_publishers(REQ) == 1
                    and self.count_subscribers('/cmd_vel') > 0):
                msg, received = self.req
                speed = float(msg.twist.linear.x)
                steer = float(msg.twist.angular.z)
                age = (self.clock_ns - stamp(msg)) / 1e9
                mode = msg.header.frame_id
                limit = {'NORMAL': NORMAL_SPEED, 'R7_PREDICTED': R7_SPEED}.get(mode, 0.0)
                if (now - received <= LEASE and -0.12 <= age <= AGE
                        and math.isfinite(speed) and math.isfinite(steer)
                        and 0 < speed <= limit + 1e-9 and abs(steer) <= MAX_STEER + 1e-9):
                    out.linear.x = speed
                    out.angular.z = steer
                    self.last_valid_drive = (speed, steer)
                    output_source = mode
                elif (
                    self.last_valid_drive is not None
                    and now - received <= LEASE
                    and (
                        (mode == 'STOP' and speed == 0 and steer == 0)
                        or (
                            mode in ('NORMAL', 'R7_PREDICTED')
                            and age > AGE
                            and math.isfinite(speed)
                            and math.isfinite(steer)
                            and 0 < speed <= limit + 1e-9
                            and abs(steer) <= MAX_STEER + 1e-9
                        )
                    )
                ):
                    out.linear.x, out.angular.z = self.last_valid_drive
                    output_source = 'SIM_HOLD_LAST'
            self.pub.publish(out)
            state = (out.linear.x, out.angular.z, output_source)
            if state != self.last_output:
                print(json.dumps({'event':'GUARD_OUTPUT','wall_s':now,
                                  'speed':state[0],'steering':state[1],
                                  'source': output_source}),flush=True)
                self.last_output = state

    ros_init()
    node = Guard()
    try:
        while RUN and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            node.tick()
            time.sleep(0.005)
    finally:
        if rclpy.ok():
            for _ in range(25):
                node.pub.publish(Twist())
                time.sleep(0.04)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_controller(args):
    import cv2
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import TwistStamped
    from interfaces_pkg.msg import DetectionArray
    from rosgraph_msgs.msg import Clock
    import r7_shadow as r7
    import r7_core as core
    # Keep V6 motion estimation; shorten only the experimental control horizon.
    r7.HORIZON = int(AGE * 1e9)
    sys.path.insert(0, str(VALIDATION))
    from r7_original_logic import path_and_command, NORMAL_SPEED as original_speed
    from camera_perception_pkg.lib import camera_perception_func_lib as CPFL
    if abs(original_speed-NORMAL_SPEED)>1e-9:
        raise RuntimeError('Uploaded original speed mapping mismatch')
    cv2.setNumThreads(1)

    def original_targets(msg):
        # Same BEV, crop, Hough gradient and target computation as uploaded lane extractor.
        # Use its installed CPFL implementation, not the older typo-containing source copy.
        valid_masks = [d for d in msg.detections if d.class_name == 'lane2' and len(d.mask.data)>=3]
        if not valid_masks:
            return None
        from interfaces_pkg.msg import DetectionArray
        only = DetectionArray()
        only.header = msg.header
        only.detections = valid_masks
        edge = CPFL.draw_edges(only, cls_name='lane2', color=255)
        if edge.shape != (480,640):
            return None
        bird = CPFL.bird_convert(edge, srcmat=[[238,260],[415,260],[575,475],[92,475]],
                                dstmat=[[192,0],[448,0],[448,480],[192,480]])
        roi = cv2.convertScaleAbs(CPFL.roi_rectangle_below(bird,cutting_idx=300))
        gradient = float(CPFL.dominant_gradient(roi,theta_limit=70))
        centers = [round(CPFL.get_lane_center(roi,detection_height=y,detection_thickness=10,
                                             road_gradient=gradient,lane_width=300)) for y in (20,80,140)]
        if not all(0<=x<640 for x in centers):
            return None
        return centers

    class Controller(Node):
        def __init__(self, log):
            super().__init__('r7_manual_controller')
            self.log = log
            self.bridge = CvBridge()
            self.frames = OrderedDict()
            self.pending = OrderedDict()
            self.last_detection = -1
            self.anchor = None
            self.normal = None
            self.track = None
            self.pred = None
            self.failed = True
            self.clock_ns = None
            self.clock_wall = -math.inf
            self.first_normal = None
            self.injected = False
            self.inject_until = None
            self.last_mode = None
            self.pub = self.create_publisher(TwistStamped, REQ, 1)
            self.create_subscription(Image, CAM, self.image, qos_profile_sensor_data)
            self.create_subscription(DetectionArray, '/detections', self.detection, 5)
            self.create_subscription(Clock, '/clock', self.clock_cb, qos_profile_sensor_data)

        def emit(self, event, **data):
            record = {'event': event, 'wall_s': time.monotonic(), **data}
            self.log.write(json.dumps(record, allow_nan=False) + '\n')
            self.log.flush()
            if event in ('MODE', 'ANCHOR', 'REJECT', 'BLACKOUT_BEGIN', 'BLACKOUT_END', 'CLOCK_RESET'):
                print('[R7]', json.dumps(record), flush=True)

        def reset(self):
            self.frames.clear()
            self.pending.clear()
            self.anchor = self.normal = self.track = self.pred = None
            self.failed = True
            self.last_detection = -1

        def clock_cb(self, msg):
            ns = msg.clock.sec * 10**9 + msg.clock.nanosec
            if self.clock_ns is not None and ns < self.clock_ns:
                self.reset()
                self.emit('CLOCK_RESET')
            self.clock_ns = ns
            self.clock_wall = time.monotonic()

        def advance(self, ns, gray):
            if self.track is None or not self.track.active:
                self.pred = None
                return
            result = self.track.step(ns, gray)
            if result is None:
                return
            if result['event'] == 'PREDICTION':
                result['steering'] = path_and_command(result['targets'])[1]
                if not math.isfinite(result['steering']):
                    self.pred = None
                    self.track.active = False
                    return
                self.pred = result
                self.emit('PREDICTION', **{k:v for k,v in result.items() if k != 'event'})
            else:
                self.pred = None
                self.emit('REJECT', **{k:v for k,v in result.items() if k != 'event'})

        def image(self, msg):
            ns = stamp(msg)
            if self.frames and ns <= next(reversed(self.frames)):
                return
            try:
                bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                if bgr.shape[:2] != (480, 640):
                    self.reset()
                    return
                gray = core.gray(cv2.warpPerspective(bgr, core.H, (640, 480)))
            except Exception as exc:
                self.reset()
                self.emit('REJECT', reason='IMAGE_ERROR', detail=str(exc))
                return
            self.frames[ns] = (gray, time.monotonic())
            while self.frames and (ns-next(iter(self.frames)) > 2_000_000_000 or len(self.frames) > 90):
                self.frames.popitem(last=False)
            self.advance(ns, gray)
            self.match()

        def blackout(self):
            now = time.monotonic()
            if (args.blackout_after is not None and self.first_normal is not None
                    and not self.injected and now-self.first_normal >= args.blackout_after):
                self.injected = True
                self.inject_until = now + args.blackout_duration
                self.failed = True
                self.pending.clear()
                self.emit('BLACKOUT_BEGIN', duration_s=args.blackout_duration)
            if self.inject_until is not None:
                if now < self.inject_until:
                    return True
                self.inject_until = None
                self.emit('BLACKOUT_END')
            return False

        def detection(self, msg):
            if self.blackout():
                return
            ns = stamp(msg)
            if ns <= self.last_detection:
                return
            self.pending[ns] = msg
            while len(self.pending) > 12:
                self.pending.popitem(last=False)
            self.match()

        def match(self):
            if not self.frames or self.blackout():
                return
            latest = next(reversed(self.frames))
            now = time.monotonic()
            for ns in sorted(list(self.pending)):
                if ns > latest:
                    continue
                msg = self.pending.pop(ns)
                if ns <= self.last_detection:
                    continue
                self.last_detection = ns
                frame = self.frames.get(ns)
                if frame is None or latest-ns > AGE*1e9 or now-frame[1] > AGE:
                    self.failed = True
                    continue
                try:
                    path = core.lane_path(msg)
                    # R7 lower support is only a validity check; original CPFL determines normal centers.
                    supported = None if path is None else core.targets(path[path[:,1] >= 300])
                    normal = original_targets(msg) if supported is not None else None
                    if normal is None:
                        self.failed = True
                        self.emit('DETECTION_INVALID', stamp=ns)
                        continue
                    speed, steer, slope = path_and_command(normal)
                    if not math.isfinite(steer) or abs(steer) > MAX_STEER + 1e-9:
                        self.failed = True
                        continue
                    self.anchor = ns
                    self.normal = steer
                    self.failed = False
                    self.pred = None
                    self.track = None
                    if core.anchor_support(path):
                        self.track = r7.Track(ns, path, frame[0])
                        for s,(gray,_) in self.frames.items():
                            if s > ns:
                                self.advance(s, gray)
                                if not self.track.active:
                                    break
                    self.emit('ANCHOR', stamp=ns, points=len(path),
                              upper=int(np.sum(path[:,1] < 300)), track_ready=self.track is not None,
                              normal_centers=normal, normal_steer=steer, normal_speed=speed)
                except Exception as exc:
                    self.failed = True
                    self.track = self.pred = None
                    self.emit('REJECT', reason='DETECTION_ERROR', detail=str(exc))

        def tick(self):
            blocked = self.blackout()
            now = time.monotonic()
            mode, steer, speed = 'STOP', 0.0, 0.0
            age = None
            upper = False
            if self.anchor is not None and self.anchor in self.frames and self.frames and self.clock_ns is not None:
                latest = next(reversed(self.frames))
                age = (self.clock_ns-self.anchor)/1e9
                fresh = (-0.12 <= age <= AGE
                         and now-self.frames[self.anchor][1] <= AGE
                         and now-self.frames[latest][1] <= IMAGE_AGE
                         and now-self.clock_wall <= LEASE
                         and 0 <= latest-self.anchor <= AGE*1e9)
                if fresh:
                    missing = blocked or self.failed or (args.r7_control and age > LEASE and self.pred is not None)
                    if not missing and self.normal is not None:
                        mode, steer, speed = 'NORMAL', self.normal, NORMAL_SPEED
                    elif (args.r7_control and self.pred is not None and self.track is not None and self.track.active
                          and self.pred['anchor'] == self.anchor and self.pred['stamp'] == latest):
                        mode, steer, speed = 'R7_PREDICTED', self.pred['steering'], R7_SPEED
                        upper = self.pred['upper_used']
            if mode == 'NORMAL' and self.first_normal is None:
                self.first_normal = now
            if mode != self.last_mode:
                self.emit('MODE', mode=mode, anchor=self.anchor, age_s=age, upper=upper)
                self.last_mode = mode
            msg = TwistStamped()
            msg.header.frame_id = mode
            if self.anchor is not None:
                set_stamp(msg, self.anchor)  # never refresh the YOLO source stamp
            msg.twist.linear.x = float(speed)
            msg.twist.angular.z = float(steer)
            self.pub.publish(msg)
            self.emit('COMMAND_REQUEST', mode=mode, anchor=self.anchor, age_s=age,
                      speed=speed, steering=steer, upper=upper)

    ros_init()
    with Path(args.log).open('x', buffering=1) as log:
        node = Controller(log)
        try:
            next_tick = 0.0
            while RUN and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.01)
                if time.monotonic() >= next_tick:
                    node.tick()
                    next_tick = time.monotonic()+0.033
        finally:
            if rclpy.ok():
                node.pub.publish(TwistStamped())
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def preflight(external_filter=False):
    import rclpy
    ros_init()
    node = rclpy.create_node('r7_manual_preflight')
    try:
        until = time.monotonic()+4
        while RUN and time.monotonic()<until:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not RUN:
            raise RuntimeError('Cancelled')
        for topic in ('/cmd_vel', REQ, CAM, '/detections') + (() if external_filter else ('/sotif/camera/image_raw',)):
            if node.count_publishers(topic):
                raise RuntimeError('Existing publisher on '+topic+'; stop previous autonomy first')
        if not node.count_publishers('/camera/image_raw') or not node.count_subscribers('/cmd_vel'):
            raise RuntimeError('Front camera or stock Prius /cmd_vel subscriber missing')
        if not node.count_publishers('/clock'):
            raise RuntimeError('Simulation clock missing')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def emergency_zero():
    # Do not contend with a different running vehicle controller.
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist
    node = None
    try:
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node('r7_manual_shutdown_zero')
        until = time.monotonic()+2.0
        while time.monotonic()<until:
            rclpy.spin_once(node,timeout_sec=0.1)
        if node.count_publishers('/cmd_vel'):
            print('WARNING: Other /cmd_vel publisher exists; no conflicting zero sent.',flush=True)
            return
        pub = node.create_publisher(Twist,'/cmd_vel',1)
        until = time.monotonic()+1.0
        while time.monotonic()<until:
            if node.count_publishers('/cmd_vel')>1:
                print('WARNING: Conflicting publisher detected during shutdown.',flush=True)
                break
            pub.publish(Twist())
            time.sleep(0.04)
    except Exception as exc:
        print('WARNING: Emergency zero not confirmed:',exc,flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def load_cases():
    import csv
    p = ROOT/'sotif_tests/camera_filter_570/cases_570.csv'
    with p.open(newline='',encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'case_id' not in rows[0]:
        raise RuntimeError('Missing case_id column in existing catalog')
    if len({r['case_id'] for r in rows})!=len(rows):
        raise RuntimeError('Duplicate case IDs in catalog')
    return rows


def select_yolo(requested):
    override = os.getenv('R7_YOLO_PYTHON')
    candidates = [Path(override).expanduser()] if override else [Path(sys.executable)]
    if not override:
        # Reuse existing environments; never install packages or modify a venv.
        for parent in (ROOT, ROOT/'sotif_tests/manual_driving', Path.home()/'venvs', Path.home()/'.venvs', Path.home()):
            for pattern in ('.venv*/bin/python','venv*/bin/python','*cuda*/bin/python','*yolo*/bin/python'):
                candidates.extend(sorted(parent.glob(pattern)))
    cpu = None
    seen = set()
    for candidate in candidates:
        # Do not resolve symlinks: virtualenv interpreter path matters.
        name = str(candidate.absolute())
        if name in seen or not candidate.is_file():
            continue
        seen.add(name)
        try:
            proc = subprocess.run([name,'-c',
                'import torch,rclpy,cv_bridge,ultralytics; from interfaces_pkg.msg import DetectionArray; print("R7_CUDA="+str(torch.cuda.is_available()))'],
                capture_output=True,text=True,timeout=20)
        except (OSError,subprocess.TimeoutExpired):
            continue
        if proc.returncode or 'R7_CUDA=' not in proc.stdout:
            continue
        if cpu is None: cpu = name
        if requested=='cpu': return name,'cpu'
        if 'R7_CUDA=True' in proc.stdout: return name,'cuda:0'
    if requested=='cuda:0':
        raise RuntimeError('CUDA not available. Set R7_YOLO_PYTHON to existing verified CUDA interpreter.')
    if cpu is None:
        raise RuntimeError('No ROS2/YOLO-compatible Python interpreter found')
    print('WARNING: CPU inference selected; original speed unchanged, watchdog may stop if inference is late.',flush=True)
    return cpu,'cpu'


def run_suite(args):
    import fcntl
    from datetime import datetime
    lock = Path('/tmp/ai_driving_r7_manual_96.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    preflight(args.external_filter)
    out = Path(args.output_dir).resolve() if args.output_dir else ROOT/'validation_results/sotif_d2_r7_manual'/('original_'+args.case_id+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('Logs:',out,flush=True)
    (out/'settings.json').write_text(json.dumps({'case_id':args.case_id,'threshold':args.threshold,'speed_mps':NORMAL_SPEED,'r7_control':args.r7_control,'source_horizon_s':AGE,'command_lease_s':LEASE},indent=2))
    filt = ROOT/'sotif_tests/camera_filter_570/filter_camera.py'
    adaptive = ROOT/'sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py'
    yolo = HERE/'r7_original_yolo_runner.py'
    model = Path(args.model).resolve()
    for path in (adaptive, yolo, model, R7_EXISTING/'r7_core.py', R7_EXISTING/'r7_shadow.py') + (() if args.external_filter or args.case_id == 'RAW' else (filt,)):
        if not path.is_file():
            raise RuntimeError('Missing '+str(path))
    py = sys.executable
    ypy, device = select_yolo(args.device)
    print('YOLO interpreter:',ypy,'device:',device,flush=True)
    settings = json.loads((out/'settings.json').read_text())
    settings.update(yolo_python=ypy,device=device)
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    if not RUN:
        raise RuntimeError('Cancelled before launching')
    env = os.environ.copy()
    children = []
    def launch(name, command):
        with (out/(name+'.log')).open('x') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        children.append((name,process))
        print('Started',name,process.pid,flush=True)
        return process
    def terminate(process):
        if process.poll() is not None:
            return
        for sig,timeout in ((signal.SIGINT,4),(signal.SIGTERM,2),(signal.SIGKILL,2)):
            try:
                os.killpg(process.pid,sig)
                process.wait(timeout=timeout)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue
    guard = None
    try:
        guard = launch('guard',[py,'-u',str(Path(__file__).resolve()),'--role','guard'])
        input_topic = args.camera_input if args.external_filter else '/camera/image_raw'
        if not args.external_filter and args.case_id != 'RAW':
            launch('filter',[py,'-u',str(filt),'--case-id',args.case_id])
            input_topic = '/sotif/camera/image_raw'
        launch('adaptive',[py,'-u',str(adaptive),'--input',input_topic,'--output',CAM])
        launch('yolo',[ypy,'-B','-u',str(yolo),'--ros-args','-p',f'model:={model}',
                       '-p',f'device:={device}','-p','image_reliability:=2','-p',f'threshold:={args.threshold}', '-r',f'camera/image_raw:={CAM}'])
        cmd = [py,'-u',str(Path(__file__).resolve()),'--role','controller','--log',str(out/'r7.jsonl')]
        if args.r7_control:
            cmd += ['--r7-control']
        if args.blackout_after is not None:
            cmd += ['--blackout-after',str(args.blackout_after),'--blackout-duration',str(args.blackout_duration)]
        launch('controller',cmd)
        print('Press Ctrl+C once to stop. Gazebo is not managed by this launcher.',flush=True)
        print(f'Original speed {NORMAL_SPEED:.3f} m/s; R7 mode: {"EXPERIMENTAL CONTROL" if args.r7_control else "SHADOW"}; source horizon 0.28 s.',flush=True)
        started = time.monotonic()
        ready = False
        offset = 0
        while RUN:
            for name,process in children:
                if process.poll() is not None:
                    raise RuntimeError(f'{name} exited ({process.returncode}); see {out/name}.log')
            status = out/'r7.jsonl'
            if status.is_file():
                with status.open() as f:
                    f.seek(offset)
                    while True:
                        line = f.readline()
                        if not line or not line.endswith('\n'):
                            break
                        offset = f.tell()
                        record = json.loads(line)
                        if record.get('event')=='MODE':
                            print('[R7 MODE]',record.get('mode'),'age:',record.get('age_s'),
                                  'upper:',record.get('upper'),flush=True)
                            ready |= record.get('mode')=='NORMAL'
                        elif record.get('event') in ('BLACKOUT_BEGIN','BLACKOUT_END'):
                            print('[R7]',record,flush=True)
            if not ready and time.monotonic()-started>60:
                raise RuntimeError('No valid original lane command in 60 s; inspect filter/adaptive/yolo/controller logs')
            time.sleep(0.1)
    finally:
        # Stop command producer first; independent guard remains to expire and zero.
        for name,process in reversed(children):
            if name != 'guard':
                terminate(process)
        if guard is not None:
            if guard.poll() is not None:
                print('Guard exited unexpectedly. Attempting supervised zero command.',flush=True)
                emergency_zero()
            else:
                time.sleep(0.5)
                terminate(guard)
                # Also verify DDS has released the guard publisher before final zero.
                emergency_zero()
        lock.close()
        print('Autonomy children stopped; Gazebo left intact. Verify vehicle is stationary.',flush=True)
        print('Logs:',out,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-id',default='CASE_1996')
    p.add_argument('--external-filter',action='store_true')
    p.add_argument('--camera-input',default='/sotif/camera/image_raw')
    p.add_argument('--output-dir')
    p.add_argument('--model',default=str(ROOT/'best.pt'))
    p.add_argument('--device',default='auto',choices=('auto','cpu','cuda:0'))
    p.add_argument('--threshold',type=float,default=0.5)
    p.add_argument('--r7-control',action='store_true',help='Experimental Gazebo-only predicted steering at original speed')
    p.add_argument('--list-cases',action='store_true')
    p.add_argument('--blackout-after',type=float)
    p.add_argument('--blackout-duration',type=float,default=0.12)
    p.add_argument('--role',choices=('suite','controller','guard'),default='suite')
    p.add_argument('--log')
    args = p.parse_args()
    if args.list_cases:
        rows = load_cases()
        print('Total cases:',len(rows))
        for row in rows:
            print(' | '.join(f'{k}={v}' for k,v in row.items()))
        return
    if not math.isfinite(args.threshold) or not 0<args.threshold<=1:
        p.error('threshold must be >0 and <=1')
    if args.case_id != 'RAW' and not (args.case_id.startswith('CASE_') and args.case_id[5:].isdigit()):
        p.error('Use RAW or CASE_<number>')
    if args.blackout_after is not None and (not math.isfinite(args.blackout_after) or args.blackout_after < 1):
        p.error('blackout-after must be >= 1 s')
    if not math.isfinite(args.blackout_duration) or not 0 < args.blackout_duration <= AGE:
        p.error('blackout-duration must be >0 and <=0.28 s')
    if args.role == 'controller' and not args.log:
        p.error('controller requires --log')
    check_env()
    if args.role == 'guard':
        run_guard(args)
    elif args.role == 'controller':
        run_controller(args)
    else:
        if args.case_id != 'RAW' and args.case_id not in {r['case_id'] for r in load_cases()}:
            p.error('Case is not in the existing cases_570.csv')
        run_suite(args)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError,OSError) as exc:
        print('R7 TEST ERROR:',exc,file=sys.stderr,flush=True)
        sys.exit(1)

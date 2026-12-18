#!/usr/bin/env python3
"""Gamma+CLAHE ONLY SOTIF 169-case retest runner (no lane prediction).

Never changes original camera publisher, Gazebo, model, or original controllers.
Records 3 laps and four-wheel departure using separately preserved geometry.
Ubuntu 22.04 / ROS 2 Humble, /usr/bin/python3.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime,timezone
from pathlib import Path
from tracking_core import PILOT, LaneMap, LapCounter, load_cases, chassis_from_base_link, wheels_from_base_link, verdict

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parent.parent
DEFAULT_PROFILE=WORKSPACE/'sotif_tests/gamma_only_ablation/profile_gamma_only.json'
DEFAULT_IDS=WORKSPACE/'sotif_tests/gamma_only_retest_169/failed_gamma_only_169.txt'
EXPECTED_GAMMA_ONLY_LAUNCH=WORKSPACE/'sotif_tests/gamma_only_ablation/stack_gamma_only.launch.py'
FIELDS=['case_id','brightness_pct','color','glare_row','glare_side','glare_alpha','laps_completed','outcome',
        'event_sim_time_s','event_x_m','event_y_m','distance_forward_m','wall_seconds',
        'camera_frames','camera_gaps_over_0_2','max_camera_gap_s','camera_arrival_gaps_over_0_2','max_camera_arrival_gap_s','odom_samples',
        'lane_map_reviewed','reason','case_dir']
EVENT_FIELDS=['case_id','lap_at_event','sim_time_s','x_m','y_m','chassis_yaw_rad',
              'front_left_x','front_left_y','front_right_x','front_right_y',
              'rear_left_x','rear_left_y','rear_right_x','rear_right_y','note']


def utc_id():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')


def write_csv(path,rows,cols):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)


def resolve(path):
    path=Path(path).expanduser()
    return path if path.is_absolute() else WORKSPACE/path


def selected_cases(cases,args):
    if args.case_id:
        chosen=[x for x in cases if x['case_id']==args.case_id]
        if not chosen:raise ValueError('Unknown --case-id '+args.case_id)
    elif args.mode=='pilot':
        d={x['case_id']:x for x in cases};chosen=[d[k] for k in PILOT]
    else:chosen=list(cases)
    if args.ids_file:
        ids_path=Path(args.ids_file).expanduser().resolve()
        lines=[line.strip() for line in ids_path.read_text(encoding='utf-8-sig').splitlines()]
        ids=[line for line in lines if line and not line.startswith('#')]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Empty or duplicate case IDs in --ids-file')
        available={row['case_id'] for row in cases}
        missing=set(ids)-available
        if missing:
            raise ValueError('Unknown IDs in --ids-file: '+', '.join(sorted(missing)[:10]))
        ids_set=set(ids)
        chosen=[row for row in chosen if row['case_id'] in ids_set]
        if len(chosen) != len(ids):
            raise ValueError('Case selection conflicts with --mode or --case-id')
    if args.skip_results_root:
        existing=Path(args.skip_results_root).expanduser().resolve()
        if not existing.is_dir():
            raise ValueError('Missing previous result directory: '+str(existing))
        finished={}
        for result_path in existing.rglob('case_result.json'):
            try:
                d=json.loads(result_path.read_text(encoding='utf-8'))
                cid=d.get('case_id')
                if cid and d.get('outcome') in ('THREE_LAPS_COMPLETE','FOUR_WHEELS_OUT','DRIVING_FAILURE','INCOMPLETE'):
                    previous=finished.get(cid)
                    mtime=result_path.stat().st_mtime_ns
                    if previous is None or mtime>previous:
                        finished[cid]=mtime
            except (OSError, ValueError, TypeError, UnicodeDecodeError):
                continue
        skipped=[r['case_id'] for r in chosen if r['case_id'] in finished]
        chosen=[r for r in chosen if r['case_id'] not in finished]
        print(f'SKIP PREVIOUS FINISHED: {len(skipped)} conditions, remaining: {len(chosen)}',flush=True)
    if args.start_case:
        idx=next((i for i,r in enumerate(chosen) if r['case_id']==args.start_case),None)
        if idx is None:raise ValueError('--start-case is not in selected condition set')
        chosen=chosen[idx:]
    return chosen


def load_vehicle_geometry(profile):
    sdf=resolve(profile.get('vehicle_sdf','src/simulation_pkg/models/prius_hybrid/model.sdf'))
    if not sdf.is_file():raise FileNotFoundError('Missing original Prius SDF: '+str(sdf))
    root=ET.parse(sdf).getroot()
    model=root.find('model')
    if model is None:raise ValueError('Invalid SDF: model missing')
    offsets={}
    for name in ('front_left','front_right','rear_left','rear_right'):
        link=model.find(f"./link[@name='{name}_wheel']")
        if link is None or not link.findtext('pose'):
            raise ValueError('Wheel pose not found in SDF: '+name)
        vals=list(map(float,link.findtext('pose').split()))
        offsets[name]=(vals[0],vals[1])
    link=model.find("./link[@name='base_link']")
    if link is None or not link.findtext('pose'):
        raise ValueError('base_link link pose missing')
    vals=list(map(float,link.findtext('pose').split()))
    return dict(sdf=str(sdf),wheel_offsets=offsets,base_link_offset=(vals[0],vals[1]),base_link_yaw=vals[5])


def start_process(argv,logfile):
    f=open(logfile,'w',encoding='utf-8',buffering=1)
    try:
        p=subprocess.Popen(argv,cwd=str(WORKSPACE),env=os.environ.copy(),
                           stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        return p,f
    except Exception:
        f.close();raise


def stop_process(owned):
    if not owned:return
    p,f=owned
    try:
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGINT)
            except ProcessLookupError:pass
            try:p.wait(timeout=7)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    p.wait(timeout=3)
    finally:f.close()


def stamp_to_s(t):return float(t.sec)+float(t.nanosec)*1e-9


def yaw_from_quat(q):
    return math.atan2(2.0*(q.w*q.z+q.x*q.y),1-2.0*(q.y*q.y+q.z*q.z))


class Live:
    def __init__(self,profile):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        from std_srvs.srv import Empty
        from rosgraph_msgs.msg import Clock
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image
        from std_msgs.msg import Header
        from geometry_msgs.msg import Twist
        self.rclpy=rclpy;self.Empty=Empty;self.Image=Image;self.Header=Header;self.Twist=Twist
        rclpy.init()
        self.node=Node('sotif_three_lap_batch')
        self.profile=profile
        self.clock_topic=profile.get('clock_topic','/clock')
        self.odom_topic=profile.get('odom_topic','/odom')
        self.pause_client=self.node.create_client(Empty,profile.get('pause_service','/pause_physics'))
        self.unpause_client=self.node.create_client(Empty,profile.get('unpause_service','/unpause_physics'))
        self.reset_client=self.node.create_client(Empty,profile.get('reset_service','/reset_world'))
        qos=QoSProfile(history=HistoryPolicy.KEEP_LAST,depth=5,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)
        clockq=QoSProfile(history=HistoryPolicy.KEEP_LAST,depth=5,
                          reliability=ReliabilityPolicy.BEST_EFFORT,
                          durability=DurabilityPolicy.VOLATILE)
        self.clock_sub=self.node.create_subscription(Clock,self.clock_topic,self.on_clock,clockq)
        self.odom_sub=self.node.create_subscription(Odometry,self.odom_topic,self.on_odom,clockq)
        self.camera_sub=None
        self.cam_qos=qos
        self.zero_pub=None
        self.clock=None;self.pose=None;self.odom_samples=0
        self.camera_count=0;self.last_cam_stamp=None;self.max_cam_gap=0.;self.cam_gaps=0
        self.last_cam_wall=0.;self.cam_earliest_stamp=None
        self.cam_arrival_gaps=0;self.max_cam_arrival_gap=0.;self.camera_gap_events=[]
        self.ignore_until=None

    def on_clock(self,msg):self.clock=stamp_to_s(msg.clock)

    def on_odom(self,msg):
        frame=(msg.header.frame_id or '').strip('/')
        child=(msg.child_frame_id or '').strip('/')
        if frame!='world' or not (child=='base_link' or child.endswith('/base_link') or child.endswith('::base_link')):
            return
        p=msg.pose.pose
        try:
            s=stamp_to_s(msg.header.stamp)
            yaw=yaw_from_quat(p.orientation)
            if not all(math.isfinite(v) for v in (s,p.position.x,p.position.y,yaw)):return
            if self.ignore_until is not None and s<=self.ignore_until:return
            if self.pose and s<=self.pose[3]:return
            self.pose=(p.position.x,p.position.y,yaw,s)
            self.odom_samples+=1
        except Exception:pass

    def on_camera(self,msg):
        # When using the camera-only filter, msg is a std_msgs/Header heartbeat.
        # For direct baseline it remains an Image; both contain the same stamp.
        hdr=msg.header if hasattr(msg,'header') else msg
        s=stamp_to_s(hdr.stamp)
        if self.ignore_until is not None and s<=self.ignore_until:return
        now=time.monotonic()
        stamp_gap=0.0
        wall_gap=0.0
        if self.last_cam_stamp is not None:
            stamp_gap=s-self.last_cam_stamp
            if stamp_gap>0:
                self.max_cam_gap=max(self.max_cam_gap,stamp_gap)
                if stamp_gap>0.2000001:self.cam_gaps+=1
        else:self.cam_earliest_stamp=s
        if self.last_cam_wall:
            wall_gap=now-self.last_cam_wall
            self.max_cam_arrival_gap=max(self.max_cam_arrival_gap,wall_gap)
            if wall_gap>0.2:self.cam_arrival_gaps+=1
        if stamp_gap>0.2000001 or wall_gap>0.2:
            self.camera_gap_events.append(dict(
                frame_stamp_s=round(s,6),stamp_gap_sim_s=round(stamp_gap,6),
                arrival_gap_wall_s=round(wall_gap,6),
                base_link_x_m=round(self.pose[0],5) if self.pose else '',
                base_link_y_m=round(self.pose[1],5) if self.pose else ''))
        self.last_cam_stamp=s;self.camera_count+=1;self.last_cam_wall=now

    def wait(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            self.rclpy.spin_once(self.node,timeout_sec=min(0.07,max(0,end-time.monotonic())))

    def connect_camera(self,topic,header_only=False):
        if self.camera_sub:self.node.destroy_subscription(self.camera_sub)
        if header_only:
            # Image payload already flows into YOLO. The experiment runner
            # must not deserialize the same multi-MB image a second time.
            hdr_qos=self.cam_qos
            self.camera_sub=self.node.create_subscription(
                self.Header,'/sotif/camera/frame_header',self.on_camera,hdr_qos)
        else:
            self.camera_sub=self.node.create_subscription(
                self.Image,topic,self.on_camera,self.cam_qos)
        self.pose=None;self.odom_samples=0;self.camera_count=0;self.last_cam_stamp=None
        self.max_cam_gap=0.;self.cam_gaps=0;self.last_cam_wall=0.;self.cam_earliest_stamp=None
        self.cam_arrival_gaps=0;self.max_cam_arrival_gap=0.;self.camera_gap_events=[]
        # Reset /clock doesn't guarantee simulation time resets; do not require a fresh clock while paused.
        self.ignore_until=None

    def svc(self,client,label,timeout=10):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError('Gazebo service missing: '+label)
        future=client.call_async(self.Empty.Request())
        end=time.monotonic()+timeout
        while not future.done() and time.monotonic()<end:self.wait(.05)
        if not future.done():raise RuntimeError('Gazebo service timeout: '+label)
        if future.exception():raise RuntimeError(f'Gazebo service {label} failed: {future.exception()}')

    def pause(self):self.svc(self.pause_client,'pause_physics')
    def unpause(self):self.svc(self.unpause_client,'unpause_physics')
    def reset(self):self.svc(self.reset_client,'reset_world')

    def initialize(self):
        for client,name in ((self.pause_client,'/pause_physics'),(self.unpause_client,'/unpause_physics'),(self.reset_client,'/reset_world')):
            if not client.wait_for_service(timeout_sec=4):
                raise RuntimeError('No Gazebo service '+name+'; check ROS_DOMAIN_ID/GAZEBO_MASTER_URI')
        # Allow ROS discovery; a paused Gazebo can publish /clock endpoint without clock ticks.
        self.wait(1.0)
        if not self.node.get_publishers_info_by_topic(self.clock_topic):
            raise RuntimeError('No /clock publisher in this ROS_DOMAIN_ID')
        camera=self.profile.get('camera_original_topic','/camera/image_raw')
        if not self.node.get_publishers_info_by_topic(camera):
            raise RuntimeError('Original camera publisher missing: '+camera)
        control=self.profile.get('control_topic','/cmd_vel')
        external=self.node.get_publishers_info_by_topic(control)
        if external:
            names=','.join(f'{p.node_namespace}/{p.node_name}' for p in external)
            raise RuntimeError('Existing /cmd_vel publisher(s): stop other autonomous/manual controllers first: '+names)
        # The runner's own zero publisher is created after duplicate-control checks.
        self.zero_pub=self.node.create_publisher(self.Twist,control,10)

    def zero(self):
        if self.zero_pub:
            for _ in range(3):
                self.zero_pub.publish(self.Twist())
                self.wait(.05)

    def close(self):
        try:self.node.destroy_node()
        finally:
            if self.rclpy.ok():self.rclpy.shutdown()


def run_one(live,case,idx,total,gt,vehicle,reference,profile,args,dir):
    """Run up to 3 consecutive laps, abort on FOUR wheel-outs, retain every event."""
    import traceback
    dir.mkdir(parents=True,exist_ok=False)
    side=None;drive=None
    events=[];trace_path=dir/'trajectory.csv';tracefile=None
    result=dict(case_id=case['case_id'],brightness_pct=case['brightness_pct'],color=case['color'],
                glare_row=case['glare_row'],glare_side=case['glare_side'],glare_alpha=case['glare_alpha'],laps_completed=0,
                outcome='INCOMPLETE',event_sim_time_s='',event_x_m='',event_y_m='',
                distance_forward_m=0,wall_seconds=0,camera_frames=0,camera_gaps_over_0_2=0,
                max_camera_gap_s=0,camera_arrival_gaps_over_0_2=0,
                max_camera_arrival_gap_s=0,odom_samples=0,lane_map_reviewed=gt.validated,
                reason='',case_dir=str(dir))
    start_wall=time.monotonic();last_trace_s=-float('inf')
    try:
        print(f'\n[{idx}/{total}] {case["case_id"]}: brightness={case["brightness_pct"]}%, '
              f'color={case["color"]}, glare={case["glare_row"]}/{case["glare_side"]}/{case["glare_alpha"]}',flush=True)
        # Reset ONCE at start of this condition, not between any laps.
        live.pause()
        live.zero()
        live.reset()
        live.zero()
        baseline=(case['brightness_pct']=='100' and case['color']=='white' and case['glare_side']=='none'
                  and not args.force_sidecar_baseline)
        selected=profile.get('camera_original_topic','/camera/image_raw') if baseline else profile.get('camera_modified_topic','/sotif/camera/image_raw')
        live.connect_camera(selected,header_only=not baseline)
        if not baseline:
            side=start_process([sys.executable,str(HERE/'filter_camera.py'),
                                '--case-id',case['case_id'],'--cases',str(resolve(args.cases))],
                               dir/'sidecar.log')
            live.wait(.7)
            if side[0].poll() is not None:raise RuntimeError('SOTIF sidecar exited; see sidecar.log')
        stack=str(resolve(profile.get('stack_launch_file','sotif_tests/camera_filter_570/stack_original.launch.py')))
        drive=start_process(['ros2','launch',stack,'camera_topic:='+selected],dir/'driving_stack.log')
        live.wait(.7)
        if drive[0].poll() is not None:raise RuntimeError('Autonomous driving launch exited; see driving_stack.log')
        track=LapCounter(reference,gate_m=float(args.start_gate_m))
        tracefile=trace_path.open('w',encoding='utf-8',newline='',buffering=1)
        tw=csv.DictWriter(tracefile,fieldnames=['stamp_s','lap','x_m','y_m','chassis_yaw_rad','forward_m','reference_offset_m',
                                               'front_left','front_right','rear_left','rear_right'])
        tw.writeheader()
        live.unpause()
        first_pose=None;last_odom=-float('inf');out_streak=0;moving=False;start_sim=None
        status=None;reason='';last_heartbeat=time.monotonic();progress_check=time.monotonic()
        last_forward_progress_wall=time.monotonic();last_forward_progress_m=0.0
        while time.monotonic()-start_wall<float(args.case_wall_timeout):
            live.wait(.035)
            now=time.monotonic()
            if (drive and drive[0].poll() is not None) or (side and side[0].poll() is not None):
                status='INVALID_SETUP';reason='Driving stack or camera sidecar exited early; inspect logs';break
            # Don't reject normal callback gaps. Store the camera count and gap statistics instead.
            if live.camera_count==0 and now-start_wall>30:
                status='INVALID_SETUP';reason='No camera frames on '+selected;break
            if live.camera_count and now-live.last_cam_wall>6:
                status='INVALID_SETUP';reason='Selected camera stopped delivering frames for >6 wall seconds (infrastructure failure)';break
            if live.odom_samples==0 and now-start_wall>20:
                status='INVALID_SETUP';reason='No world/base_link P3D odometry';break
            pose=live.pose
            if pose is None or pose[3]<=last_odom:continue
            base_x,base_y,base_yaw,stamp=pose;last_odom=stamp
            # The Gazebo /odom P3D sample is world/base_link, NOT world/chassis.
            # Compare/reset and count laps using world/chassis (same frame as spawn and reference path).
            x,y,yaw=chassis_from_base_link(
                base_x,base_y,base_yaw,
                offset=vehicle['base_link_offset'],yaw_offset=vehicle['base_link_yaw'])
            if first_pose is None:
                first_pose=(x,y)
                start_sim=stamp
                expected=profile.get('start_pose_expected_xy',[-2.548,-22.709])
                print(f'    RESET FRAME CHECK: base_link=({base_x:.3f},{base_y:.3f}) '
                      f'-> chassis=({x:.3f},{y:.3f}), expected chassis={expected}', flush=True)
                if math.dist((x,y),(float(expected[0]),float(expected[1])))>float(args.spawn_tolerance_m):
                    status='INVALID_RESET';reason=f'Post-reset CHASSIS pose {(round(x,2),round(y,2))} differs from chassis spawn {expected}';break
            if math.dist((x,y),first_pose)>1.0:moving=True
            if not moving and now-start_wall>int(args.motion_wait):
                status='DRIVING_FAILURE';reason='No vehicle motion within motion-wait under this filter condition';break
            tick,dist=track.update(x,y)
            if args.stuck_timeout > 0 and moving:
                if track.forward >= last_forward_progress_m+0.3:
                    last_forward_progress_wall=now
                    last_forward_progress_m=track.forward
                elif now-last_forward_progress_wall >= args.stuck_timeout:
                    status='INCOMPLETE'
                    reason=(f'No forward progress of >=0.3m for {args.stuck_timeout:g} wall seconds '
                            'after initial motion; possible lane EXPIRED or stalled control')
                    break
            wheel_xy=wheels_from_base_link(base_x,base_y,base_yaw,offset=vehicle['base_link_offset'],
                                           yaw_offset=vehicle['base_link_yaw'],wheel_offsets=vehicle['wheel_offsets'])
            four_out,states=gt.four_wheels_out(wheel_xy)
            out_streak=out_streak+1 if four_out else 0
            if stamp-last_trace_s>=0.10:
                tw.writerow(dict(stamp_s=round(stamp,5),lap=track.laps,x_m=round(x,5),y_m=round(y,5),
                                 chassis_yaw_rad=round(yaw,5),
                                 forward_m=round(track.forward,4),reference_offset_m=round(dist,3),
                                 **{w:states[w] for w in ('front_left','front_right','rear_left','rear_right')}))
                last_trace_s=stamp
            if tick:
                print(f'    {case["case_id"]} lap {track.laps}/3 COMPLETE ({track.forward:.1f} m)',flush=True)
                events.append({'type':'LAP_COMPLETE','lap':track.laps,'sim_time_s':stamp,'x_m':x,'y_m':y})
            # Require two consecutive fresh P3D poses outside to avoid a one-frame map glitch.
            if out_streak>=2:
                result.update(event_sim_time_s=round(stamp,5),event_x_m=round(x,5),event_y_m=round(y,5))
                ev={'case_id':case['case_id'],'lap_at_event':track.laps+1,'sim_time_s':round(stamp,5),
                    'x_m':round(x,5),'y_m':round(y,5),
                    'chassis_yaw_rad':round(yaw-vehicle['base_link_yaw'],5),
                    'note':'All FOUR wheel center projections outside designated lane for two consecutive P3D samples'}
                for w in ('front_left','front_right','rear_left','rear_right'):
                    ev[w+'_x'],ev[w+'_y']=[round(v,5) for v in wheel_xy[w]]
                write_csv(dir/'four_wheel_events.csv',[ev],EVENT_FIELDS)
                events.append({'type':'FOUR_WHEELS_OUT',**ev})
                status='FOUR_WHEELS_OUT';reason='All 4 wheel centers outside selected lane';break
            if track.laps>=3:
                status='THREE_LAPS_COMPLETE';reason='Three consecutive laps completed with the same environment';break
            if now-last_heartbeat>8:
                print(f'    status lap={track.laps}/3, traveled={track.forward:.0f}m, '
                      f'camera={live.camera_count}, four-out-streak={out_streak}',flush=True)
                last_heartbeat=now
        if status is None:status='INCOMPLETE';reason='Per-condition wall timeout exceeded'
        result.update(outcome=status,reason=reason,laps_completed=track.laps,
                      distance_forward_m=round(track.forward,3))
    except KeyboardInterrupt:
        result.update(outcome='INTERRUPTED',reason='User requested stop')
    except Exception as e:
        result.update(outcome='INVALID_SETUP',reason=str(e))
        (dir/'error_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    finally:
        # Stop the vehicle and only the child processes owned by this experiment.
        try:live.pause()
        except Exception:pass
        stop_process(drive);stop_process(side)
        try:live.zero()
        except Exception:pass
        if tracefile:tracefile.close()
        result.update(wall_seconds=round(time.monotonic()-start_wall,3),
                      camera_frames=live.camera_count,camera_gaps_over_0_2=live.cam_gaps,
                      max_camera_gap_s=round(live.max_cam_gap,4),
                      camera_arrival_gaps_over_0_2=live.cam_arrival_gaps,
                      max_camera_arrival_gap_s=round(live.max_cam_arrival_gap,4),
                      odom_samples=live.odom_samples)
        write_csv(dir/'camera_gap_events.csv',live.camera_gap_events,
                  ['frame_stamp_s','stamp_gap_sim_s','arrival_gap_wall_s',
                   'base_link_x_m','base_link_y_m'])
        write_json(dir/'case_result.json',result)
        write_json(dir/'events.json',events)
        if not (dir/'four_wheel_events.csv').exists():write_csv(dir/'four_wheel_events.csv',[],EVENT_FIELDS)
        print(f'    RESULT: {result["outcome"]}, laps={result["laps_completed"]}, reason={result["reason"]}',flush=True)
    return result



def verify_gamma_only_profile(path):
    """Abort before starting Gazebo if supplied stack is not the known gamma-only stack."""
    file = Path(path).expanduser().resolve()
    if not file.is_file():
        raise ValueError('Gamma-only profile missing; run make_gamma_only_profile.py: '+str(file))
    profile = json.loads(file.read_text(encoding='utf-8'))
    selected = resolve(profile.get('stack_launch_file','')).resolve()
    expected = EXPECTED_GAMMA_ONLY_LAUNCH.resolve()
    if selected != expected:
        raise ValueError('REFUSED: launch is NOT Gamma+CLAHE-only: '+str(selected)+
                         ' (expected: '+str(expected)+')')
    if not selected.is_file():
        raise ValueError('Gamma-only launch missing: '+str(selected))
    launch_source = selected.read_text(encoding='utf-8')
    if any(x in launch_source for x in ('lane_prediction_bridge.py','watchdog_sender.py','sotif_lane_prediction_bridge')):
        raise ValueError('REFUSED: prediction/watchdog reference in gamma-only launch')
    if ('camera_recovery_node.py' not in launch_source or
        '/sotif/gamma_only/enhanced_image_raw' not in launch_source):
        raise ValueError('REFUSED: gamma enhancement path missing in launch')
    for rel in ('camera_recovery_node.py','recovery_effects.py'):
        if not (expected.parent/rel).is_file():
            raise ValueError('Missing Gamma-only processing module: '+rel)
    return profile

def main():
    p=argparse.ArgumentParser(description='One condition -> THREE uninterrupted laps OR FOUR WHEELS OUT -> next condition')
    p.add_argument('command',choices=['plan','run','summary'])
    p.add_argument('--mode',choices=['pilot','full'],default='full')
    p.add_argument('--case-id',help='Run a single case, e.g. CASE_3193')
    p.add_argument('--ids-file',type=Path,default=DEFAULT_IDS,help='Default: exact 169 Gamma-only failures; still validate full 570 case catalog')
    p.add_argument('--skip-results-root',type=Path,help='Skip conditions with terminal results in a previous run')
    p.add_argument('--start-case',help='Resume a new session beginning at this case (never overwrites old logs)')
    p.add_argument('--cases',type=Path,default=HERE/'cases_570.csv')
    p.add_argument('--profile',type=Path,default=DEFAULT_PROFILE)
    p.add_argument('--output',type=Path,default=HERE/'results_three_lap')
    p.add_argument('--results',type=Path,help='Root directory for summary command')
    p.add_argument('--confirm-world-reset',action='store_true',help='Acknowledge reset_world before each condition')
    p.add_argument('--force-sidecar-baseline',action='store_true',
                   help='Run 100%% white/no-glare through the camera-only filter for controlled A/B comparisons')
    p.add_argument('--case-wall-timeout',type=float,default=900.0,help='Max wall seconds for 3 laps')
    p.add_argument('--motion-wait',type=float,default=50.0)
    p.add_argument('--stuck-timeout',type=float,default=0.0,
                   help='Optional early end as INCOMPLETE if >=0.3m forward progress is absent for N wall seconds after initial motion (0 disables)')
    p.add_argument('--start-gate-m',type=float,default=7.0)
    p.add_argument('--spawn-tolerance-m',type=float,default=2.0)
    args=p.parse_args()
    if args.command != 'summary':
        try:
            verify_gamma_only_profile(args.profile)
        except (OSError,ValueError,KeyError,json.JSONDecodeError) as exc:
            p.error(str(exc))
        print('CONFIRMED: Gamma+CLAHE ONLY (NO lane prediction) | 169-case selection',flush=True)
    if args.command=='summary':
        if not args.results:p.error('--results is required for summary')
        f=args.results/'cases_summary.csv'
        if not f.exists():p.error('Cannot find '+str(f))
        rows=list(csv.DictReader(f.open(encoding='utf-8',newline='')))
        print(f'TOTAL={len(rows)} COMPLETE={sum(r["outcome"]=="THREE_LAPS_COMPLETE" for r in rows)} '
              f'FOUR_WHEELS_OUT={sum(r["outcome"]=="FOUR_WHEELS_OUT" for r in rows)} '
              f'DRIVING_FAILURE={sum(r["outcome"] == "DRIVING_FAILURE" for r in rows)} OTHER={sum(r["outcome"] not in ("THREE_LAPS_COMPLETE","FOUR_WHEELS_OUT","DRIVING_FAILURE") for r in rows)}')
        return
    cases=load_cases(args.cases)
    chosen=selected_cases(cases,args)
    if args.command=='plan':
        print(json.dumps({'conditions':len(chosen),'laps_per_condition':3,
                          'max_planned_laps':3*len(chosen),'stop_rule':'ALL FOUR wheels outside lane',
                          'case_ids':[r['case_id'] for r in chosen[:12]],'note':'No Gazebo changes'},ensure_ascii=False,indent=2))
        return
    if not args.confirm_world_reset:p.error('--confirm-world-reset required (one reset per condition, never between laps)')
    profile=json.loads(Path(args.profile).read_text(encoding='utf-8'))
    gt=LaneMap(resolve(profile['lane_map']),lane=profile.get('lane','outer'),margin=float(profile.get('wheel_boundary_uncertainty_m',0.05)))
    geometry=load_vehicle_geometry(profile)
    reference=resolve(profile['trajectory'])
    if not reference.exists():raise FileNotFoundError('No baseline trajectory: '+str(reference))
    for file in (resolve(profile.get('stack_launch_file','sotif_tests/camera_filter_570/stack_original.launch.py')),
                 resolve(profile.get('sidecar_script','sotif_tests/camera_filter_570/filter_camera.py')),
                 HERE/'filter_camera.py'):
        if not Path(file).is_file():raise FileNotFoundError('Missing integration file: '+str(file))
    root=resolve(args.output)/('three_lap_'+utc_id())
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'plan.json',{'cases':chosen,'laps_per_case':3,'four_wheel_out_trigger':True,
                                 'lane_map_certified':gt.validated,'start_gate_m':args.start_gate_m,
                                 'readme':'This is a 3-continuous-lap experiment, NOT 3 reset trials.'})
    write_json(root/'configuration.json',{'profile':profile,'vehicle':geometry,'arguments':vars(args)})
    print('RESULT DIRECTORY:',root,flush=True)
    print('LANE MAP:', 'REVIEWED' if gt.validated else 'UNREVIEWED - four-wheel departure events are provisional',flush=True)
    live=None;all_rows=[]
    try:
        live=Live(profile)
        live.initialize()
        for i,case in enumerate(chosen,1):
            r=run_one(live,case,i,len(chosen),gt,geometry,reference,profile,args,root/case['case_id'])
            all_rows.append(r)
            write_csv(root/'cases_summary.csv',all_rows,FIELDS)
            if r['outcome'] in ('INVALID_SETUP','INVALID_RESET','INTERRUPTED'):
                print('STOPPING BATCH: setup/reset problem would affect subsequent cases.',flush=True)
                break
    except KeyboardInterrupt:
        print('USER INTERRUPTED: all completed cases have already been saved.',flush=True)
    except Exception:
        write_json(root/'batch_error.json',{'error':traceback.format_exc()})
        raise
    finally:
        if live:
            try:live.pause()
            except Exception:pass
            live.close()
        print('FINAL RESULTS:',root,flush=True)

if __name__=='__main__':main()

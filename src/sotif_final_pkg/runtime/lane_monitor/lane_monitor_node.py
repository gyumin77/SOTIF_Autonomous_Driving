#!/usr/bin/env python3
"""Passive /odom subscriber. No publishers, services or control commands."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
import cv2
import numpy as np
from map_utils import load_json, save_json, validate_map, provenance_errors, overlay, world_to_pixel, sha256
from monitor_core import Monitor
from odometry import OdometryHandler
from vehicle_geometry import inspect_vehicle
from failure_log import FailureLog
from alignment_diagnostics import audit_map, RuntimeAlignment, pose_from_message, draw_diagnostics

HERE = Path(__file__).resolve().parent
WINDOW_NAME = 'Passive lane monitor'
MAP_TOP = 100


def render(lane_map, result=None, failures=(), diagnostic=False):
    # Work in native texture pixels until every geometric overlay is complete.
    # Rotate a fresh raster once; world coordinates and logged data never change.
    image = overlay(lane_map, annotate=False)
    labels = []
    if result:
        hull = np.rint(world_to_pixel(result['hull_world_xy_m'], lane_map)).astype(np.int32)
        cv2.polylines(image, [hull], True, (255, 255, 0), 2)
        scale = np.linalg.norm(np.linalg.inv(lane_map['pixel_to_world']['matrix'])[:2, :2], axis=0).max()
        for name, wheel in result['wheels'].items():
            p = tuple(np.rint(world_to_pixel([wheel['center']], lane_map)[0]).astype(int))
            contact = any(c['possible_contact'] for c in wheel['boundaries'].values())
            color = (0, 0, 255) if contact else (0, 255, 0)
            cv2.circle(image, p, max(2, round(wheel['radius']*scale)), color, 2)
            if not diagnostic:
                labels.append((''.join(n[0].upper() for n in name.split('_')[:2]), p, color))
    if result and 'forward_world_xy' in result['world_pose']:
        pose = result['world_pose']
        origin = np.array([pose['x_m'], pose['y_m']])
        endpoint = origin + 2*np.asarray(pose['forward_world_xy'])
        points = np.rint(world_to_pixel([origin, endpoint], lane_map)).astype(int)
        cv2.arrowedLine(image, tuple(points[0]), tuple(points[1]), (255,255,0), 3, tipLength=.25)
        cv2.drawMarker(image, tuple(points[0]), (255,255,0), cv2.MARKER_DIAMOND, 15, 2)
    if diagnostic and result:
        image = draw_diagnostics(image, lane_map, result, labels=labels)
    for event in failures:
        pose = event['position']
        p = tuple(np.rint(world_to_pixel([[pose['x_m'], pose['y_m']]], lane_map)[0]).astype(int))
        cv2.drawMarker(image, p, (0, 0, 255), cv2.MARKER_CROSS, 18, 3)
    image = cv2.rotate(image, cv2.ROTATE_180)
    height, width = image.shape[:2]
    # Text is painted after rotation, anchored at the rotated marker positions.
    for label, (u, v), color in labels:
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .4, 1)[0][0]
        p = (max(0, min(width-text_width-1, width-1-u+7)),
             max(12, min(height-1, height-1-v-5)))
        cv2.putText(image, label, p, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    footer = ['ESTIMATED | blue outer | orange inner | red dashed divider | magenta: interpolated divider']
    if diagnostic and result:
        footer += ['ODOM: magenta + (+X axis) | CHASSIS: cyan diamond (-Y forward)',
                   'FL yellow triangle | FR green diamond | RL pink square | RR orange X',
                   'GAZEBO MODEL: white star | '+result.get('alignment', {}).get('status', 'UNKNOWN')]
    image = cv2.copyMakeBorder(image, MAP_TOP, 29+24*(len(footer)-1), 0, 0,
                               cv2.BORDER_CONSTANT, value=(25, 25, 25))
    for i, label in enumerate(footer):
        cv2.putText(image, label, (10, MAP_TOP+height+20+24*i),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    text = 'WAITING FOR /odom' if result is None else f"{result.get('evaluation', 'UNKNOWN')} | failures={result.get('confirmed_failure_count', 0)} | outside={result.get('outside_wheel_count', 0)}/4"
    cv2.putText(image, 'PROVISIONAL road/legacy evaluation | red crosses: events', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    cv2.putText(image, text, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    return image


class Recorder:
    def __init__(self, destination, lane_map, geometry, args, tracker=None):
        destination.mkdir(parents=True, exist_ok=False)
        self.path, self.count = destination, 0
        self.estimated_contacts = self.departures = 0
        self.status_counts = {}
        self.failures = FailureLog(destination, tracker) if tracker else None
        self.csv_file = (destination/'samples.csv').open('w', newline='')
        self.json_file = (destination/'samples.jsonl').open('w')
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(['sample', 'stamp_s', 'epoch', 'frame', 'child', 'x_m', 'y_m', 'yaw_rad',
                              'wheel', 'wheel_x_m', 'wheel_y_m', 'boundary', 'clearance_m',
                              'possible_contact', 'nominal_overlap', 'direct_white_support', 'band_margin_m',
                              'evaluation', 'wheel_region_state', 'departure_duration_s', 'failure_event_id'])
        save_json(destination/'session.json', {'started_utc': datetime.now(timezone.utc).isoformat(),
                  'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  'map_sha256': sha256(args.map), 'vehicle_sha256': sha256(args.geometry),
                  'map_validation': lane_map['validation'], 'geometry_contact_note': geometry['contact_note'],
                  'odom_alignment': geometry['odom'], 'verification': load_json(args.validation) if getattr(args, 'validation', None) else {}, 'contact_model': 'Phase 1 road uses XY wheel centers; legacy lane2 uses disks. See arguments. All road outputs PROVISIONAL.'})

    def record(self, result):
        self.count += 1
        self.estimated_contacts += int(result["possible_contact"])
        self.departures += int(result["selected_band_departure_candidate"])
        status = result.get('evaluation', 'UNKNOWN')
        self.status_counts[status] = self.status_counts.get(status, 0)+1
        if self.failures:
            self.failures.sync()
        result['sample'] = self.count
        self.json_file.write(json.dumps(result, allow_nan=False)+'\n')
        pose = result['world_pose']
        for name, wheel in result['wheels'].items():
            for boundary, check in wheel['boundaries'].items():
                self.writer.writerow([self.count, result['stamp_s'], result['epoch'], result['frame'], result['child'],
                    pose['x_m'], pose['y_m'], pose['yaw_rad'], name, *wheel['center'], boundary,
                    check['projected_clearance_m'], check['possible_contact'], check['nominal_projection_overlap'],
                    check['segment_direct_white_support'], wheel['selected_band_margin_m'],
                    status, wheel.get('road_state', wheel.get('lane2_state', 'UNKNOWN')), result.get('departure_duration_s', 0), result.get('failure_event_id')])
        self.csv_file.flush()
        self.json_file.flush()

    def close(self, **extra):
        if self.failures:
            self.failures.close()
        self.csv_file.close()
        self.json_file.close()
        save_json(self.path/'summary.json', dict(samples=self.count, estimated_contact_samples=self.estimated_contacts,
                  estimated_departure_samples=self.departures, verified_boundary_violations=0,
                  confirmed_failure_events=len(self.failures.tracker.events) if self.failures else 0,
                  evaluation_counts=self.status_counts,
                  metric_validity='PROVISIONAL',
                  evaluation=('ROAD_DEPARTURE' if self.status_counts.get('ROAD_DEPARTURE') else
                              'FAILURE' if self.failures and self.failures.tracker.events else
                              'UNKNOWN' if not self.count or self.status_counts.get('UNKNOWN') or extra.get('rejected_odometry_messages', 0) else
                              'PENDING' if self.status_counts.get('PENDING') else
                              'WARNING' if self.status_counts.get('WARNING') else 'NORMAL' if self.status_counts.get('NORMAL') else 'PASS'), **extra))


class OdometrySubscriptionCallback:
    """The exact single-message callback registered with ROS 2 Humble.

    MessageInfo is unavailable on this path. Header pairs select the pose
    semantics; they identify frame conventions, not unique publisher identities.
    """
    def receive(self, msg):
        pair = (msg.header.frame_id, msg.child_frame_id)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        diagnostic = dict(stamp_s=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,
            frame=pair[0], child=pair[1], frame_pair=list(pair),
            publisher_gid=None, source_identification='message_headers',
            position_xyz_m=[v if np.isfinite(v) else str(v) for v in [p.x,p.y,p.z]],
            quaternion_xyzw=[v if np.isfinite(v) else str(v) for v in [q.x,q.y,q.z,q.w]])
        if self.raw_file:
            self.raw_file.write(json.dumps(diagnostic, allow_nan=False)+'\n')
            self.raw_file.flush()
        if pair == ('odom', 'chassis'):
            # The other publisher has different pose semantics. It neither enters
            # the trajectory nor resets a valid world/base_link departure timer.
            diagnostic['classification'] = 'diagnostic_only'
            self.other_odom_file.write(json.dumps(diagnostic, allow_nan=False)+'\n')
            self.other_odom_file.flush()
            self.diagnostic_odometry_messages += 1
            return
        result = self.handler.receive(msg)
        if result is None:
            if self.handler.last_error and self.latest is not None:
                self.latest = dict(self.latest, evaluation='UNKNOWN', verification_errors=[self.handler.last_error])
            if self.handler.last_error and self.handler.rejected == 1:
                self.get_logger().error(self.handler.last_error)
            return
        self.recorder.record(result)
        self.latest = result
        self.last_received = time.monotonic()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--map', type=Path, default=HERE/'data/lane_boundaries.json')
    ap.add_argument('--geometry', type=Path, default=HERE/'data/vehicle_geometry.json')
    ap.add_argument('--output', type=Path, default=None, help='New run directory, must not already exist')
    ap.add_argument('--topic', default='/odom')
    ap.add_argument('--criterion', choices=['road', 'lane2'], default='road', help='Phase 1 road centers (default), or legacy lane2 disks')
    ap.add_argument('--band', choices=['road', 'outer_band', 'inner_band'], default='road')
    ap.add_argument('--odom-transform', nargs=3, type=float, default=None, help='Offline replay alignment only; live world/base_link needs no alignment', metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--validation', type=Path, help='Evidence manifest; road classification remains PROVISIONAL regardless')
    ap.add_argument('--failure-threshold', type=float, default=.3, help='Continuous simulation seconds with all four wheel centers outside road')
    ap.add_argument('--max-observation-gap', type=float, default=.2, help='Larger simulation gaps break continuity')
    ap.add_argument('--detection-topic', default='/detections')
    ap.add_argument('--path-topic', default='/path_planning_result')
    ap.add_argument('--diagnostic', action='store_true', help='Show raw odom, chassis, heading and distinct wheel markers; journal raw odometry')
    ap.add_argument('--gazebo-model', default='ego_vehicle')
    ap.add_argument('--model-states-topic', default='/model_states')
    ap.add_argument('--link-states-topic', default='/link_states')
    ap.add_argument('--show', action='store_true')
    ap.add_argument('--sample-period', type=float, default=.1)
    ap.add_argument('--duration', type=float, default=0, help='Stop after wall seconds; zero runs until Ctrl-C')
    ap.add_argument('--replay', type=Path, help='Offline JSON list of {x,y,yaw,stamp_s}; no ROS needed')
    args, ros_args = ap.parse_known_args()
    if args.odom_transform is not None and not args.replay:
        ap.error('--odom-transform applies only to offline replay; live input must be world/base_link')
    args.odom_transform = args.odom_transform or [0., 0., 0.]
    if not np.isfinite([args.sample_period, args.duration, *args.odom_transform]).all() or args.sample_period < 0 or args.duration < 0:
        ap.error('Timing and transform must be finite; timing must be nonnegative')
    if not np.isfinite([args.failure_threshold, args.max_observation_gap]).all() or min(args.failure_threshold, args.max_observation_gap) <= 0:
        ap.error('Failure threshold and maximum observation gap must be finite and positive')
    if args.show and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        ap.error('--show requires a graphical display; omit it for latest.png')
    try:
        lane_map, geometry = load_json(args.map), load_json(args.geometry)
        errors = validate_map(lane_map)+provenance_errors(lane_map)
        projection_audit = audit_map(lane_map)
        if projection_audit['status'] != 'STATIC_CONSISTENT':
            errors.append('Saved map affine disagrees with track.world ground/texture projection')
        if sha256(geometry['sdf_path']) != geometry['sdf_sha256']:
            errors.append('Vehicle geometry source changed')
        fresh_geometry = inspect_vehicle(Path(geometry['sdf_path']))
        if geometry != fresh_geometry:
            errors.append('Vehicle geometry metadata differs from SDF; regenerate data/vehicle_geometry.json')
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        errors = ['Map/geometry validation unavailable: ' + str(error)]
    if errors:
        destination = args.output or HERE/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        destination.mkdir(parents=True, exist_ok=False)
        save_json(destination/'summary.json', dict(evaluation='UNKNOWN', verification_errors=errors, confirmed_failure_events=0))
        print(f'UNKNOWN: {errors}. Report: {destination}', flush=True)
        return
    validation = load_json(args.validation) if args.validation else {}
    for key, path in [('map_sha256', args.map), ('geometry_sha256', args.geometry)]:
        if validation and validation.get(key) != sha256(path):
            validation = dict(validation, alignment={'verified': False, 'evidence': 'verification asset hash mismatch'})
    from monitor_core import RoadMonitor
    monitor_type = RoadMonitor if args.criterion == 'road' else Monitor
    core = monitor_type(lane_map, geometry, args.band, args.odom_transform, validation,
                   args.failure_threshold, args.max_observation_gap)
    destination = args.output or HERE/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    recorder = Recorder(destination, lane_map, geometry, args, core.tracker)
    save_json(destination/'projection_audit.json', projection_audit)
    print(f'PROVISIONAL monitor. Logs and live image: {destination}', flush=True)
    if args.replay:
        try:
            for i, pose in enumerate(load_json(args.replay)):
                result = core.evaluate(pose['x'], pose['y'], pose['yaw'])
                result.update(stamp_s=pose.get('stamp_s', i*.1), epoch=0, frame='offline_world', child='chassis', roll_rad=0, pitch_rad=0)
                core.tracker.update(result, result['stamp_s'], result['epoch'])
                for evidence in pose.get('evidence', []):
                    recorder.failures.evidence(evidence['topic'], evidence.get('message_type', 'offline'),
                                               evidence['payload'], result['stamp_s'], result['epoch'])
                recorder.record(result)
                if not cv2.imwrite(str(destination/'latest.png'), render(lane_map, result, core.tracker.events, args.diagnostic)):
                    raise OSError('Cannot write latest.png')
        finally:
            recorder.close(mode='offline_replay', accepted_odometry_messages=0,
                           rejected_odometry_messages=0, skipped_odometry_messages=0)
        return
    os.environ.setdefault('ROS_LOG_DIR', str(destination/'ros_logs'))
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from rclpy.parameter import Parameter
    from rosidl_runtime_py.convert import message_to_ordereddict

    class LaneMonitorNode(Node, OdometrySubscriptionCallback):
        def __init__(self):
            super().__init__('passive_lane_boundary_monitor',
                             parameter_overrides=[Parameter('use_sim_time', value=True)])
            self.latest = None
            self.last_received = None
            self.recorder = recorder
            self.other_odom_file = (destination/'other_odometry.jsonl').open('w')
            self.diagnostic_odometry_messages = 0
            self.alignment = RuntimeAlignment(args.gazebo_model)
            save_json(destination/'alignment_summary.json', self.alignment.latest)
            self.publisher_signature = None
            self.alignment_file = (destination/'alignment.jsonl').open('w')
            self.gazebo_file = (destination/'gazebo_states.jsonl').open('w')
            self.raw_file = (destination/'raw_odometry.jsonl').open('w') if args.diagnostic else None
            self.alignment_csv = (destination/'alignment.csv').open('w', newline='')
            self.alignment_writer = csv.writer(self.alignment_csv)
            self.alignment_writer.writerow(['stamp_s','status','entity','position_error_m','rotation_error_rad','model_receipt_skew_s','link_receipt_skew_s'])
            self.handler = OdometryHandler(core, args.sample_period, self.check_alignment)
            from rosgraph_msgs.msg import Clock as RosClock
            def receive_clock(msg):
                stamp = msg.clock.sec+msg.clock.nanosec*1e-9
                if self.handler.receive_clock(stamp) and self.latest is not None:
                    self.latest = dict(self.latest, evaluation='UNKNOWN', verification_errors=['Simulation clock reset'])
            self.clock_subscription = self.create_subscription(RosClock, '/clock', receive_clock, qos_profile_sensor_data)
            self.truth_subs = []
            try:
                from gazebo_msgs.msg import ModelStates, LinkStates
                for topic, kind, msg_type in [(args.model_states_topic,'model',ModelStates), (args.link_states_topic,'link',LinkStates)]:
                    def receive_truth(msg, kind=kind):
                        stamp = self.get_clock().now().nanoseconds*1e-9
                        selected = [(name,pose) for name,pose in zip(msg.name,msg.pose)
                                    if name == args.gazebo_model or name.startswith(args.gazebo_model+'::')]
                        try:
                            matrices = [pose_from_message(pose) for _,pose in selected]
                            self.alignment.receive(kind, [name for name,_ in selected], matrices, stamp)
                            self.gazebo_file.write(json.dumps(dict(kind=kind, receipt_sim_stamp_s=stamp,
                                entities={name:matrix.tolist() for (name,_),matrix in zip(selected,matrices)}),allow_nan=False)+'\n')
                            self.gazebo_file.flush()
                        except ValueError as error:
                            self.alignment.reset()
                            self.get_logger().warning(str(error))
                    self.truth_subs.append(self.create_subscription(msg_type, topic, receive_truth, qos_profile_sensor_data))
            except ImportError as error:
                self.get_logger().warning(f'Gazebo truth interfaces unavailable: {error}; alignment remains UNKNOWN')
            self.sub = self.create_subscription(Odometry, args.topic, self.receive, qos_profile_sensor_data)
            self.evidence_subs = []
            try:
                from interfaces_pkg.msg import DetectionArray, PathPlanningResult
                for topic, message_type in [(args.detection_topic, DetectionArray), (args.path_topic, PathPlanningResult)]:
                    def capture(msg, topic=topic, kind=message_type.__name__):
                        recorder.failures.evidence(topic, kind, message_to_ordereddict(msg),
                            self.get_clock().now().nanoseconds*1e-9, self.handler.epoch)
                    self.evidence_subs.append(self.create_subscription(message_type, topic, capture, qos_profile_sensor_data))
            except ImportError as error:
                self.get_logger().warning(f'Evidence interfaces unavailable: {error}; source workspace install/setup.bash')
            from rclpy.clock import Clock, ClockType
            self.timer = self.create_timer(.2, self.draw, clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.get_logger().warning('PROVISIONAL: confirm live Gazebo texture landmarks; world/base_link fixed transform applied. Phase 1 road classification uses static wheel centers and stays provisional.')

        def check_alignment(self, result):
            check = self.alignment.check(result)
            result['alignment'] = check
            if check['status'] != 'VERIFIED':
                result['verification_errors'].append('Live alignment UNKNOWN: '+check['reason'])
            self.alignment_file.write(json.dumps(check,allow_nan=False)+'\n')
            self.alignment_file.flush()
            for entity,error in check['comparisons'].items():
                self.alignment_writer.writerow([result['stamp_s'],check['status'],entity,
                    error['position_error_m'],error.get('rotation_error_rad'),check.get('model_receipt_skew_s'),check.get('link_receipt_skew_s')])
            self.alignment_csv.flush()
            save_json(destination/'alignment_summary.json', check)

        def draw(self):
            publishers = [dict(node_name=p.node_name, node_namespace=p.node_namespace,
                               topic_type=p.topic_type, publisher_gid=list(p.endpoint_gid) if getattr(p, 'endpoint_gid', None) is not None else None)
                          for p in self.get_publishers_info_by_topic(args.topic)]
            signature = json.dumps(publishers, sort_keys=True)
            if signature != self.publisher_signature:
                save_json(destination/'odometry_publishers.json', publishers)
                self.publisher_signature = signature
            canvas = render(lane_map, self.latest, core.tracker.events, args.diagnostic)
            if self.last_received is not None:
                age = time.monotonic()-self.last_received
                label = f'Last accepted odom: {age:.1f}s ago' + (' | STALE' if age > 2 else '')
                cv2.putText(canvas, label, (10, 87), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255) if age > 2 else (255,255,255), 2)
            temp = destination/'latest.tmp.png'
            if not cv2.imwrite(str(temp), canvas):
                raise OSError(f'Cannot write {temp}')
            temp.replace(destination/'latest.png')
            if args.show:
                cv2.imshow(WINDOW_NAME, canvas)
                if cv2.waitKey(1) & 255 in (27, ord('q')):
                    raise KeyboardInterrupt

    node = None
    rclpy.init(args=ros_args)
    start = time.monotonic()
    try:
        if args.show:
            # Native GUI chrome stays upright. HighGUI fits the complete canvas
            # into the resizable viewport with letterboxing rather than cropping.
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW_NAME, 960, 720)
        node = LaneMonitorNode()
        while rclpy.ok() and (not args.duration or time.monotonic()-start < args.duration):
            rclpy.spin_once(node, timeout_sec=.2)
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close(mode='ros2', diagnostic_odometry_messages=node.diagnostic_odometry_messages if node else 0,
                       **(node.handler.summary() if node else {}))
        if node:
            for stream in (node.alignment_file, node.alignment_csv, node.gazebo_file, node.raw_file, node.other_odom_file):
                if stream: stream.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

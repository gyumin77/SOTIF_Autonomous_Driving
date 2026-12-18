#!/usr/bin/env python3
"""YOLO primary + BEV pixel recovery + 6-state KF. ROS2 Humble / Gazebo only.

This observer never publishes lane commands.
No global pose, /odom, IMU, world-truth or map is subscribed.
"""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lane_tracking_v43_blackout"))
from core_v46 import (EXPECTED_SHAPE, LaneStateMachine,
                     lane_points_sane, polygon_to_measure, search_bev_from_seed,
                     search_lower_lane, search_lower_reacquire, ReacquisitionGate,
                     measure_to_laneinfo, LaneMeasure, H, H_INV, ROWS, ROI_START)

from marking_guard_v46 import TrustedWidth, MarkingGuard
from lane_tracker_v46_visual import VisualRecorder
from input_integrity import FrameOrder, ObservationKalman, frame_age_valid, image_metadata_valid, stamp_ns
from observe_gate import ObserverGate
from camera_perception_pkg.lane_info_extractor_node import Yolov8InfoExtractor


class CapturedOutput:
    """Collect the production extractor's published lane in the same callback."""

    def __init__(self):
        self.lane = None

    def publish(self, lane):
        self.lane = lane


class IgnoredOutput:
    def publish(self, _msg):
        pass



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('observe',),default='observe')
    p.add_argument('--camera',default='/sotif/adaptive_gamma/enhanced_image_raw')
    p.add_argument('--blackout-s', type=float, default=4.0)
    p.add_argument('--trigger-after-normal', type=int, default=25)
    p.add_argument('--normal-fresh-s',type=float,default=.50)
    p.add_argument('--max-yolo-gap-s',type=float,default=5.0)
    p.add_argument('--search-interval-s',type=float,default=.09)
    p.add_argument('--search-radius',type=int,default=72)
    p.add_argument('--min-contrast',type=float,default=9.)
    p.add_argument('--camera-stale-s',type=float,default=.50)
    p.add_argument('--event-log',type=Path)
    a=p.parse_args()
    if not (.15<=a.normal_fresh_s<=1. and .4<=a.max_yolo_gap_s<=8. and
            .05<=a.search_interval_s<=1. and 32<=a.search_radius<=100 and
            6<=a.min_contrast<=40 and .15<=a.camera_stale_s<=1.0):
        p.error('invalid runtime limits')

    import cv2
    import rclpy
    import numpy as np
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from interfaces_pkg.msg import DetectionArray, LaneInfo

    reliable=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.VOLATILE,history=HistoryPolicy.KEEP_LAST)
    target_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL,history=HistoryPolicy.KEEP_LAST)

    recorder=VisualRecorder(cv2,np)

    class Tracker(Node):
        def __init__(self):
            super().__init__('sotif_lane_tracker_v47')
            self.cv=CvBridge()
            self.mode=a.mode
            self.target='lane2'
            self.filter=ObservationKalman()
            self.camera_frames = FrameOrder()
            self.detection_frames = FrameOrder()
            self.sim_clock_ns = None
            self.gate = ObserverGate(a.trigger_after_normal, a.blackout_s, a.normal_fresh_s)
            self.gate_counts = Counter()
            self.restored_normal = False
            self.trusted_width=TrustedWidth()
            self.reacq=ReacquisitionGate(required=3,max_center_jump=15.)
            self.last_strong_time=None
            self.reacq_required=False
            self.policy=LaneStateMachine(normal_s=a.normal_fresh_s,
                    max_cam_age_s=a.camera_stale_s,max_yolo_absence_s=a.max_yolo_gap_s,
                    tracking_s=.24,predict_s=.45)
            self.counts=Counter()
            self.last_camera=None
            self.last_detection=None
            self.last_target_detection=None
            self.last_seed_time=None
            self.last_yolo_lane=None
            self.last_search=None
            self.last_measurement=None
            self.last_search_invocation=None
            self.last_seed=None
            self.search_anchor=None
            self.last_candidate=None
            self.last_candidate_time=None
            self.last_state='STARTUP'
            self.last_reason='startup'
            self.last_status=0.
            self.last_report=0.
            self.last_observation_points=None
            self.pub_status=self.create_publisher(String,'/sotif/lane_v43/status',reliable)
            self.create_subscription(Image,a.camera,self.on_image,reliable)
            self.create_subscription(Clock, '/clock', self.on_clock,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.create_subscription(DetectionArray, '/detections', self.on_detection, reliable)
            self.create_subscription(LaneInfo, '/yolov8_lane_info', self.on_original_lane, reliable)
            self.create_subscription(String,'/target_lane',self.on_target,target_qos)
            self.create_timer(.05,self.tick)
            self.get_logger().info('V47 OBSERVE: coherent detection and lane extraction')

        def gate_event(self, event, now):
            payload = dict(event=event, time_monotonic=now, phase=self.gate.policy.phase,
                           mode=self.state(now), gate_counts=dict(self.gate_counts))
            self.get_logger().info('V43_BLACKOUT_EVENT ' + json.dumps(payload, sort_keys=True))

        def gate_step(self, now):
            event = self.gate.advance(now, self.counts['normal_accepted'],
                                      self.state(now), self.last_yolo_lane)
            if event:
                self.gate_event(event, now)

        def on_original_lane(self, _msg):
            # Shadow counts only. Headerless LaneInfo is never fed to perception.
            self.gate_step(time.monotonic())
            self.gate_counts['lane_in'] += 1
            if self.gate.blocked():
                self.gate_counts['lane_blocked'] += 1

        def on_clock(self, msg):
            # In a trial, reset processing by restarting the observer. An unexpected
            # backwards simulator clock must not extend the prior epoch's freshness.
            current = int(msg.clock.sec) * 10**9 + int(msg.clock.nanosec)
            if self.sim_clock_ns is not None and current < self.sim_clock_ns:
                self.last_camera = self.last_yolo_lane = self.last_search = None
                self.last_seed_time = self.last_measurement = self.last_candidate_time = None
                self.filter.reset()
                self.trusted_width.reset()
                self.reacq.reset()
                self.counts['clock_rewind'] += 1
            self.sim_clock_ns = current

        def log_event(self,kind,**kwargs):
            if a.event_log:
                a.event_log.parent.mkdir(parents=True,exist_ok=True)
                with a.event_log.open('a',encoding='utf-8') as f:
                    f.write(json.dumps({'type':kind,'monotonic':time.monotonic(),**kwargs},ensure_ascii=False)+'\n')

        def on_target(self,msg):
            lane=msg.data.strip()
            if lane not in ('lane1','lane2') or lane==self.target:return
            self.target=lane
            self.filter.reset()
            self.trusted_width.reset()
            self.reacq.reset()
            self.last_strong_time=None
            self.reacq_required=False
            self.last_yolo_lane=None
            self.last_target_detection=None
            self.last_seed_time=None
            self.last_seed=None
            self.search_anchor=None
            self.last_search=None
            self.last_measurement=None
            self.last_candidate=None
            self.last_candidate_time=None
            self.last_observation_points=None
            self.counts['lane_change']+=1
            self.log_event('lane_change',target=lane)

        def on_detection(self, msg):
            now = time.monotonic()
            self.gate_step(now)
            self.gate_counts['detection_in'] += 1
            if self.gate.blocked():
                self.gate_counts['detection_blocked'] += 1
                return
            frame_ns = stamp_ns(msg.header)
            if (not frame_age_valid(frame_ns, self.sim_clock_ns)
                    or not self.detection_frames.take(frame_ns)
                    or (self.camera_frames.latest is not None
                        and self.camera_frames.latest - frame_ns > 500_000_000)):
                self.counts['stale_or_duplicate_detection'] += 1
                return
            self.accept_detection(msg, now, frame_ns)

        def accept_detection(self, msg, now, frame_ns):
            self.last_detection=now
            targets=[d for d in msg.detections if d.class_name==self.target
                     and len(d.mask.data)>=3]
            if not targets:
                self.counts['yolo_target_missing']+=1
                return
            d=max(targets,key=lambda obj:obj.score)
            self.last_target_detection=now
            self.counts['yolo_target_present']+=1
            polygon=[(v.x,v.y) for v in d.mask.data]
            shape=(int(d.mask.height),int(d.mask.width))
            try:
                seed=polygon_to_measure(polygon,shape)
            except (cv2.error,ValueError) as ex:
                self.counts['yolo_mask_exception']+=1
                self.get_logger().warning('V43 mask error: '+str(ex))
                return
            if seed is None:
                self.counts['seed_rejected']+=1
                return
            output = CapturedOutput()
            extractor = SimpleNamespace(target_lane=self.target, show_image=False,
                                        cv_bridge=self.cv, publisher=output,
                                        roi_image_publisher=IgnoredOutput(),
                                        get_logger=self.get_logger)
            try:
                Yolov8InfoExtractor.yolov8_detections_callback(extractor, msg)
            except (cv2.error, ValueError, TypeError) as exc:
                self.counts['paired_extraction_error'] += 1
                self.get_logger().warning('V47 extraction error: ' + str(exc))
                return
            if output.lane is not None:
                self.on_lane(output.lane, seed, frame_ns)

        def on_lane(self, msg, seed, frame_ns):
            now=time.monotonic()
            pts=tuple((p.target_x,p.target_y) for p in msg.target_points)
            self.gate_step(now)
            if self.gate.blocked():
                self.counts['paired_inflight_rejected'] += 1
                return
            if not lane_points_sane(pts) or not np.isfinite(float(msg.slope)):
                self.counts['normal_invalid_geometry']+=1
                return
            placeholder_triplet = all(abs(float(x) - 150.0) < .5 for x, _ in pts)
            differences = [abs(float(x) - c) for (x, _), c in zip(pts, seed.centers)]
            if placeholder_triplet and all(d > 100 for d in differences):
                self.counts['normal_placeholder_rejected'] += 1
                return
            if all(d > 100 for d in differences):
                self.counts['normal_mask_mismatch_warning'] += 1
            self.last_seed = self.search_anchor = seed
            self.last_seed_time = now
            self.counts['seed_valid'] += 1
            self.log_event('seed', center=seed.centers, quality=seed.quality, stamp_ns=frame_ns)
            if self.reacq_required:
                self.reacq_event('YOLO_RESTORED', now)
            self.reacq_required=False
            self.reacq.reset()
            self.last_yolo_lane=now
            self.last_strong_time = now
            xs = [float(p[0]) for p in pts]
            self.trusted_width.add(seed, now, xs, now)
            stamp = frame_ns * 1e-9
            if self.filter.stamp is None or stamp > self.filter.stamp:
                if not self.filter.update(xs, stamp, measurement_variance=25.):
                    self.filter.initialize(xs, stamp)
                    self.counts['kalman_reseed'] += 1
            self.last_measurement=now
            self.last_observation_points=tuple(xs)
            self.last_candidate=None
            self.last_candidate_time=None
            self.counts['normal_accepted']+=1
            self.get_logger().info('V46_YOLO_ACCEPT ' + json.dumps(dict(
                monotonic=now, normal_accepted=self.counts['normal_accepted'],
                seed_time=self.last_seed_time, stamp_ns=frame_ns)))
            if self.gate.policy.phase in ('RESTORED', 'DONE') and not self.restored_normal:
                self.restored_normal = True
                self.gate_event('RECOVERED', now)

        def reacq_event(self, event, now, **extra):
            payload=dict(event=event, monotonic=round(now,6),
                         required=self.reacq_required, count=self.reacq.count,
                         misses=self.reacq.misses, **extra)
            self.get_logger().info('V46_REACQ_EVENT '+json.dumps(payload,sort_keys=True))

        def require_reacq(self, now, reason):
            if self.reacq_required:
                return
            if (self.search_anchor is None or self.last_yolo_lane is None or
                    now-self.last_yolo_lane<=a.normal_fresh_s):
                return
            self.reacq_required=True
            self.reacq.reset()
            self.counts['reacq_required_entries']+=1
            self.reacq_event('REQUIRED',now,reason=reason)

        def observe_reacq(self, lane, now, reason, source='none'):
            old_count=self.reacq.count
            old_time=self.reacq.previous_time
            old_centers=self.reacq.previous_centers
            gap=None if old_time is None else now-old_time
            jump=None if lane is None or old_centers is None else max(
                abs(x-y) for x,y in zip(lane.centers,old_centers))
            confirmed=self.reacq.observe(lane,now)
            self.reacq_event('GATE',now,reason=reason,source=source,
                previous_count=old_count, gap_s=gap, center_jump_px=jump,
                center=None if lane is None else lane.centers,
                confirmed=bool(confirmed), gate=self.reacq.diagnostic,
                widths=None if lane is None else lane.widths)
            return confirmed

        def on_image(self, msg):
            now = time.monotonic()
            if not image_metadata_valid(msg):
                self.counts['invalid_camera_metadata'] += 1
                return
            frame_ns = stamp_ns(msg.header)
            if not frame_age_valid(frame_ns, self.sim_clock_ns):
                self.counts['stale_camera_frame'] += 1
                return
            if self.camera_frames.latest is not None and frame_ns <= self.camera_frames.latest:
                self.counts['out_of_order_frame'] += 1
                return
            try:
                image = self.cv.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            except (TypeError, ValueError, cv2.error) as exc:
                self.counts['invalid_camera_decode'] += 1
                self.get_logger().warning('V47 camera decode error: ' + str(exc))
                return
            if image.shape[:2] != EXPECTED_SHAPE or not self.camera_frames.take(frame_ns):
                self.counts['invalid_camera_shape_or_stamp'] += 1
                return
            stamp = frame_ns * 1e-9
            self.last_camera = now
            self.counts['camera_frames']+=1
            # Do not cold-start autonomous control from unrelated bright paint.
            # A previous YOLO lane must have established lane identity first.
            if self.search_anchor is None or self.last_yolo_lane is None:
                return
            if now-self.last_yolo_lane<=a.normal_fresh_s:
                return
            if self.last_search_invocation is not None and now-self.last_search_invocation<a.search_interval_s:
                return
            self.last_search_invocation=now
            state,reason=self.state_detail(now)
            if state=='LOST':
                self.require_reacq(now,reason)
            if self.last_strong_time is None or now-self.last_strong_time>.85:
                self.require_reacq(now,'strong_evidence_expired')
            blackout=self.reacq_required
            seed_stale=(self.last_seed_time is None or now-self.last_seed_time>1.5)
            try:
                width_ref=self.trusted_width.reference(now)
                guard=MarkingGuard(image,H,width_ref)
                diagnostics=Counter()
                self.counts['width_reference_available' if width_ref is not None else 'width_reference_unavailable']+=1
                predicted=self.filter.centers(stamp)
                recent_strong=(self.last_strong_time is not None and
                               now-self.last_strong_time<=1.25)
                self.counts['search_attempt']+=1
                lane=None
                source='none'
                # During an extended outage, the last YOLO-centred ROI can
                # be far away from the current line: scan the WHOLE lower BEV.
                if blackout and seed_stale:
                    self.counts['search_global_attempt']+=1
                    lane=search_lower_reacquire(image,self.search_anchor,
                                               min_contrast=a.min_contrast,candidate_guard=guard,diagnostics=diagnostics)
                    if lane is not None:
                        source='global'
                        self.counts['search_global_candidate']+=1
                if lane is None:
                    self.counts['search_lower_attempt']+=1
                    lane=search_lower_lane(image,self.search_anchor,predicted,
                          search_radius=a.search_radius,min_contrast=a.min_contrast,
                          allow_one_boundary=recent_strong and not blackout,candidate_guard=guard,diagnostics=diagnostics)
                    if lane is not None:
                        source='lower'
                if lane is None and not (blackout and seed_stale):
                    # The broader independent search is also useful while
                    # the seed is only beginning to go stale.
                    self.counts['search_global_attempt']+=1
                    lane=search_lower_reacquire(image,self.search_anchor,
                                               min_contrast=a.min_contrast,candidate_guard=guard,diagnostics=diagnostics)
                    if lane is not None:
                        source='global'
                        self.counts['search_global_candidate']+=1
                if lane is None and not seed_stale and not blackout:
                    lane=search_bev_from_seed(image,self.search_anchor,predicted,
                          search_radius=32,min_contrast=10.,candidate_guard=guard,diagnostics=diagnostics)
                    if lane is not None:
                        source='legacy'
                        self.counts['search_legacy_candidate']+=1
            except (cv2.error,ValueError) as ex:
                self.counts['search_exception']+=1
                self.get_logger().warning('V46 search failed: '+str(ex))
                if blackout:self.observe_reacq(None,now,'search_exception')
                return
            if blackout or lane is None:
                self.get_logger().info('V46_SEARCH_DIAG '+json.dumps(dict(monotonic=now, search=dict(diagnostics), marking=dict(guard.counts), width=self.trusted_width.diagnostic(now), selected=source if lane is not None else None)))
            if guard.counts:
                for key,value in guard.counts.items():
                    self.counts['marking_guard_'+key]+=value
                self.get_logger().info('V46_MARKING_GUARD '+json.dumps(dict(
                    monotonic=now, rejected=dict(guard.counts), examples=guard.examples,
                    width_ref=width_ref, selected=None if lane is None else list(lane.centers)),sort_keys=True))
            if lane is None:
                self.counts['search_rejected']+=1
                if blackout:
                    self.observe_reacq(None,now,'no_candidate')
                    self.counts['reacq_no_candidate']+=1
                return
            self.counts['search_kind_'+lane.kind]+=1
            is_dual=lane.kind in ('LOWER_DUAL','GLOBAL_DUAL')
            is_single=lane.kind.startswith('LOWER_SINGLE')
            if is_single and not recent_strong:
                self.counts['search_single_expired']+=1
                if blackout:self.observe_reacq(None,now,'single_expired',source)
                return
            # Reject invalid geometry and recent-seed drift BEFORE counting
            # evidence or changing the filter's measurement state.
            if (self.last_seed is not None and self.last_seed_time is not None and
                    now-self.last_seed_time<=1.5 and
                    any(abs(x-y)>70 for x,y in zip(lane.centers,self.last_seed.centers))):
                self.counts['search_drift_rejected']+=1
                if blackout:self.observe_reacq(None,now,'seed_drift',source)
                return
            raw_result=measure_to_laneinfo(lane)
            if raw_result is None:
                self.counts['search_geometry_rejected']+=1
                if blackout:self.observe_reacq(None,now,'invalid_geometry',source)
                return
            reacquired=False
            if blackout:
                if not is_dual:
                    self.counts['search_reacq_nondual_rejected']+=1
                    self.observe_reacq(None,now,'nondual',source)
                    return
                if not self.observe_reacq(lane,now,'validated_dual',source):
                    self.counts['search_reacq_pending']+=1
                    return
                # The new estimate is exactly the validated observation.
                result=raw_result
                self.filter.initialize(lane.centers,stamp)
                reacquired=True
            else:
                self.reacq.reset()
                if predicted is None:
                    self.counts['search_need_dual_reseed']+=1
                    self.require_reacq(now,'measurement_expired')
                    return
                if not self.filter.update(lane.centers,stamp,
                            measurement_variance=(14. if is_dual else 42.)):
                    self.counts['search_kalman_rejected']+=1
                    return
                kf=self.filter.centers(stamp)
                smoothed=tuple(float(np.clip(x,raw-10,raw+10)) for x,raw in zip(kf,lane.centers))
                corrected=LaneMeasure(smoothed,lane.lefts,lane.rights,lane.widths,lane.quality,
                                      lane.valid_rows,lane.kind)
                result=measure_to_laneinfo(corrected)
                if result is None:
                    self.counts['search_geometry_rejected']+=1
                    return
            self.last_search=now
            self.last_measurement=now
            if is_dual:
                self.search_anchor=lane
                self.last_strong_time=now
                self.counts['search_lower_dual_accepted' if source!='global' else 'search_global_dual_accepted']+=1
            elif is_single:
                self.counts['search_lower_single_accepted']+=1
            if reacquired:
                self.counts['kalman_reacquired']+=1
                self.counts['search_reacq_confirmed']+=1
                self.reacq_event('CONFIRMED',now,source=source,center=lane.centers)
                self.reacq_required=False
                self.reacq.reset()
                self.counts['search_reacq_source_'+source]+=1
                self.log_event('reacq_confirmed',source=source,center=lane.centers,
                               width=lane.widths,quality=lane.quality)
            self.last_candidate=result
            self.last_candidate_time=now
            self.counts['search_accepted']+=1
            if reacquired:
                try:
                    recorder.submit(image,lane,self.filter.x[:3,0],source,now,stamp,
                                    self.counts['search_reacq_confirmed'],now-self.last_yolo_lane)
                except Exception as ex:
                    self.get_logger().warning('V46 visual capture skipped: '+repr(ex))
        def state_detail(self,now):
            state,reason=self.policy.choose_detail(now,self.last_camera,self.last_yolo_lane,
                         self.last_seed_time,self.last_search,self.last_measurement,
                         self.last_candidate_time)
            if self.reacq_required and state!='NORMAL' and state!='LOST':
                return 'LOST','reacquisition_pending'
            return state,reason

        def state(self,now):
            return self.state_detail(now)[0]

        def tick(self):
            now=time.monotonic()
            self.gate_step(now)
            state,reason=self.state_detail(now)
            if state=='LOST':
                self.require_reacq(now,reason)
            if state!=self.last_state or (state=='LOST' and reason!=self.last_reason):
                self.get_logger().info('V43 MODE %s -> %s reason=%s cam_age=%s normal_age=%s seed_age=%s search_age=%s'%(
                    self.last_state,state,reason,
                    round(now-self.last_camera,3) if self.last_camera is not None else 'none',
                    round(now-self.last_yolo_lane,3) if self.last_yolo_lane is not None else 'none',
                    round(now-self.last_seed_time,3) if self.last_seed_time is not None else 'none',
                    round(now-self.last_search,3) if self.last_search is not None else 'none'))
                self.log_event('mode',previous=self.last_state,current=state,reason=reason)
                self.counts['enter_'+state]+=1
                self.counts['reason_'+reason]+=1
                self.last_state=state
                self.last_reason=reason
            if now-self.last_status>=.10:
                status=dict(mode=state,reason=reason,run_mode=a.mode,target=self.target,
                   camera_age_s=round(now-self.last_camera,3) if self.last_camera else None,
                   normal_age_s=round(now-self.last_yolo_lane,3) if self.last_yolo_lane else None,
                   seed_age_s=round(now-self.last_seed_time,3) if self.last_seed_time else None,
                   search_age_s=round(now-self.last_search,3) if self.last_search else None,
                   **self.counts)
                s=String();s.data=json.dumps(status,ensure_ascii=False)
                self.pub_status.publish(s)
                self.last_status=now
            if now-self.last_report>=5.:
                self.get_logger().info('V43_METRIC '+json.dumps(dict(self.counts),sort_keys=True))
                self.last_report=now

    rclpy.init()
    node=Tracker()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        recorder.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()

#!/usr/bin/env python3
"""ROS2 camera-only lane tracker/fallback bridge for Gazebo SOTIF.

Inputs: enhanced camera Image, original YOLO DetectionArray (with header stamp,
segmentation polygon), original LaneInfo, raw MotionCommand, target_lane.
Outputs: lane info for ORIGINAL planner, gated motion command for safe sender,
status JSON. No IMU, odometry, Gazebo truth or hidden map use.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tracking_core import LaneMaskTracker, polygon_to_lane_info
from prediction_core import PredictionCore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera',default='/sotif/lane_tracking_v3/enhanced_image_raw')
    p.add_argument('--fresh-s',type=float,default=0.22)
    p.add_argument('--max-tracking-s',type=float,default=1.25)
    p.add_argument('--max-prediction-s',type=float,default=0.65)
    p.add_argument('--camera-stale-s',type=float,default=0.30)
    p.add_argument('--cmd-stale-s',type=float,default=0.30)
    p.add_argument('--tracking-speed-scale',type=float,default=0.60)
    p.add_argument('--predictive-speed-scale',type=float,default=0.40)
    p.add_argument('--max-lane-step-px',type=float,default=24.)
    p.add_argument('--event-log',type=Path,default=None)
    args=p.parse_args()
    if not 0 < args.fresh_s < args.max_prediction_s < args.max_tracking_s <= 2.0:
        p.error('Expected 0 < fresh < prediction < tracking <= 2 seconds')
    if min(args.camera_stale_s,args.cmd_stale_s,args.max_lane_step_px) <= 0:
        p.error('Positive limits required')
    if any(not 0 < s <= 1 for s in (args.tracking_speed_scale,args.predictive_speed_scale)):
        p.error('Speed scales must be in (0,1]')

    import numpy as np
    import cv2
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from interfaces_pkg.msg import DetectionArray, LaneInfo, TargetPoint, MotionCommand
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    qos=QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.VOLATILE,history=HistoryPolicy.KEEP_LAST)
    target_qos=QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL,history=HistoryPolicy.KEEP_LAST)

    def stamp_s(header):
        return float(header.stamp.sec)+float(header.stamp.nanosec)*1e-9

    class LaneTrackingBridge(Node):
        def __init__(self):
            super().__init__('sotif_lane_tracking_v3_bridge')
            self.cvbridge=CvBridge()
            self.flow=LaneMaskTracker()
            self.predict=PredictionCore(fresh_s=args.fresh_s,max_age_s=args.max_prediction_s)
            self.images=deque(maxlen=45)
            self.last_image_wall=None
            self.last_yolo_target_wall=None
            self.last_lane_wall=None
            self.last_raw=None
            self.last_raw_wall=None
            self.last_mode='STARTUP'
            self.last_lane_published=None
            self.last_fallback_wall=None
            self.last_flow_path_wall=None
            self.flow_pub_count=0
            self.predict_pub_count=0
            self.normal_pub_count=0
            self.rejected_flow_paths=0
            self.last_status_wall=0.
            self.last_heartbeat_wall=time.monotonic()
            self.target_lane='lane2'
            self.event_file=args.event_log
            self.pub_lane=self.create_publisher(LaneInfo,'/sotif/lane_tracking_v3/filtered_lane_info',qos)
            self.pub_motion=self.create_publisher(MotionCommand,'/sotif/lane_tracking_v3/safe_motion_command',qos)
            self.pub_status=self.create_publisher(String,'/sotif/lane_tracking_v3/status',qos)
            self.create_subscription(Image,args.camera,self.on_image,qos)
            self.create_subscription(DetectionArray,'/detections',self.on_detection,qos)
            self.create_subscription(LaneInfo,'/yolov8_lane_info',self.on_lane,qos)
            self.create_subscription(MotionCommand,'/sotif/lane_tracking_v3/raw_motion_command',self.on_command,qos)
            self.create_subscription(String,'/target_lane',self.on_target,target_qos)
            self.create_timer(.05,self.tick)
            self.get_logger().info('LANE_TRACKING_V3 ACTIVE: AdaptiveGamma+CLAHE / YOLO mask / LK optical flow / RANSAC / bounded prediction / command watchdog (NO IMU)')

        def event(self,kind,**kw):
            data={'kind':kind,'wall_s':round(time.monotonic(),4),**kw}
            if self.event_file:
                self.event_file.parent.mkdir(parents=True,exist_ok=True)
                with self.event_file.open('a',encoding='utf-8') as f:
                    f.write(json.dumps(data,ensure_ascii=False)+'\n')

        def on_target(self,msg):
            lane=msg.data.strip()
            if lane not in ('lane1','lane2') or lane==self.target_lane:
                return
            self.target_lane=lane
            self.flow.reset()
            self.predict.reset(lane=lane)
            self.last_lane_wall=None
            self.last_yolo_target_wall=None
            self.last_lane_published=None
            self.last_flow_path_wall=None
            self.event('target_lane_change',lane=lane)
            self.get_logger().warning('TARGET LANE CHANGED to %s (tracker reset)'%lane)

        def on_image(self,msg):
            now=time.monotonic()
            s=stamp_s(msg.header)
            if self.images and s<=self.images[-1][0]:
                return
            try:
                frame=self.cvbridge.imgmsg_to_cv2(msg,desired_encoding='mono8')
            except Exception as exc:
                self.get_logger().warning('IMAGE_CONVERSION_FAIL %s'%exc)
                return
            gray=np.ascontiguousarray(frame)
            self.images.append((s,gray))
            self.last_image_wall=now
            if self.flow.features is not None:
                self.flow.step(gray,s)
            self.maybe_publish_fallback(now)

        def on_detection(self,msg):
            now=time.monotonic()
            best=None
            for d in msg.detections:
                if d.class_name!=self.target_lane or not d.mask.data:
                    continue
                if best is None or d.score>best.score:
                    best=d
            if best is None:
                return
            self.last_yolo_target_wall=now
            polygon=np.array([(p.x,p.y) for p in best.mask.data],dtype=np.float32)
            s=stamp_s(msg.header)
            # Match mask to the camera frame where YOLO actually ran; avoid
            # imposing delayed masks on a newer camera frame.
            if not self.images:
                return
            closest=min(self.images,key=lambda item:abs(item[0]-s))
            if abs(closest[0]-s)>.012:
                self.event('mask_unmatched',delta_s=round(abs(closest[0]-s),4))
                return
            self.flow.seed(closest[1],polygon,closest[0])
            self.last_flow_path_wall=None
            if self.flow.features is not None:
                for ts,gray in tuple(self.images):
                    if ts>closest[0] and self.flow.features is not None:
                        self.flow.step(gray,ts)

        def on_lane(self,msg):
            now=time.monotonic()
            # Geometry validation prevents invalid points from reaching planner.
            raw=[(p.target_x,p.target_y) for p in msg.target_points]
            lane=self.predict.parse(msg.slope,raw)
            if lane is None:
                self.event('invalid_lane_info')
                return
            if not self.predict.add(now,lane):
                # Geometrically valid but discontinuous YOLO observations must
                # still reach the ORIGINAL planner: only reset predictor history.
                # Otherwise a real sharp curve could be suppressed incorrectly.
                self.predict.reset(lane=self.target_lane)
                self.predict.add(now,lane)
                self.event('prediction_history_reset')
            self.last_lane_wall=now
            self.pub_lane.publish(msg)  # untouched baseline path when YOLO works
            self.normal_pub_count+=1
            self.last_lane_published=tuple((float(x),float(y)) for x,y in raw)

        def to_msg(self,slope,points):
            m=LaneInfo()
            m.slope=float(slope)
            for x,y in points:
                t=TargetPoint(); t.target_x=int(round(x)); t.target_y=int(round(y))
                m.target_points.append(t)
            return m

        def _camera_current(self,now):
            return self.last_image_wall is not None and now-self.last_image_wall<=args.camera_stale_s

        def _normal_age(self,now):
            return math.inf if self.last_lane_wall is None else now-self.last_lane_wall

        def _tracking_candidate(self,now):
            return (self.flow.quality.valid and self.flow.features is not None and
                    self.last_yolo_target_wall is not None and
                    now-self.last_yolo_target_wall<=args.max_tracking_s and
                    self._camera_current(now))

        def _tracking_valid(self,now):
            return (self._tracking_candidate(now) and
                    self.last_flow_path_wall is not None and
                    now-self.last_flow_path_wall<=0.22)

        def _predictive_valid(self,now):
            return self._camera_current(now) and self.predict.prediction(now) is not None

        def mode(self,now):
            if not self._camera_current(now):
                return 'EXPIRED' if self.last_lane_wall is not None else 'STARTUP'
            if self._normal_age(now)<=args.fresh_s:
                return 'NORMAL'
            if self._tracking_valid(now):
                return 'TRACKING'
            if self._predictive_valid(now):
                return 'PREDICTIVE'
            return 'EXPIRED' if self.last_lane_wall is not None else 'STARTUP'

        def maybe_publish_fallback(self,now):
            if self.last_fallback_wall is not None and now-self.last_fallback_wall<0.085:
                return
            if self._normal_age(now)<=args.fresh_s or not self._camera_current(now):
                return
            if self._tracking_candidate(now):
                lane=polygon_to_lane_info(self.flow.gray.shape,self.flow.polygon)
                if lane is None:
                    self.last_flow_path_wall=None
                    self.rejected_flow_paths+=1
                else:
                    slope,points=lane
                    if self.last_lane_published is not None:
                        new=[]
                        for (x,y),(px,_) in zip(points,self.last_lane_published):
                            # Bound abrupt path changes (steering slew protection).
                            xx=max(px-args.max_lane_step_px,min(px+args.max_lane_step_px,x))
                            new.append((xx,y))
                        points=tuple(new)
                    self.pub_lane.publish(self.to_msg(slope,points))
                    self.last_lane_published=points
                    self.flow_pub_count+=1
                    self.last_flow_path_wall=now
                    self.last_fallback_wall=now
            if not self._tracking_valid(now) and self._predictive_valid(now):
                pred=self.predict.prediction(now)
                if pred is not None:
                    self.pub_lane.publish(self.to_msg(pred.slope,pred.points))
                    self.last_lane_published=pred.points
                    self.predict_pub_count+=1
                    self.last_fallback_wall=now

        def on_command(self,msg):
            self.last_raw=(msg.steering,msg.left_speed,msg.right_speed)
            self.last_raw_wall=time.monotonic()
            self.publish_motion(self.last_raw_wall)

        def publish_motion(self,now):
            mode=self.mode(now)
            raw=self.last_raw if self.last_raw_wall is not None and now-self.last_raw_wall<=args.cmd_stale_s else None
            cmd=MotionCommand()
            if raw is not None and mode in ('NORMAL','TRACKING','PREDICTIVE'):
                try:
                    values=[float(v) for v in raw]
                    if all(math.isfinite(v) for v in values):
                        scale={'NORMAL':1.0,'TRACKING':args.tracking_speed_scale,
                               'PREDICTIVE':args.predictive_speed_scale}[mode]
                        cmd.steering=int(round(max(-7,min(7,values[0]))))
                        cmd.left_speed=int(round(max(-255,min(255,values[1]))*scale))
                        cmd.right_speed=int(round(max(-255,min(255,values[2]))*scale))
                except (ValueError,TypeError):
                    pass
            self.pub_motion.publish(cmd)
            if mode!=self.last_mode:
                self.get_logger().warning('Lane mode %s -> %s'%(self.last_mode,mode))
                self.event('mode',previous=self.last_mode,current=mode,
                           normal_age_s=round(self._normal_age(now),3) if self.last_lane_wall else None,
                           optical_inliers=self.flow.quality.inliers)
                self.last_mode=mode
            return mode

        def tick(self):
            now=time.monotonic()
            self.maybe_publish_fallback(now)
            mode=self.publish_motion(now)
            if now-self.last_status_wall>=.15:
                status={
                    'mode':mode,'target_lane':self.target_lane,
                    'normal_lane_age_s':None if self.last_lane_wall is None else round(self._normal_age(now),3),
                    'camera_age_s':None if self.last_image_wall is None else round(now-self.last_image_wall,3),
                    'last_yolo_target_age_s':None if self.last_yolo_target_wall is None else round(now-self.last_yolo_target_wall,3),
                    'flow_inliers':self.flow.quality.inliers,
                    'flow_ratio':round(self.flow.quality.inlier_ratio,3),
                    'flow_reason':self.flow.quality.reason,
                    'normal_publishes':self.normal_pub_count,
                    'tracking_publishes':self.flow_pub_count,
                    'predictive_publishes':self.predict_pub_count,
                    'rejected_flow_paths':self.rejected_flow_paths}
                m=String();m.data=json.dumps(status)
                self.pub_status.publish(m)
                self.last_status_wall=now
            if now-self.last_heartbeat_wall>=5.0:
                self.get_logger().info('LANE_TRACK_V2 mode=%s normal=%d optical=%d predict=%d flow_inliers=%d flow_reason=%s'%(mode,self.normal_pub_count,self.flow_pub_count,self.predict_pub_count,self.flow.quality.inliers,self.flow.quality.reason))
                self.last_heartbeat_wall=now

    rclpy.init()
    node=LaneTrackingBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub_motion.publish(MotionCommand())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__':
    main()

"""Strict P3D world/base_link -> Gazebo world/chassis conversion (no ROS dependency)."""
import math
import numpy as np
from vehicle_geometry import pose_matrix


def quaternion_matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError('Invalid quaternion')
    x, y, z, w = q/norm
    t = np.eye(4)
    t[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                 [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    return t, (q/norm).tolist()


def matrix_quaternion(t):
    # Stable for rotations near pi as well as identity; output order x,y,z,w.
    r = t[:3, :3]
    k = np.array([[r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
                  [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
                  [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
                  [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]])/3
    _, vectors = np.linalg.eigh(k)
    q = vectors[:, -1]
    return (q if q[3] >= 0 else -q).tolist()


def rpy(t):
    r = t[:3, :3]
    return (math.atan2(r[2,1], r[2,2]), math.asin(float(np.clip(-r[2,0], -1, 1))),
            math.atan2(r[1,0], r[0,0]))


def convert_pose(geometry, frame, child, position, quaternion):
    if (frame, child) != ('world', 'base_link'):
        raise ValueError(f'Unsupported frames {frame!r}/{child!r}; expected world/base_link')
    if not np.isfinite(position).all():
        raise ValueError('Nonfinite position')
    reported, normalized = quaternion_matrix(quaternion)
    reported[:3, 3] = position
    fixed = pose_matrix(geometry['base_link_pose_model_xyzrpy'])
    chassis = reported@np.linalg.inv(fixed)
    roll, pitch, yaw = rpy(chassis)
    if max(abs(roll), abs(pitch)) > .1:
        raise ValueError('Chassis tilt exceeds static geometry limit (0.1 rad)')
    return chassis, {'reported_pose': {'position_xyz_m': list(position),
                                     'quaternion_xyzw': list(quaternion),
                                     'normalized_quaternion_xyzw': normalized},
                     'roll_rad': roll, 'pitch_rad': pitch,
                     'conversion': 'T_world_chassis = T_world_base_link @ inverse(T_chassis_base_link)'}


class OdometryHandler:
    """Shared by the actual ROS callback and direct nav_msgs tests."""
    def __init__(self, core, sample_period=.1, alignment_check=None):
        self.core, self.sample_period = core, sample_period
        self.alignment_check = alignment_check
        self.accepted = self.rejected = self.skipped = self.epoch = 0
        self.last_stamp = None
        self.last_sample = -math.inf
        self.last_error = None
        self.last_clock_stamp = None
        self.rejection_reasons = {}

    def receive_clock(self, stamp):
        """Observe rollback even if no odometry was delivered during the reset."""
        if not math.isfinite(stamp):
            raise ValueError('Nonfinite simulation clock')
        rollback = self.last_clock_stamp is not None and stamp < self.last_clock_stamp
        self.last_clock_stamp = stamp
        if rollback:
            self.epoch += 1
            self.last_stamp = None
            self.last_sample = -math.inf
            self.core.tracker.reset()
            self.core.tracker.previous_status = None
        return rollback

    def receive(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            t, metadata = convert_pose(self.core.geometry, msg.header.frame_id, msg.child_frame_id,
                                      [p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
            stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            if not math.isfinite(stamp) or not 0 <= msg.header.stamp.nanosec < 1000000000:
                raise ValueError('Invalid timestamp')
        except ValueError as error:
            self.rejected += 1
            self.last_error = str(error)
            self.rejection_reasons[self.last_error] = self.rejection_reasons.get(self.last_error, 0)+1
            self.core.tracker.reset()
            self.core.tracker.previous_status = None
            return None
        self.accepted += 1
        self.last_error = None
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.epoch += 1
            self.last_sample = -math.inf
        self.last_stamp = stamp
        result = self.core.evaluate_world_matrix(t)
        result.update(metadata, stamp_s=stamp, epoch=self.epoch, frame=msg.header.frame_id, child=msg.child_frame_id)
        if self.alignment_check is not None:
            self.alignment_check(result)
        self.core.tracker.update(result, stamp, self.epoch)
        if stamp-self.last_sample < self.sample_period and not result['departure_update']:
            self.skipped += 1
            return None
        self.last_sample = stamp
        return result

    def summary(self):
        return dict(accepted_odometry_messages=self.accepted, rejected_odometry_messages=self.rejected,
                    rejected_messages=self.rejected, skipped_odometry_messages=self.skipped,
                    rejection_reasons=self.rejection_reasons, epochs=self.epoch+1)

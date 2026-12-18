"""Independent forward kinematics oracle, inverse conversion and ROS message handling."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_utils import load_json, world_to_pixel
from vehicle_geometry import pose_matrix, world_geometry
from odometry import convert_pose, matrix_quaternion, quaternion_matrix, OdometryHandler
from monitor_core import Monitor

HERE = Path(__file__).resolve().parents[1]


class OdometryTransforms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_json(HERE/'data/vehicle_geometry.json')
        cls.m = load_json(HERE/'data/lane_boundaries.json')
        cls.fixed = pose_matrix([-.03203, -2.29584, .02306, 0, 0, -1.5708])

    def test_fixed_transform_and_inverse(self):
        np.testing.assert_allclose(self.g['odom']['chassis_to_base_link_matrix'], self.fixed)
        np.testing.assert_allclose(self.fixed@self.g['odom']['base_link_to_chassis_matrix'], np.eye(4), atol=1e-14)

    def test_position_yaw_and_all_four_wheels(self):
        centers = {'front_left_wheel': [.759998,-1.41,.3],
                   'front_right_wheel': [-.760002,-1.41,.3],
                   'rear_left_wheel': [.785999,1.45,.3],
                   'rear_right_wheel': [-.785995,1.45,.3]}
        for yaw in (0, math.pi/2, -math.pi/2, math.pi-1e-9, -2.4):
            with self.subTest(yaw=yaw):
                chassis = pose_matrix([3, -8, .12, .03, -.04, yaw])
                base = chassis@self.fixed  # independent forward chain
                t, metadata = convert_pose(self.g, 'world', 'base_link', base[:3,3], matrix_quaternion(base))
                np.testing.assert_allclose(t, chassis, atol=1e-13)
                result = Monitor(self.m,self.g).evaluate_world_matrix(t)
                self.assertAlmostEqual(result['world_pose']['yaw_rad'], yaw)
                qmatrix, _ = quaternion_matrix(result['world_pose']['quaternion_xyzw'])
                np.testing.assert_allclose(qmatrix[:3,:3], chassis[:3,:3], atol=1e-13)
                self.assertEqual(set(result['wheels']), set(centers))
                for name, center in centers.items():
                    expected = (chassis@np.r_[center,1])[:3]
                    np.testing.assert_allclose(result['wheels'][name]['center_world_xyz_m'], expected, atol=1e-13)
                    np.testing.assert_allclose(result['wheels'][name]['center'], expected[:2], atol=1e-13)

    def test_reported_identity_is_rotated_chassis(self):
        t, _ = convert_pose(self.g,'world','base_link',[0,0,0],[0,0,0,1])
        np.testing.assert_allclose(t, np.linalg.inv(self.fixed), atol=1e-13)
        self.assertAlmostEqual(math.atan2(t[1,0], t[0,0]),1.5708)
        self.assertGreater(abs(t[0,3]),2.29)

    def test_quaternion_normalization_and_sign(self):
        t1, _ = convert_pose(self.g,'world','base_link',[1,2,3],[0,0,0,5])
        t2, _ = convert_pose(self.g,'world','base_link',[1,2,3],[0,0,0,-2])
        np.testing.assert_allclose(t1,t2)

    def test_reject_unsupported_and_invalid(self):
        for frame,child in [('odom','chassis'),('world','chassis'),('map','base_link'),('world','unknown')]:
            with self.assertRaises(ValueError):
                convert_pose(self.g,frame,child,[0,0,0],[0,0,0,1])
        for pos,q in [([math.nan,0,0],[0,0,0,1]),([0,0,0],[0,0,0,0]),
                      ([0,0,0],[0,0,math.inf,1]),([0,0,0],[math.sin(.2),0,0,math.cos(.2)])]:
            with self.assertRaises(ValueError):
                convert_pose(self.g,'world','base_link',pos,q)

    def test_world_track_projection_independent_landmarks(self):
        # Gazebo unit_plane UVs: local_x = (u+.5)*W/w-W/2, local_y=H/2-(v+.5)*H/h.
        # Explicit world rotation 1.57, not pi/2; includes off-center landmarks.
        w,h = 1181,885
        for u,v in [(-.5,-.5),(w-.5,h-.5),(w/2-.5,h/2-.5),(180,220),(900,700)]:
            lx,ly = (u+.5)*53.83/w-53.83/2, 40.473/2-(v+.5)*40.473/h
            c,s = math.cos(1.57),math.sin(1.57)
            world = [c*lx-s*ly,s*lx+c*ly]
            np.testing.assert_allclose(world_to_pixel([world],self.m)[0],[u,v],atol=1e-10)

    def test_transformed_pose_preserves_boundary_distances(self):
        chassis = pose_matrix([-2.55,-22.7,.1,0,0,.2])
        base = chassis@self.fixed
        t,_ = convert_pose(self.g,'world','base_link',base[:3,3],matrix_quaternion(base))
        core=Monitor(self.m,self.g)
        converted, direct = core.evaluate_world_matrix(t),core.evaluate_world_matrix(chassis)
        for name in direct['wheels']:
            for boundary in ('outer','inner','center'):
                self.assertAlmostEqual(converted['wheels'][name]['boundaries'][boundary]['projected_clearance_m'],
                                       direct['wheels'][name]['boundaries'][boundary]['projected_clearance_m'],places=12)
        self.assertFalse(converted['verified_boundary_violation'])

    def test_real_ros_message_and_counts(self):
        try:
            from nav_msgs.msg import Odometry
        except ImportError:
            self.skipTest('Source /opt/ros/humble/setup.bash for actual nav_msgs test')
        msg=Odometry()
        msg.header.frame_id='world'
        msg.child_frame_id='base_link'
        chassis=pose_matrix([-2.55,-22.7,.1,0,0,0])
        base=chassis@self.fixed
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        p.x,p.y,p.z=map(float,base[:3,3])
        q.x,q.y,q.z,q.w=matrix_quaternion(base)
        handler=OdometryHandler(Monitor(self.m,self.g))
        msg.header.stamp.sec=10
        result=handler.receive(msg)
        self.assertIsNotNone(result)
        self.assertEqual(len(result['wheels']),4)
        self.assertAlmostEqual(result['world_pose']['x_m'],-2.55)
        self.assertAlmostEqual(result['world_pose']['y_m'],-22.7)
        self.assertIsNone(handler.receive(msg))
        msg.header.stamp.sec=1
        self.assertEqual(handler.receive(msg)['epoch'],1)
        msg.header.frame_id='odom'
        self.assertIsNone(handler.receive(msg))
        self.assertEqual(handler.accepted,3)
        self.assertEqual(handler.rejected,1)
        self.assertEqual(handler.skipped,1)


if __name__=='__main__':
    unittest.main()

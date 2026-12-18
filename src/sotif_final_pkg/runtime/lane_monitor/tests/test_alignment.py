"""Independent hand-computed transforms and runtime alignment gate regression tests."""
import copy
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from alignment_diagnostics import RuntimeAlignment, audit_map, forward_xy, pose_error, static_report
from map_utils import load_json, world_to_pixel
from vehicle_geometry import pose_matrix
from monitor_core import Monitor
from odometry import convert_pose, matrix_quaternion, OdometryHandler
from lane_monitor_node import render

HERE=Path(__file__).resolve().parents[1]


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load_json(HERE/'data/lane_boundaries.json')
        cls.g=load_json(HERE/'data/vehicle_geometry.json')

    def analytic_sample(self,x,y,yaw,stamp=1.):
        # Hand-written planar oracle: the translation rotates in CHASSIS axes.
        c,s=math.cos(yaw),math.sin(yaw)
        bx=x+c*(-.03203)-s*(-2.29584)
        by=y+s*(-.03203)+c*(-2.29584)
        base_yaw=yaw-1.5708
        quaternion=[0,0,math.sin(base_yaw/2),math.cos(base_yaw/2)]
        chassis,metadata=convert_pose(self.g,'world','base_link',[bx,by,.12306],quaternion)
        result=Monitor(self.m,self.g).evaluate_world_matrix(chassis)
        result.update(metadata,stamp_s=stamp)
        truth=pose_matrix([x,y,.1,0,0,yaw])
        base=pose_matrix([bx,by,.12306,0,0,base_yaw])
        links={'ego_vehicle::chassis':truth, 'ego_vehicle::base_link':base}
        for name,wheel in self.g['wheels'].items():
            a,b,z=wheel['center_model_xyz']
            point=np.eye(4); point[:3,3]=[x+c*a-s*b,y+s*a+c*b,.1+z]
            links['ego_vehicle::'+name]=point
        return result,truth,links

    def feed(self,checker,x,y,yaw,stamp):
        result,truth,links=self.analytic_sample(x,y,yaw,stamp)
        checker.receive('model',['ego_vehicle'],[truth],stamp)
        checker.receive('link',list(links),list(links.values()),stamp)
        return checker.check(result)

    def test_three_origins_headings_and_wheels_with_hand_oracle(self):
        for x,y,yaw in [(-2.55,-22.7,1.563693),(16,-3,-3.04),(-13,17,-.6)]:
            r,truth,links=self.analytic_sample(x,y,yaw)
            np.testing.assert_allclose([r['world_pose'][k] for k in ('x_m','y_m','z_m')],[x,y,.1],atol=1e-13)
            np.testing.assert_allclose(r['world_pose']['forward_world_xy'],[math.sin(yaw),-math.cos(yaw)],atol=1e-13)
            for name,wheel in r['wheels'].items():
                np.testing.assert_allclose(wheel['center_world_xyz_m'],links['ego_vehicle::'+name][:3,3],atol=1e-13)
            self.assertLess(pose_error(truth,truth)['rotation_error_rad'],1e-14)

    def test_forward_not_chassis_x_axis(self):
        for yaw,expected in [(0,[0,-1]),(math.pi/2,[1,0]),(math.pi,[0,1]),(-math.pi/2,[-1,0])]:
            np.testing.assert_allclose(forward_xy(pose_matrix([0,0,0,0,0,yaw])),expected,atol=1e-14)

    def test_ground_audit_and_reject_self_consistent_wrong_affine(self):
        audit=audit_map(self.m)
        self.assertEqual(audit['status'],'STATIC_CONSISTENT')
        self.assertLess(audit['max_world_error_m'],1e-12)
        self.assertLess(audit['max_pixel_error_px'],1e-10)
        corrupt=copy.deepcopy(self.m)
        corrupt['pixel_to_world']['matrix'][0][2]+=1
        # Moving all boundaries too would pass the old self-consistency check.
        for boundary in corrupt['boundaries'].values():
            for point in boundary['world_xy_m']: point[0]+=1
        self.assertEqual(audit_map(corrupt)['status'],'UNKNOWN')
        self.assertAlmostEqual(audit_map(corrupt)['max_world_error_m'],1.)

    def test_no_verification_without_three_separated_points(self):
        checker=RuntimeAlignment()
        for stamp in (1.,1.1,1.2):
            self.assertEqual(self.feed(checker,0,0,0,stamp)['status'],'UNKNOWN')
        self.assertEqual(self.feed(checker,10,0,1.,2.)['status'],'UNKNOWN')
        result=self.feed(checker,-10,10,-2.,3.)
        self.assertEqual(result['status'],'VERIFIED')
        self.assertEqual(len(result['comparisons']),7)
        self.assertLess(max(e['position_error_m'] for e in result['comparisons'].values()),1e-12)

    def test_mismatch_stale_missing_and_clock_reset_are_unknown(self):
        checker=RuntimeAlignment()
        self.feed(checker,0,0,0,1.)
        self.feed(checker,10,0,1.,2.)
        self.feed(checker,-10,10,-2.,3.)
        r,truth,links=self.analytic_sample(-10,10,-2.,3.1)
        self.assertEqual(checker.check(r)['status'],'UNKNOWN')
        truth=truth.copy(); truth[0,3]+=1
        checker.receive('model',['ego_vehicle'],[truth],3.1)
        checker.receive('link',list(links),list(links.values()),3.1)
        output=checker.check(r)
        self.assertEqual(output['status'],'UNKNOWN')
        self.assertAlmostEqual(output['comparisons']['ego_vehicle']['position_error_m'],1.)
        self.assertFalse(checker.locations)
        self.assertEqual(self.feed(checker,0,0,0,.5)['separated_locations'],1)

    def test_bad_orientation_and_wrong_origin_cannot_certify(self):
        for kind in ('rotation','origin','missing_wheel'):
            checker=RuntimeAlignment()
            for i,(x,y) in enumerate([(0,0),(10,0),(0,10)],1):
                r,truth,links=self.analytic_sample(x,y,0,float(i))
                if kind=='rotation': links['ego_vehicle::chassis']=pose_matrix([x,y,.1,0,0,.1])
                if kind=='origin': links['ego_vehicle::base_link']=truth
                if kind=='missing_wheel': links.pop('ego_vehicle::front_left_wheel')
                checker.receive('model',['ego_vehicle'],[truth],float(i))
                checker.receive('link',list(links),list(links.values()),float(i))
                self.assertEqual(checker.check(r)['status'],'UNKNOWN')

    def test_no_clock_is_not_alignment_evidence(self):
        checker=RuntimeAlignment()
        r,truth,links=self.analytic_sample(0,0,0,0.)
        checker.receive('model',['ego_vehicle'],[truth],0.)
        checker.receive('link',list(links),list(links.values()),0.)
        self.assertEqual(checker.check(r)['status'],'UNKNOWN')

    def test_diagnostic_raw_chassis_and_wheel_markers(self):
        r,_,_=self.analytic_sample(0,0,0)
        normal=render(self.m,r)
        diagnostic=render(self.m,r,diagnostic=True)
        self.assertFalse(np.array_equal(normal,diagnostic))
        for color in ([255,0,255],[255,255,0],[0,255,255],[0,255,0],[255,100,200],[0,150,255]):
            self.assertTrue(np.any(np.all(diagnostic==color,axis=2)),str(color))
        origin=np.array([0.,0.]); endpoint=origin+np.array([0.,-2.])
        pixels=world_to_pixel([origin,endpoint],self.m)
        # World -Y runs toward decreasing U for this plane's 1.57 rotation.
        self.assertLess(pixels[1,0],pixels[0,0])

    def test_live_alignment_gate_runs_before_failure_timer(self):
        validation=dict(lane2_band='outer_band', **{key:dict(verified=True,evidence='synthetic oracle')
            for key in ('lane_identity','lane_region','geometry','alignment')})
        core=Monitor(self.m,self.g,validation=validation)
        checker=RuntimeAlignment()
        def gate(result):
            if checker.check(result)['status'] != 'VERIFIED':
                result['verification_errors'].append('Live alignment UNKNOWN')
        handler=OdometryHandler(core,alignment_check=gate)
        r,_,_=self.analytic_sample(100,100,0)
        raw=r['reported_pose']
        for i in range(7):
            msg=SimpleNamespace(header=SimpleNamespace(frame_id='world',stamp=SimpleNamespace(sec=1,nanosec=i*100000000)),
                child_frame_id='base_link',pose=SimpleNamespace(pose=SimpleNamespace(
                    position=SimpleNamespace(**dict(zip(('x','y','z'),raw['position_xyz_m']))),
                    orientation=SimpleNamespace(**dict(zip(('x','y','z','w'),raw['quaternion_xyzw']))))))
            output=handler.receive(msg)
            self.assertEqual(output['evaluation'],'UNKNOWN')
        self.assertFalse(core.tracker.events)

    def test_static_report_never_claims_live_alignment(self):
        report=static_report(self.m,self.g)
        self.assertEqual(report['evaluation'],'UNKNOWN')
        self.assertIsNone(report['live_position_error_m'])
        self.assertFalse(report['live_gazebo_verified'])
        self.assertEqual(len(report['synthetic_pose_checks']),3)


if __name__=='__main__': unittest.main()

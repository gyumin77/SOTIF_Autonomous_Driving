"""Analytic lane2 regions and simulation-time episode regression tests."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from departure import DepartureTracker, WHEELS
from monitor_core import Monitor
from lane_monitor_node import Recorder, render
from map_utils import load_json, sha256
from odometry import OdometryHandler, matrix_quaternion
from vehicle_geometry import pose_matrix

HERE = Path(__file__).resolve().parents[1]


def verified(band='outer_band'):
    return dict(lane2_band=band, **{key: dict(verified=True, evidence='synthetic test oracle')
                for key in ('lane_identity', 'lane_region', 'geometry', 'alignment')})


def sample(n=4, unknown=False):
    return dict(lane2_wheel_states={v: 'OUTSIDE' if i < n else 'INTERSECTS' for i,v in enumerate(WHEELS.values())},
                verification_errors=['unverified'] if unknown else [],
                world_pose=dict(x_m=12., y_m=0., yaw_rad=0.), wheels={})


class Timing(unittest.TestCase):
    def test_partial_wheel_departures_warn_without_failure(self):
        tracker = DepartureTracker()
        for n in (1,2,3):
            for stamp in np.arange(0, 1, .1):
                result = tracker.update(sample(n), float(stamp))
                self.assertEqual(result['evaluation'], 'WARNING')
                self.assertTrue(result['warning'])
        self.assertEqual(tracker.events, [])

    def test_threshold_episode_and_return(self):
        t = DepartureTracker()
        for stamp in (10.,10.1,10.299):
            self.assertEqual(t.update(sample(), stamp)['evaluation'], 'PENDING')
        self.assertEqual(t.update(sample(),10.3)['evaluation'], 'FAILURE')
        for stamp in (10.4,10.5,10.6):
            t.update(sample(),stamp)
        self.assertEqual(len(t.events),1)
        self.assertAlmostEqual(t.events[0]['duration_s'],.6)
        t.update(sample(3),10.7)
        self.assertEqual(t.events[0]['end_reason'],'wheel_return')
        for stamp in (10.8,10.9,11.,11.1):
            t.update(sample(),stamp)
        self.assertEqual(len(t.events),2)

    def test_brief_return_resets_timer(self):
        t=DepartureTracker()
        for stamp in (0,.1,.2): t.update(sample(),stamp)
        t.update(sample(3),.21)
        for stamp in (.22,.32,.42): t.update(sample(),stamp)
        self.assertFalse(t.events)
        self.assertEqual(t.update(sample(),.52)['evaluation'],'FAILURE')

    def test_configurable_simulation_threshold_duplicates_and_gap(self):
        t=DepartureTracker(.5)
        for stamp in (0,0,.1,.2,.3,.4): t.update(sample(),stamp)
        self.assertFalse(t.events)
        t.update(sample(),.5)
        self.assertEqual(len(t.events),1)
        self.assertEqual(t.update(sample(),1.)['evaluation'],'UNKNOWN')
        for stamp in (1.1,1.2,1.3,1.4,1.5): t.update(sample(),stamp)
        self.assertEqual(len(t.events),1)
        t.update(sample(0),1.6)
        self.assertEqual(t.update(sample(),1.7)['evaluation'],'PENDING')

    def test_unknown_and_epoch_reset(self):
        t=DepartureTracker()
        for stamp in (0,.1,.2): t.update(sample(),stamp)
        t.update(sample(unknown=True),.25)
        for stamp in (.3,.4,.5): t.update(sample(),stamp)
        self.assertFalse(t.events)
        t.update(sample(),.6)
        self.assertEqual(len(t.events),1)
        t.update(sample(),0,1)
        for stamp in (.1,.2,.3): t.update(sample(),stamp,1)
        self.assertEqual(len(t.events),2)

    def test_invalid_configuration(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): DepartureTracker(value)


class Region(unittest.TestCase):
    def setUp(self):
        def square(a): return [[-a,-a],[a,-a],[a,a],[-a,a]]
        self.m = {'boundaries': {n: dict(world_xy_m=square(a), marking_width_m=.2,
            uncertainty_m=0., direct_white_support=[True]*4) for n,a in [('outer',10),('center',7),('inner',4)]}}
        self.g = dict(wheels={name: dict(center_model_xyz=[0,0,0], collision_radius_m=.3) for name in WHEELS},
                      conservative_hull_model_xy=square(.3))

    def evaluate(self,x,y=0,band='outer_band'):
        return Monitor(self.m,self.g,validation=verified(band)).evaluate(x,y,0)

    def test_full_disk_overlap_tangent_and_hole(self):
        for x, expected in [(8,'INTERSECTS'),(10.2,'INTERSECTS'),(10.3,'INTERSECTS'),
                            (10.31,'OUTSIDE'),(6.8,'INTERSECTS'),(6.69,'OUTSIDE')]:
            with self.subTest(x=x):
                self.assertEqual(self.evaluate(x)['lane2_wheel_states']['FL'],expected)
        # Corner: distance to full segment, not axis-aligned bounding box.
        self.assertEqual(self.evaluate(10.22,10.22)['lane2_wheel_states']['FL'],'OUTSIDE')

    def test_identity_not_inferred_from_diagnostic_band(self):
        core=Monitor(self.m,self.g,'outer_band')
        r=core.evaluate(12,0,0)
        self.assertEqual(core.tracker.update(r,0)['evaluation'],'UNKNOWN')
        self.assertEqual(self.evaluate(8,band='inner_band')['lane2_wheel_states']['FL'],'OUTSIDE')

    def test_each_verification_required(self):
        for key in ('lane_identity','lane_region','geometry','alignment'):
            v=verified(); v[key]['verified']=False
            core=Monitor(self.m,self.g,validation=v)
            for stamp in (0,.1,.2,.3): r=core.tracker.update(core.evaluate(12,0,0),stamp)
            self.assertEqual(r['evaluation'],'UNKNOWN')
            self.assertFalse(core.tracker.events)

    def test_uncertainty_does_not_create_false_failure(self):
        self.m['boundaries']['outer']['uncertainty_m']=.1
        self.assertEqual(self.evaluate(10.35)['lane2_wheel_states']['FL'],'INTERSECTS')

    def test_nonrigid_or_nonfinite_matrix_rejected(self):
        for matrix in (np.zeros((4,4)),np.full((4,4),float('nan'))):
            with self.assertRaises(ValueError): Monitor(self.m,self.g).evaluate_world_matrix(matrix)


class Integration(unittest.TestCase):
    def test_cli_synthetic_confirmation_and_hash_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            poses=[dict(x=100,y=100,yaw=0,stamp_s=i*.1,
                        evidence=[dict(topic='/detections',payload={'frame':i})]) for i in range(7)]
            (root/'poses.json').write_text(json.dumps(poses))
            validation=verified()
            validation.update(map_sha256=sha256(HERE/'data/lane_boundaries.json'),
                              geometry_sha256=sha256(HERE/'data/vehicle_geometry.json'))
            (root/'validation.json').write_text(json.dumps(validation))
            command=[sys.executable,str(HERE/'lane_monitor_node.py'),'--criterion','lane2','--replay',str(root/'poses.json'),
                     '--validation',str(root/'validation.json')]
            subprocess.run(command+['--output',str(root/'confirmed')],check=True,capture_output=True)
            events=json.loads((root/'confirmed/failures.json').read_text())
            self.assertEqual(len(events),1)
            self.assertAlmostEqual(events[0]['failure_stamp_s'],.3)
            self.assertAlmostEqual(events[0]['duration_s'],.6)
            self.assertEqual(events[0]['evidence_sequences'],list(range(1,8)))
            summary=json.loads((root/'confirmed/summary.json').read_text())
            self.assertEqual(summary['confirmed_failure_events'],1)
            self.assertEqual(summary['evaluation'],'FAILURE')
            validation['map_sha256']='wrong'
            (root/'validation.json').write_text(json.dumps(validation))
            subprocess.run(command+['--output',str(root/'unknown')],check=True,capture_output=True)
            summary=json.loads((root/'unknown/summary.json').read_text())
            self.assertEqual(summary['evaluation'],'UNKNOWN')
            self.assertEqual(summary['confirmed_failure_events'],0)

    def test_records_markers_evidence_and_unknown_assets(self):
        m=load_json(HERE/'data/lane_boundaries.json'); g=load_json(HERE/'data/vehicle_geometry.json')
        core=Monitor(m,g)
        tracker=DepartureTracker()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'run'
            args=SimpleNamespace(map=HERE/'data/lane_boundaries.json',geometry=HERE/'data/vehicle_geometry.json')
            recorder=Recorder(path,m,g,args,tracker)
            recorder.failures.evidence('/detections','DetectionArray',{'detections':[]},0,0)
            for stamp in (0,.1,.2,.3,.4):
                r=core.evaluate(0,0,0)
                r.update(sample(), stamp_s=stamp, epoch=0, frame='world',child='base_link')
                # Keep actual wheels for logging, replace only evaluator inputs.
                r['wheels']=core.evaluate(0,0,0)['wheels']
                tracker.update(r,stamp)
                recorder.record(r)
            recorder.failures.evidence('/path_planning_result','PathPlanningResult',{'x_points':[1]},.5,0)
            tracker.update(sample(3),.5)
            recorder.close()
            events=json.loads((path/'failures.json').read_text())
            self.assertEqual(len(events),1)
            self.assertEqual(events[0]['evidence_sequences'],[1,2])
            self.assertEqual(events[0]['root_cause'],'UNDETERMINED')
            self.assertEqual(set(events[0]['wheel_states']),{'FL','FR','RL','RR'})
            with (path/'failures.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertAlmostEqual(float(rows[0]['failure_stamp_s']),.3)
            self.assertAlmostEqual(float(rows[0]['duration_s']),.4)
            image=render(m,failures=events)
            self.assertTrue(np.any(np.all(image==[0,0,255],axis=2)))
            self.assertFalse(np.array_equal(image,render(m)))
        self.assertEqual(core.tracker.update(core.evaluate(100,100,0),0)['evaluation'],'UNKNOWN')

    def test_return_between_recording_samples_breaks_timer(self):
        m=load_json(HERE/'data/lane_boundaries.json'); g=load_json(HERE/'data/vehicle_geometry.json')
        core=Monitor(m,g)
        # Exact analytic states isolate callback timing from the texture map.
        state=[4]
        core.evaluate_world_matrix=lambda matrix: sample(state[0])
        handler=OdometryHandler(core,sample_period=1.)
        def receive(stamp):
            msg=SimpleNamespace(header=SimpleNamespace(frame_id='world',stamp=SimpleNamespace(sec=0,nanosec=round(stamp*1e9))),
                child_frame_id='base_link',pose=SimpleNamespace(pose=SimpleNamespace(
                position=SimpleNamespace(x=0,y=0,z=0),orientation=SimpleNamespace(x=0,y=0,z=0,w=1))))
            return handler.receive(msg)
        for stamp in (0,.1,.2): receive(stamp)
        state[0]=3; receive(.21)
        state[0]=4
        for stamp in (.22,.32,.42): receive(stamp)
        self.assertFalse(core.tracker.events)
        receive(.52)
        self.assertEqual(len(core.tracker.events),1)


if __name__=='__main__': unittest.main()

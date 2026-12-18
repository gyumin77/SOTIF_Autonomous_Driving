"""Exercise the exact subscription method through Humble's one-message API."""
import asyncio
import inspect
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lane_monitor_node import OdometrySubscriptionCallback
from monitor_core import Monitor
from odometry import OdometryHandler, matrix_quaternion
from vehicle_geometry import pose_matrix
from map_utils import load_json
try:
    from nav_msgs.msg import Odometry
    from rclpy.executors import Executor
except ImportError:
    Odometry = Executor = None

HERE = Path(__file__).resolve().parents[1]


class CallbackHarness(OdometrySubscriptionCallback):
    def __init__(self, diagnostic=True):
        geometry=load_json(HERE/'data/vehicle_geometry.json')
        validation=dict(lane2_band='outer_band', **{name:dict(verified=True,evidence='synthetic regression oracle')
            for name in ('lane_identity','lane_region','geometry','alignment')})
        self.core=Monitor(load_json(HERE/'data/lane_boundaries.json'), geometry, validation=validation)
        self.handler=OdometryHandler(self.core, sample_period=0)
        self.raw_file=io.StringIO() if diagnostic else None
        self.other_odom_file=io.StringIO()
        self.diagnostic_odometry_messages=0
        self.records=[]
        self.recorder=SimpleNamespace(record=self.records.append)
        self.latest=self.last_received=None
        self.errors=[]

    def get_logger(self):
        return SimpleNamespace(error=self.errors.append)

    def message(self, stamp=1., pair=('world','base_link'), chassis_pose=(3,-8,.1,0,0,.7)):
        msg=Odometry()
        msg.header.frame_id, msg.child_frame_id=pair
        msg.header.stamp.sec=int(stamp)
        msg.header.stamp.nanosec=round((stamp-int(stamp))*1e9)
        matrix=pose_matrix(chassis_pose)
        if pair == ('world','base_link'):
            matrix=matrix @ pose_matrix(self.core.geometry['base_link_pose_model_xyzrpy'])
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        p.x,p.y,p.z=map(float,matrix[:3,3])
        q.x,q.y,q.z,q.w=matrix_quaternion(matrix)
        return msg


@unittest.skipIf(Odometry is None, 'Source installed ROS 2 Humble to load real ROS messages/executor')
class HumbleCallback(unittest.TestCase):
    def test_single_message_with_and_without_raw_journal(self):
        for diagnostic in (True,False):
            node=CallbackHarness(diagnostic)
            self.assertEqual(list(inspect.signature(node.receive).parameters),['msg'])
            node.receive(node.message())  # Exact registered method, no MessageInfo.
            self.assertEqual(len(node.records),1)
            pose=node.records[0]['world_pose']
            np.testing.assert_allclose([pose[k] for k in ('x_m','y_m','z_m')],[3,-8,.1],atol=1e-13)
            self.assertAlmostEqual(pose['yaw_rad'],.7)
            self.assertEqual(len(node.records[0]['wheels']),4)
            if diagnostic:
                record=json.loads(node.raw_file.getvalue())
                self.assertIsNone(record['publisher_gid'])
                self.assertEqual(record['frame_pair'],['world','base_link'])
                self.assertEqual(record['source_identification'],'message_headers')

    def test_other_frame_is_separate_even_without_diagnostic_flag(self):
        node=CallbackHarness(False)
        node.receive(node.message())
        previous=node.latest
        node.receive(node.message(1.05,('odom','chassis'),(100,100,0,0,0,0)))
        self.assertIs(node.latest,previous)
        self.assertEqual(len(node.records),1)
        self.assertEqual(node.handler.accepted,1)
        self.assertEqual(node.handler.rejected,0)
        self.assertEqual(node.diagnostic_odometry_messages,1)
        diagnostic=json.loads(node.other_odom_file.getvalue())
        self.assertEqual(diagnostic['frame_pair'],['odom','chassis'])
        self.assertEqual(diagnostic['classification'],'diagnostic_only')
        self.assertIsNone(diagnostic['publisher_gid'])

    def test_other_source_does_not_interrupt_four_wheel_threshold(self):
        node=CallbackHarness()
        for i in range(7):
            node.receive(node.message(1+i*.1,chassis_pose=(100,100,.1,0,0,0)))
            node.receive(node.message(1.05+i*.1,('odom','chassis')))
            if i < 3: self.assertFalse(node.core.tracker.events)
        self.assertEqual(len(node.core.tracker.events),1)
        self.assertAlmostEqual(node.core.tracker.events[0]['failure_stamp_s'],1.3)
        self.assertAlmostEqual(node.core.tracker.events[0]['duration_s'],.6)
        self.assertEqual(node.diagnostic_odometry_messages,7)
        self.assertEqual(node.handler.accepted,7)
        self.assertEqual(node.core.tracker.threshold,.3)

    def test_installed_humble_executor_dispatch_without_message_info(self):
        node=CallbackHarness()
        # Actual installed executor code supplies just the message. No DDS
        # transport is mocked as a successful network delivery here.
        subscription=SimpleNamespace(callback=node.receive)
        asyncio.run(Executor._execute_subscription(None,subscription,node.message()))
        asyncio.run(Executor._execute_subscription(None,subscription,node.message(1.1,('odom','chassis'))))
        self.assertEqual(len(node.records),1)
        self.assertEqual(node.diagnostic_odometry_messages,1)
        self.assertFalse(node.errors)


if __name__=='__main__': unittest.main()

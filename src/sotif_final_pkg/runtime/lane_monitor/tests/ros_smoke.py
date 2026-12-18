#!/usr/bin/env python3
"""Synthetic odometry only, in a separate DDS domain; never runs a simulator."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
os.environ['ROS_DOMAIN_ID'] = '117'
os.environ['ROS_LOCALHOST_ONLY'] = '1'
os.environ['ROS_LOG_DIR'] = str(Path(__file__).resolve().parents[1]/'evidence/ros_logs')
import rclpy
from nav_msgs.msg import Odometry

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from vehicle_geometry import pose_matrix
from odometry import matrix_quaternion
base = pose_matrix([-2.55,-22.7,.1,0,0,0])@pose_matrix([-.03203,-2.29584,.02306,0,0,-1.5708])
base_quaternion = matrix_quaternion(base)
with tempfile.TemporaryDirectory(prefix='lane-monitor-smoke-', dir=HERE/'evidence') as tmp:
    output = Path(tmp)/'run'
    with (HERE/'evidence/frame_fix_ros_node_output.txt').open('w') as log:
        proc = subprocess.Popen(['/usr/bin/python3', str(HERE/'lane_monitor_node.py'),
                                '--duration','9','--sample-period','0.05','--output',str(output)],
                                stdout=log, stderr=subprocess.STDOUT)
        rclpy.init()
        node = rclpy.create_node('lane_monitor_synthetic_odom_test')
        pub = node.create_publisher(Odometry, '/odom', 10)
        try:
            deadline = time.monotonic()+5
            while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.1)
                if proc.poll() is not None:
                    raise RuntimeError('Monitor exited; see frame_fix_ros_node_output.txt')
            assert pub.get_subscription_count() > 0, 'DDS subscription discovery failed'
            def send(stamp, frame='world', quaternion=None):
                msg = Odometry()
                msg.header.frame_id = frame
                msg.child_frame_id = 'base_link'
                msg.header.stamp.sec = stamp
                msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = map(float,base[:3,3])
                q = msg.pose.pose.orientation
                q.x,q.y,q.z,q.w = map(float, base_quaternion if quaternion is None else quaternion)
                pub.publish(msg)
                for _ in range(3):
                    rclpy.spin_once(node, timeout_sec=.05)
            # Sensor QoS is best effort: repeat invalid samples to tolerate discovery loss.
            for _ in range(3):
                send(1,frame='wrong_frame')
                send(2,quaternion=(0,0,0,0))
                send(3,quaternion=(math.sin(.2),0,0,math.cos(.2)))
            send(10)
            send(10)  # Duplicate must be skipped.
            send(11)
            send(1)  # Simulation clock reset must create another epoch.
            pubs = node.get_publisher_names_and_types_by_node('passive_lane_boundary_monitor','/')
            assert all(name in ('/rosout','/parameter_events') for name,_ in pubs), pubs
            proc.wait(timeout=12)
            assert proc.returncode == 0, proc.returncode
            summary = json.loads((output/'summary.json').read_text())
            assert summary['samples'] == 3, summary
            assert 6 <= summary['rejected_messages'] <= 9, summary
            assert summary['epochs'] == 2, summary
            assert summary['accepted_odometry_messages'] == 4, summary
            assert summary['skipped_odometry_messages'] == 1, summary
            assert summary['verified_boundary_violations'] == 0, summary
            records = [json.loads(row) for row in (output/'samples.jsonl').read_text().splitlines()]
            assert [r['epoch'] for r in records] == [0,0,1]
            for record in records:
                assert record['frame'] == 'world' and record['child'] == 'base_link'
                assert abs(record['world_pose']['x_m']+2.55) < 1e-10
                assert abs(record['world_pose']['y_m']+22.7) < 1e-10
                assert abs(record['world_pose']['yaw_rad']) < 1e-10
                assert len(record['wheels']) == 4
            assert (output/'session.json').stat().st_size > 100
            assert len((output/'samples.csv').read_text().splitlines()) == 37
            assert (output/'latest.png').stat().st_size > 1000
            import shutil
            shutil.copytree(output,HERE/'evidence/frame_fix_ros_smoke_run',dirs_exist_ok=True)
            print(json.dumps({'result':'PASS','summary':summary,'node_publishers':pubs},indent=2))
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
            node.destroy_node()
            rclpy.shutdown()

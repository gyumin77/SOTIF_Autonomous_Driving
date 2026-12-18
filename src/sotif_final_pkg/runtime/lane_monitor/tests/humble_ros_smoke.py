#!/usr/bin/env python3
"""Synthetic DDS-domain-117 reception check; never launches driving or Gazebo."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parents[1]
EVIDENCE=HERE/'evidence/humble_callback_fix'
EVIDENCE.mkdir(parents=True,exist_ok=True)
os.environ['ROS_DOMAIN_ID']='117'
os.environ['ROS_LOCALHOST_ONLY']='1'
os.environ['ROS_LOG_DIR']=str(EVIDENCE/'test_ros_logs')
import rclpy
from nav_msgs.msg import Odometry
sys.path.insert(0,str(HERE))
from vehicle_geometry import pose_matrix
from odometry import matrix_quaternion


def main():
    output=EVIDENCE/'ros_run'
    log_path=EVIDENCE/'ros_node_output.txt'
    if output.exists():
        raise RuntimeError(f'Remove or archive previous test output before rerunning: {output}')
    node=None
    discovered=False
    with log_path.open('w') as log:
        process=subprocess.Popen([sys.executable,str(HERE/'lane_monitor_node.py'),'--diagnostic',
            '--duration','6','--output',str(output)],stdout=log,stderr=subprocess.STDOUT)
        try:
            rclpy.init()
            node=rclpy.create_node('lane_monitor_humble_callback_test')
            pub=node.create_publisher(Odometry,'/odom',10)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline and process.poll() is None:
                if pub.get_subscription_count()>0:
                    discovered=True
                    break
                rclpy.spin_once(node,timeout_sec=.1)
            if discovered:
                chassis=pose_matrix([3,-8,.1,0,0,.7])
                base=chassis @ pose_matrix([-.03203,-2.29584,.02306,0,0,-1.5708])
                for i in range(4):
                    for frame,child,matrix in [('world','base_link',base),('odom','chassis',chassis)]:
                        msg=Odometry()
                        msg.header.frame_id,msg.child_frame_id=frame,child
                        msg.header.stamp.sec=10+i
                        p,q=msg.pose.pose.position,msg.pose.pose.orientation
                        p.x,p.y,p.z=map(float,matrix[:3,3])
                        q.x,q.y,q.z,q.w=matrix_quaternion(matrix)
                        pub.publish(msg)
                        rclpy.spin_once(node,timeout_sec=.1)
            process.wait(timeout=10)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
            if node: node.destroy_node()
            if rclpy.ok(): rclpy.shutdown()
    summary=json.loads((output/'summary.json').read_text()) if (output/'summary.json').exists() else {}
    records=[json.loads(line) for line in (output/'samples.jsonl').read_text().splitlines()] if (output/'samples.jsonl').exists() else []
    result=dict(python=sys.version,ros_distro=os.environ.get('ROS_DISTRO'),
                startup_exit_code=process.returncode,dds_discovered=discovered,summary=summary)
    assert process.returncode==0,result
    if not discovered:
        result.update(result='RECEPTION_UNAVAILABLE',reason='No DDS discovery; inspect ros_node_output.txt for transport restrictions')
        (EVIDENCE/'ros_result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        return 2
    assert records,result
    assert summary['diagnostic_odometry_messages']>0,result
    for record in records:
        assert (record['frame'],record['child'])==('world','base_link'),record
        assert abs(record['world_pose']['x_m']-3)<1e-10,record
        assert abs(record['world_pose']['y_m']+8)<1e-10,record
        assert abs(record['world_pose']['yaw_rad']-.7)<1e-10,record
    diagnostics=[json.loads(line) for line in (output/'other_odometry.jsonl').read_text().splitlines()]
    assert diagnostics and all(r['frame_pair']==['odom','chassis'] and r['publisher_gid'] is None for r in diagnostics)
    result['result']='PASS'
    (EVIDENCE/'ros_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0


if __name__=='__main__': sys.exit(main())

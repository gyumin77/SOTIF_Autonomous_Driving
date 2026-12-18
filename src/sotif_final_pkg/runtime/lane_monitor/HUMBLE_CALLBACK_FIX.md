# ROS 2 Humble subscription callback fix

The crash came from registering `receive(self, msg, info)` with the installed Humble executor. That executor invokes subscriptions with one message argument. Its `_take_subscription` discards the MessageInfo tuple element; `_execute_subscription` calls `await_or_execute(sub.callback, msg)`. This was checked directly in `/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/executors.py`.

## Exact changes

- `lane_monitor_node.py`: the registered callback is now `receive(self, msg)`, shared through `OdometrySubscriptionCallback` so the exact method can be tested without starting a DDS node. `LaneMonitorNode` inherits it and still registers `self.receive`.
- Removed every required MessageInfo parameter and dereference. No downstream handler/helper receives MessageInfo. Raw records use `header.frame_id` and `child_frame_id`, `source_identification: "message_headers"`, and `publisher_gid: null`. Header pairs identify frame conventions; they do not distinguish multiple publishers using identical frames.
- All `odom/chassis` messages go to a separate `other_odometry.jsonl` diagnostic stream, even when `--diagnostic` is off. They do not enter the evaluated trajectory, change its latest position, affect its epoch, or reset a world/base_link departure timer. Their count is `diagnostic_odometry_messages` in the summary.
- `world/base_link` messages continue through the existing full 3D inverse fixed-link transform, alignment gate, wheel projection and departure timer. Other unsupported/invalid evaluated inputs retain their existing rejection behavior.
- Separately discovered publisher endpoint GIDs are optional; a missing endpoint GID is recorded as null. Discovery metadata is never treated as per-message provenance.
- Added `tests/test_humble_callback.py` and `tests/humble_ros_smoke.py`; updated README.

No transform constants, vehicle geometry, lane criteria or 0.3-second default changed. Only files under `lane_monitor/` were written. No autonomous driving or Gazebo was launched.

## Results

Environment: installed ROS 2 Humble, Python **3.10.12**.

- Compilation passed: `/usr/bin/python3 -m compileall -q lane_monitor`.
- **49 unit/regression tests passed**, with no skips. New tests invoke the exact subscription method with one real nav_msgs/Odometry argument, with raw logging on/off; check absent metadata/header fallback; isolate odom/chassis diagnostics; preserve the four-wheel 0.3-second timer despite interleaved diagnostics; and dispatch through the installed Humble executor's `_execute_subscription` implementation.
- **Startup and actual DDS message reception passed** in isolated domain 117. The monitor processed four world/base_link messages, recorded four separate odom/chassis diagnostics, rejected zero messages, and exited with code 0. Every trajectory sample recovered chassis `(3, -8, 0.1)` m and yaw `0.7` rad within `1e-10` tolerance. Diagnostic poses never appeared in trajectory samples; per-message GIDs were null.
- Live alignment correctly remained `UNKNOWN`, since this synthetic reception test supplied no independent Gazebo model/link truth or lane verification.

The DDS run emitted interface/UDP permission warnings but nevertheless discovered the subscription and delivered all eight test messages. The recorded reception counts and pose assertions, rather than warning text alone, establish the test outcome. This is a synthetic transport test, not a new Gazebo-world alignment measurement.

Evidence:

- `evidence/humble_callback_fix/unit_tests.txt`
- `evidence/humble_callback_fix/ros_result.json`
- `evidence/humble_callback_fix/ros_node_output.txt`
- `evidence/humble_callback_fix/ros_test_output.txt`
- `evidence/humble_callback_fix/ros_run/samples.jsonl`
- `evidence/humble_callback_fix/ros_run/other_odometry.jsonl`

## Reproduce

```bash
cd /home/user/AI_driving
source /opt/ros/humble/setup.bash
source /home/user/AI_driving/install/setup.bash
/usr/bin/python3 -m unittest discover -s lane_monitor/tests -v
/usr/bin/python3 lane_monitor/tests/humble_ros_smoke.py
```

Archive the prior `evidence/humble_callback_fix/ros_run` directory before rerunning the smoke test; the test preserves existing output. It uses DDS domain 117 and synthetic `/odom` only, without starting a simulator or driving stack.

# Vehicle alignment investigation and changes

The reported live position discrepancy **has not been reproduced against independent Gazebo ground truth** in this environment. No arbitrary offset, rotation or scale was introduced. The existing full world/base_link-to-chassis conversion and saved track projection are consistent with the inspected source assets. Live alignment remains `UNKNOWN` until independent runtime model/link and landmark checks are available.

## Original-cause findings

There is no evidence that the existing inverse fixed-link transform has the wrong sign/order, or that the saved map affine has the wrong texture orientation. Both pass independent arithmetic checks. Therefore the underlying cause of the user's reported live displacement remains unproven; it would be misleading to claim a positional correction was measured against Gazebo.

Two observable deficiencies were addressed: the display did not explicitly show the raw odometry versus chassis origins or physical heading, and reliable evaluation had no current independent runtime pose comparison. The model faces negative chassis Y, so chassis +X yaw is not vehicle-forward heading. The new markers make those physical references explicit, and current independent comparisons now gate live evaluation.

Saved run logs also show a shared `/odom` topic with two frame pairs. In `runs/20261113T053247.986962Z/summary.json`, 1,376 world/base_link messages were accepted and 4,719 odom/chassis messages rejected. These logs contain no independent Gazebo model/link truth and cannot establish actual alignment errors. The off-track trajectory present in one saved run is not, by itself, evidence of a transform defect or perception error.

## Inspected model and publishers

Repository vehicle: `src/simulation_pkg/models/prius_hybrid/model.sdf`. The installed world/model paths resolve to repository assets. The project loader calls `spawn_entity.py -file` for this SDF, with entity name `ego_vehicle`; this was inspected without executing it. The cached `~/.gazebo/models/prius_hybrid/model.sdf` differs and lacks this base_link. The loaded resources in an already running simulator remain unverified. Hashes and resolved paths are recorded in `evidence/alignment_fix/assets.json`.

Chassis has identity link pose in the model frame. The inertial pose `(0, -0.266, 0.48)` is center of mass, not the model/link origin. A fixed joint connects chassis to base_link. The latter has model-frame translation `(-0.03203, -2.29584, 0.02306)` m and RPY `(0, 0, -1.5708)` rad. Its XY origin displacement is 2.296063419529 m on level ground. Applying the P3D pose directly as a chassis pose would introduce that displacement; **the monitor already applied its inverse before this change**.

The configured P3D plugin selects base_link, omits frame and pose offsets, and requests 30 Hz. Its ROS 2 implementation defaults to world, publishes selected-link WorldPose on `odom`, and sets the child to that link name. Its `~/out:=front_pose` SDF remap does not select this `odom` publisher. This establishes static configuration semantics, not live publisher identity. [P3D implementation](https://raw.githubusercontent.com/ros-simulation/gazebo_ros_pkgs/ros2/gazebo_plugins/src/gazebo_ros_p3d.cpp).

The separate Ackermann plugin publishes model WorldPose while using configured odom/chassis labels. It must not receive the inverse base_link transform. The monitor continues to accept only world/base_link and journals all diagnostic frame pairs and publisher GIDs for source investigation. [Ackermann implementation](https://raw.githubusercontent.com/ros-simulation/gazebo_ros_pkgs/ros2/gazebo_plugins/src/gazebo_ros_ackermann_drive.cpp).

The retained conversion is:

```text
R_world_chassis = R_world_base_link * R_chassis_base_link.T
p_world_chassis = p_world_base_link - R_world_chassis * p_chassis_base_link
p_world_wheel = T_world_chassis * [wheel_model_x, wheel_model_y, wheel_model_z, 1]
forward_world_xy = normalize((R_world_chassis * [0, -1, 0])[:2])
```

`world_pose.yaw_rad` remains chassis +X yaw; new `heading_rad` is the physical forward direction. On a level chassis it is wrapped `(yaw_rad - pi/2)`. Raw base_link +X differs from exact physical forward by approximately 0.000210459 degrees because the SDF angle is -1.5708, not exactly -pi/2. These decimals were not rounded or tuned.

## Ground and texture checks

`src/simulation_pkg/worlds/track.world` specifies ground translation zero, yaw 1.57 rad (89.9543738355 degrees), normal +Z, plane size 53.83 by 40.473 m, identity link/visual poses, material `track`, and race_track `track.png` at 1181 by 885 pixels. The material applies no UV rotation/scale/scroll. The cached race_track texture matches the repository texture hash; the different lobby texture is not selected.

The native installed Gazebo unit_plane UV probe was rebuilt and run without starting simulation. It confirms `(local_x,local_y)=(-0.5,+0.5)` corresponds to `(u,v)=(0,0)`, increasing U follows +local X, increasing V follows -local Y. Output: `evidence/alignment_fix/native_plane_uv.txt`. Gazebo's plane visual selects unit_plane in its [rendering implementation](https://raw.githubusercontent.com/gazebosim/gazebo-classic/gazebo11/gazebo/rendering/Visual.cc).

The independent audit composes source SDF model/link/visual transforms, reconstructs local coordinates from UV and plane size, and compares them with the saved affine. It does not merely round-trip the saved affine against itself. It now runs on monitor startup, preventing a shifted map and equally shifted boundary coordinates from passing as aligned.

Three of six tested separated ground points are:

| Pixel U,V | Source-derived world X,Y (m) | Map error (m) |
| --- | --- | ---: |
| -0.5,-0.5 | -20.2579267171, -26.8988766006 | 5.0243e-15 |
| 1180.5,-0.5 | -20.2150604502, 26.9311063316 | 5.0243e-15 |
| -0.5,884.5 | 20.2150604502, -26.9311063316 | 5.0243e-15 |

Across all six points, maximum discrepancy is **6.40474566798e-15 m**, or **1.27105748646e-13 pixels**. These are static SDF/UV arithmetic residuals, **not live observed landmark accuracy**. Full coordinates are in `evidence/alignment_fix/static_audit.json`.

Three separated synthetic chassis pose checks recover:

| Chassis X,Y (m) | Chassis yaw (rad) | Position residual (m) | Rotation residual (rad) |
| --- | ---: | ---: | ---: |
| -2.55,-22.7 | 1.563693 | 1.7347e-18 | 4.3366e-19 |
| 16,-3 | -3.04 | 4.4409e-16 | 5.2786e-17 |
| -13,17 | -0.6, with roll 0.02/pitch -0.03 | 4.1633e-17 | 1.5790e-16 |

Independent hand-computed planar translation/heading and all-wheel tests also pass with 1e-13 m tolerance. These demonstrate correct rotation/translation composition; they do not establish the live model pose.

## Exact changes

- `monitor_core.py`: expose physical forward vector and heading separately from chassis-axis yaw. Existing wheel coordinates and SDF transforms are preserved.
- `odometry.py`: allow the live alignment gate to inspect complete converted pose metadata before the departure timer and before output sampling.
- `alignment_diagnostics.py`: independent source-ground projection audit, static report command, raw/chassis/wheel diagnostic rendering, and passive comparison against independent model/link world states. No fitted offsets or pose feedback corrections.
- `lane_monitor_node.py`: always draw chassis/physical heading; add `--diagnostic`, distinct markers, raw odometry/publisher journaling, independent state subscriptions, numerical CSV/JSON comparisons, startup source-projection checks and live evaluation gating.
- `tests/test_alignment.py`: ten additional regressions covering hand-derived origins/headings/wheels, three separated locations, wrong origins/attitudes, missing/stale/no-clock truth, clock rollback, display markers, internally consistent corrupt affines, and runtime gating before the failure timer.
- `README.md` and this report: exact commands, reference semantics, tolerances, verification requirements and limitations. New evidence stays under `lane_monitor/evidence/alignment_fix/`.

Only files inside `lane_monitor/` were written. The 218 protected source/weight files match their existing SHA256 baseline: `evidence/alignment_fix/protected_files.json`. No world, vehicle SDF, physics, controller, planner, extractor, model weights or CAR_CENTER_POINT was changed. No simulator or autonomous driving was started.

## Live comparison and remaining uncertainty

Current live comparison requires independent world model/chassis/base_link/four-wheel poses, errors no greater than 0.15 m and 0.03 rad, receipt skew no greater than 0.03 simulation seconds, and three locations separated by at least 5 m. Headerless state arrays use receipt /clock time; moving-vehicle residuals include association skew. Missing or excessive-error observations keep current certification `UNKNOWN`. Matching pose checks alone do not certify lane identity, contact geometry or texture resources; the evidence-backed validation manifest remains required.

This environment exposes no running Gazebo process. A fresh default-domain `ros2 topic info /odom --verbose --no-daemon` attempt failed with denied interface/socket creation; output is in `evidence/alignment_fix/live_odom_probe.txt`. An isolated domain-117 one-second diagnostic node startup reached initialization and clean shutdown but could not receive DDS traffic; output is in `ros_startup.txt`. Native Gazebo CLI access also failed at network-interface discovery. No new model/link pose comparison could be made. **Live position and heading errors are unavailable, not zero.**

The inspected launch loads the factory plugin, not a state plugin. If the existing simulator exposes no ModelStates/LinkStates topics, the new comparison remains `UNKNOWN`; this change does not modify the world to add them. Actual loaded SDF, plugin/resource resolution, synchronized model/link comparisons at three separated locations, three observed physical texture landmarks, wheel articulation and GUI appearance in Gazebo remain unverified.

`recorded_pose_diagnostic.png` demonstrates marker/heading rendering from one previously recorded odometry sample. It is explicitly not a new Gazebo alignment measurement.

## Test results and execution

**45 unit/regression tests pass**; compilation passes. Tests include the previous lane-departure rules and actual nav_msgs/Odometry conversion. Logs: `evidence/alignment_fix/unit_tests.txt`. Full DDS traffic integration and live GUI/Gazebo alignment could not be validated here.

```bash
cd /home/user/AI_driving
source /opt/ros/humble/setup.bash
source /home/user/AI_driving/install/setup.bash
/home/user/AI_driving/lane_monitor/run_monitor.sh --diagnostic --show
```

Omit `--show` for headless PNG output. Default truth topics are `/model_states` and `/link_states`; use `--model-states-topic /gazebo/model_states --link-states-topic /gazebo/link_states` only when those are the actual existing topic names. The tool never starts driving. See README for validation-manifest and failure-threshold options.

# Phase 1 road-departure evaluator (default)

`run_monitor.sh --criterion road` (also the default) evaluates **four wheel XY centers** in the area inside the extracted outer boundary and outside the inner boundary. Center-divider and lane identity do not enter this metric. Boundary points count as on-road. Static SDF wheel centers are transformed from `world/base_link` through the full fixed chassis transform.

0 outside: `NORMAL`; 1–3: `WARNING`; 4 for less than 0.3 continuous simulation seconds: `PENDING`; 4 for at least 0.3 seconds: `ROAD_DEPARTURE`. Every road classification and event is **PROVISIONAL**, including after supplying a validation manifest, until independent track registration and articulated wheel geometry verification. It is not a certified safety result. Paint, wheel radii and uncertainty do not change the center criterion.

Simulation-stamped observations drive timing. Gaps above 0.2 s, rejected observations and resets break pending continuity. After a confirmed episode is interrupted, another event requires an observed wheel return; missing data cannot establish a new episode. Rollbacks begin a new clock epoch. No messages means no new classification or event; a displayed last sample may be stale. Session summaries describe observed history, not current vehicle state.

```bash
cd /home/user/AI_driving
source /opt/ros/humble/setup.bash
source install/setup.bash
lane_monitor/run_monitor.sh --criterion road --diagnostic --failure-threshold 0.3 --max-observation-gap 0.2
```

Reference recording and baseline startup commands are in `../sotif_tests/PHASE1_REPORT.md`. The sections below document the **legacy lane2 disk criterion**, available only with explicit `--criterion lane2`; its lane verification rules and PASS/FAILURE labels do not apply to Phase 1 road centers.

# Passive lane2 monitor and Gazebo alignment diagnostics

The monitor only subscribes and records. It does not start driving, change simulation physics, or modify controller, planning, extraction, YOLO, speed, or `CAR_CENTER_POINT`.

A lane departure failure requires **all four complete projected wheel regions (FL, FR, RL, RR) to be outside validated lane2 simultaneously for at least 0.3 continuous simulation seconds**. One, two, or three outside wheels produce a warning. Four outside wheels start a timer; confirmation occurs once per continuous episode. Any wheel intersecting lane2 resets the timer. `--failure-threshold` configures the positive finite threshold. Tangency and uncertainty count as intersection, not complete departure. The full projected SDF collision disks conservatively enclose contact regions; these are not measured tire patches.

Missing/unverified lane identity, geometry, map alignment or current independent live pose comparison produces `UNKNOWN`, never a reliable pass or confirmed failure. A lane departure's root cause remains `UNDETERMINED`; it is not automatically a proven perception error.

## Exact execution command

Observe an already running simulator with system Python and installed ROS interfaces:

```bash
cd /home/user/AI_driving
source /opt/ros/humble/setup.bash
source /home/user/AI_driving/install/setup.bash
/home/user/AI_driving/lane_monitor/run_monitor.sh --diagnostic --show \
  --failure-threshold 0.3 --max-observation-gap 0.2
```

Omit `--show` for headless `latest.png`. Ctrl-C exits; `--duration 30` stops after 30 wall seconds. Each run creates a new directory under `lane_monitor/runs/`; `--output /absolute/new/directory` selects another destination. No colcon rebuild is required. Dependencies are system NumPy/OpenCV, rclpy, nav_msgs, gazebo_msgs and rosidl_runtime_py; interfaces_pkg supplies optional YOLO/planning evidence messages.

The map display is rotated exactly 180 degrees from native texture pixels to
match the original Gazebo top camera. Texture, boundaries, vehicle, wheel and
diagnostic markers, heading and failure crosses rotate together; labels and
status remain upright in dedicated margins. World coordinates and logs retain
their original values. The OpenCV window starts at approximately 960 × 720 and
fits the full canvas with its aspect ratio preserved as the window is resized.
The GUI and `latest.png` share the same rendered canvas and orientation.

The supplied assets intentionally remain `UNKNOWN`. After external lane/geometry/landmark verification, also pass:

```bash
/home/user/AI_driving/lane_monitor/run_monitor.sh --diagnostic --show \
  --validation /home/user/AI_driving/lane_monitor/data/evaluation_validation.json \
  --failure-threshold 0.3 --max-observation-gap 0.2
```

The manifest alone cannot bypass the current independent live alignment check.

## Frames, origins and physical heading

Accepted live odometry is exactly `world/base_link`, matching the inspected P3D plugin configuration. Unsupported frame pairs, invalid/nonfinite poses or quaternions, and chassis tilt over 0.1 rad are rejected. No unknown frame becomes an identity transform. Raw and normalized quaternions are retained.

The SDF chassis link origin is the model origin. Its inertial pose `(0, -0.266, 0.48)` is a center of mass, not a link-origin correction. The fixed chassis-to-base_link pose is translation `(-0.03203, -2.29584, 0.02306)` m and RPY `(0, 0, -1.5708)` rad. P3D reports the selected base_link's world pose; the full conversion is:

```text
T_world_chassis = T_world_base_link @ inverse(T_chassis_base_link)
p_world_wheel = T_world_chassis @ [wheel_model_x, wheel_model_y, wheel_model_z, 1]
```

The translation must rotate with chassis attitude. It is not subtracted directly in world axes. Exact SDF decimal angles are retained; no fitted live offset was added. Raw origin is approximately **2.29606342 m** from chassis in XY on level ground; this is their physical separation, not an alignment error.

`world_pose.yaw_rad` remains chassis **+X-axis** yaw for compatibility. `world_pose.heading_rad` and `forward_world_xy` describe physical vehicle forward, chassis **negative Y**. They differ by pi/2 on level ground. The always-visible cyan chassis diamond and two-metre arrow use physical forward. Arrow endpoints pass through the same world-to-pixel transform as the vehicle; image U/V are not treated as world X/Y. The cyan hull remains a planar rest-geometry illustration.

Saved runs contain both `world/base_link` and `odom/chassis` messages on `/odom`. The separately configured Ackermann publisher has different origin semantics; it must not receive the P3D inverse transform. The Humble callback accepts one message argument and uses its header frame pair. `odom/chassis` messages are always written separately to `other_odometry.jsonl`; they never enter the evaluated trajectory or reset its departure timer. Per-message GID is unavailable and is recorded as JSON null. Frame pairs identify pose conventions, not unique publishers; separately discovered endpoint metadata must not be attributed to individual messages without evidence.

## Diagnostic markers and independent Gazebo comparison

`--diagnostic` draws:

| Marker | Physical reference |
| --- | --- |
| Magenta cross and axis | Raw odometry origin, raw +X axis |
| Cyan diamond and arrow | Transformed chassis origin, physical forward (-Y) |
| Yellow triangle | FL wheel center |
| Green diamond | FR wheel center |
| Pink square | RL wheel center |
| Orange X | RR wheel center |
| White star, when available | Independent Gazebo model origin |

A grey segment joins raw origin to chassis. Each wheel also retains its complete projected disk.

Every live run passively subscribes to Gazebo `ModelStates` on `/model_states` and `LinkStates` on `/link_states`, targeting `ego_vehicle`. Override existing names using `--model-states-topic`, `--link-states-topic`, and `--gazebo-model`; some existing publishers use `/gazebo/model_states` and `/gazebo/link_states`. The monitor does not create a state publisher, load a plugin, change the world, pause/move the vehicle, or start driving. The inspected track launch loads a factory plugin, not a ROS state plugin, so independent state topics may be absent. If absent, comparison and reliable lane evaluation remain `UNKNOWN`; independent runtime observations are still required.

The comparator requires all seven entities: model, chassis link, base_link and four wheel links. It compares chassis/model against the converted origin, base_link against raw odometry, and four wheel positions against SDF collision centers (coincident with wheel link origins in this model). Wheel spin is excluded from rotation comparisons. Current acceptance tolerances are:

- Position error: at most 0.15 m per entity.
- Full attitude error: at most 0.03 rad for model/chassis/base_link.
- State receipt time versus odometry timestamp: at most 0.03 simulation seconds.
- At least three matching chassis positions, each at least 5 m from the others.

These are rejection tolerances, not measured accuracy. Headerless Gazebo arrays use receipt `/clock` time, so timing skew contributes to moving-vehicle residuals. Independently synchronized or stationary observations are needed for tighter accuracy; the monitor never controls simulation time or motion.

Missing entities, missing `/clock`, stale messages, clock resets or excessive residuals prevent current certification. Excessive residuals clear accumulated locations. Three pose checks alone do not validate texture resource selection or lane identity; the external manifest still needs that evidence. No static or old verification bypasses the current comparison.

## Map identity and validation manifest

The active map is `data/lane_boundaries.json`. The root-level map and `lane_map_tool.py` are legacy. The inspected `track.world` uses the ground plane sized 53.83 by 40.473 m, yaw **1.57 rad**, zero translation, +Z normal, and material `track` referencing `race_track/materials/textures/track.png` (1181 by 885 pixels). Native installed Gazebo `unit_plane` UV inspection establishes:

```text
x_local = (u + 0.5) * 53.83 / 1181 - 53.83 / 2
y_local = 40.473 / 2 - (v + 0.5) * 40.473 / 885
world_xy = R(1.57) * [x_local, y_local]
```

Startup independently composes model/link/visual poses from the source world and checks six separated plane points against the saved affine. It rejects inconsistent affines even if all saved boundaries were shifted with them. Source hash/topology/geometry metadata checks remain enabled. Structural validation failure writes an `UNKNOWN` summary and stops evaluation.

Lane2 is not assumed to be the outer or inner band. `--band road|outer_band|inner_band` selects legacy proximity diagnostics only. Copy `data/evaluation_validation.example.json` to `data/evaluation_validation.json` when performing verification. Fill the following with concrete report/artifact references and set `verified` to true only after checking:

- `lane_identity`: actual runtime lane conventions and observed lane2 location; set `lane2_band` to the established `outer_band` (outer/divider) or `inner_band` (divider/inner).
- `lane_region`: both selected boundaries, runtime texture resource selection, uncertainty and at least three separated physical landmarks. Extraction support is not positional validation.
- `geometry`: actual runtime SDF, origins, radii and wheel articulation bounds; projected envelopes must cover actual contact regions throughout the evaluated motion. Static metadata alone cannot establish this.
- `alignment`: independent runtime world model/link comparisons and landmark observations, including any replay transform.

Fill `map_sha256` and `geometry_sha256` with the exact JSON hashes:

```bash
sha256sum /home/user/AI_driving/lane_monitor/data/lane_boundaries.json \
          /home/user/AI_driving/lane_monitor/data/vehicle_geometry.json
```

All checks, lane2 identity and hashes are required. The manifest records external evidence; software cannot authenticate its assertions. The supplied map and dynamic geometry remain unverified.

## Timing, records and root-cause evidence

Every valid odometry observation is evaluated before output sampling, including current live alignment checks. `--sample-period` throttles ordinary output; transitions and all-four-outside observations are always recorded. Duplicate timestamps do not advance the timer. Clock rollback starts a new epoch. Invalid poses/frames and gaps exceeding `--max-observation-gap` break continuity. After interruption of a confirmed episode, an observed wheel return or new epoch is required before counting a new episode. Continuity between sensor updates is inferred within the configured maximum gap, not directly measured.

Run outputs include:

- `latest.png`: map, vehicle, physical heading, diagnostic markers and persistent red crosses at confirmed failure positions.
- `samples.csv` / `samples.jsonl`: timestamps, poses, wheel states/projections, evaluation, elapsed duration and failure ID. CSV retains a row per wheel/boundary; JSON includes verification errors.
- `failures.csv` / `failures.json`: one record per confirmed episode, start and confirmation timestamps, position at confirmation, observed duration, end time/reason, wheel states and evidence sequence references. JSON also includes wheel snapshots. Duration ends at the last continuously observed all-outside sample; the next return time is a separate endpoint. Interrupted/unfinished durations are lower bounds.
- `projection_audit.json`: six independent source-world/UV/map projection checks; these are static arithmetic checks, not live landmarks.
- `alignment.csv` / `alignment.jsonl`: per-entity position/rotation errors, receipt skew and status at each valid odometry observation. `alignment_summary.json` holds the latest comparison or an initial `UNKNOWN` if none arrived.
- `gazebo_states.jsonl`: independently received selected model/link world matrices and receipt simulation times.
- `raw_odometry.jsonl` with `--diagnostic`: all received odometry, including other frame pairs, with header-based identification and `publisher_gid: null` on the Humble single-message callback. `other_odometry.jsonl` always records `odom/chassis` messages separately, even without `--diagnostic`; `summary.json` counts them as `diagnostic_odometry_messages`, separate from accepted/rejected evaluated-source messages. `odometry_publishers.json` holds separately discovered source names/GIDs where available.
- `evidence.jsonl`: available full YOLO DetectionArray and PathPlanningResult payloads with topic, type, sequence, simulation receipt time and epoch. Default topics are `/detections` and `/path_planning_result`; override with `--detection-topic` / `--path-topic`. Failure references cover two seconds before departure start through two seconds after confirmation. The recent preview holds 2000 messages; the full session journal remains available if it overflows. Missing topics/interfaces, absent `/clock`, message drops and early shutdown can leave evidence incomplete.
- `session.json`: configuration, verification manifest and hashes. `summary.json`: confirmed event count, evaluation counts and odometry rejection reasons/epochs. Legacy contact/departure sample counters are diagnostics, not failure counts; `verified_boundary_violations` is the old physical-contact field and stays zero.

A departure remains root cause `UNDETERMINED`. Review independent geometry/alignment, detections, planned paths and timing before attributing it to perception.

## Offline checks and regression tests

No ROS or simulator is needed for a static audit or chassis-world replay:

```bash
/usr/bin/python3 /home/user/AI_driving/lane_monitor/alignment_diagnostics.py \
  --output /home/user/AI_driving/lane_monitor/evidence/alignment_fix/static_audit.json
/usr/bin/python3 /home/user/AI_driving/lane_monitor/lane_monitor_node.py \
  --diagnostic --replay /home/user/AI_driving/lane_monitor/data/example_poses.json
```

Replay takes a JSON list of chassis-world `{x,y,yaw,stamp_s}` poses. It bypasses live base_link conversion and runtime topic comparison. Optional `--odom-transform X Y YAW` is replay-only. Optional `evidence` entries contain `{topic,message_type,payload}` at the pose's simulation time. Synthetic replay does not certify a real drive; supplied assets remain `UNKNOWN`.

```bash
cd /home/user/AI_driving
/usr/bin/python3 -m compileall -q lane_monitor
/usr/bin/python3 -m unittest discover -s lane_monitor/tests -v
```

See [ALIGNMENT_REPORT.md](ALIGNMENT_REPORT.md) for original-cause findings, exact changes, measured static errors and remaining live checks. `extract_boundaries.py` and driving/simulation code remain unchanged. Historical evidence describes earlier checks and is not current runtime certification.

## ROS 2 Humble callback regression

The odometry subscription uses the single-message `receive(self, msg)` method inherited by `LaneMonitorNode` from `OdometrySubscriptionCallback`. No MessageInfo is required, dereferenced or passed to downstream helpers. The rigid transform, full four-wheel lane2 rule and 0.3-second default remain unchanged.

All 49 tests pass in the installed Humble/Python 3.10 environment. An isolated-domain DDS test also passed with four evaluated-source messages and four separately logged odom/chassis messages. It checked converted position/yaw, trajectory separation and clean shutdown. See [HUMBLE_CALLBACK_FIX.md](HUMBLE_CALLBACK_FIX.md) and `evidence/humble_callback_fix/ros_result.json`.

To repeat the DDS test after archiving its existing `evidence/humble_callback_fix/ros_run` output:

```bash
cd /home/user/AI_driving
source /opt/ros/humble/setup.bash
source /home/user/AI_driving/install/setup.bash
/usr/bin/python3 lane_monitor/tests/humble_ros_smoke.py
```

It publishes synthetic odometry only in DDS domain 117; do not share that test domain with a real simulation. It does not launch autonomous driving or Gazebo.

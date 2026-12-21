# ars.world.robots

Robot packs: reading and preparing models, binding them to Newton, TCP kinematics with exchangeable IK, base drives, MuJoCo 4 actuators, and tools to build new packs (URDF import, assembly by ports, supports, playtest, sensors). The package does not step physics; that is the job of `world.physics.core.execution`.

## Scope

- World layer (rank 1). Path of a robot: project, `RobotManager.prepare/compose`, Newton adapter, scene, Execution, then commands and records. Scene `objects` use the same path but get no control binding.
- **Runtime part** (scene compilation and worker): all modules except `parts`. The runtime does not import `parts`.
- **Pack building** (build level): `parts/` with composition, checks, physics verification, playtest and sensors. Limits of the playtest are in `ars.base.contracts.robots.acceptance`.
- The model files and explicit overrides are the source of truth. Never edit the cache.
- License, TCP and native units of each model are in its pack README, for example [franka-panda](../../../../content/robots/arms/franka-panda/README.md). See also the [robot library](../../../../content/robots/README.md) and the [catalog of all models](../../../../examples/mobile-robots/multi_robots/catalog.json).

| Module | Content |
|---|---|
| [model](model.py), [validation](validation.py) | Serializable robot semantics; checks of references and unsupported physics |
| [manager](manager.py) | Prepares models, immutable cache entries, semantic diff |
| [importers/](importers/mjcf.py) | Reads the effective MJCF values with the MuJoCo compiler |
| [adapters/](adapters/newton.py) | `newton` adds a prepared MJCF to a Newton model; `verified` reads verified time steps and options; `mesh_parse_cache` caches mesh parsing within a run |
| [build](build.py) | Simple serial mechanisms (v1 format) |
| [composition](composition.py) | Joins rigid attachments in XML |
| [library/](library/catalog.py) | Catalog, local search, thumbnails, URDF import, gripper assembly, library index |
| [bindings](bindings.py) | Replay bindings of a pack (`replay_bindings.json`) |
| [tcp](tcp.py), [joint_profile](joint_profile.py) | TCP kinematics per instance; joint setpoints with speed and acceleration limits |
| [ik/](ik/__init__.py) | IK backends `local_lm` (default) and `mink`, agent objectives, offline tracking, IK with a mobile base |
| [drives/](drives/live.py) | Base drives: differential, skid steer, Ackermann, mecanum, swerve, tracks, force-limited planar, legged policies; speed limits and routes |
| [actuators/](actuators/dc_motor.py) | MuJoCo 4 `<dcmotor>` and `<pid>` |
| [colliders](colliders.py), [description](description.py) | Collision checks on the prepared model; description of a running instance |
| [exporters](exporters/files.py) | Writes `robot.urdf`, `robot.xml` and collision meshes |
| [virtual_base](virtual_base.py) | Drives a floating or moving base along recorded poses with position servos |
| [grasp/](grasp/README.md) | Grasp candidates for dexterous hands |
| [parts/](parts/__init__.py) | Parts, ports, supports, checks, playtest, sensors, part search |

## Usage

| Command | Effect |
|---|---|
| `ars robots list --source-root <Menagerie>` | Lists the models of a folder |
| `ars robots prepare <manifest.json> --source-root <root> --cache-root <cache> [--passive]` | Prepares a pack in an external cache. `--passive` applies the rules for scene objects |
| `ars robots compose <parent.json> <child.json> --site <site> --name <name>` | Adds a rigid attachment |
| `ars robots inspect <ir.json>`, `ars robots diff <before> <after>` | Shows a prepared model; compares two |
| `ars robots catalog [--write <file>]` | Table of packs |
| `ars robots search <name>`, `ars robots thumbnail <entry> <output>` | Search by name; picture of a model (needs CUDA) |
| `ars robots import-urdf`, `ars robots assemble` | URDF import; arm plus gripper |
| `ars robots compose-tree <spec.json>` | Builds one pack from a part tree |
| `ars robots fixture families/design/check`, `ars robots check <manifest>` | Supports; static checks of any pack |
| `ars robots space build` | Assembly space of mobile supports |
| `ars robots parts validate/derive/search/tree/graph/verify-timestep` | Part files, search, time step verification |
| `ars robots bind-check <request.json>`, `ars robots sensor-generate <params>` | Checks a sensor mount; generates a camera or LiDAR part |
| `ars robots playtest <manifest> --out <folder>` | Physical test of a pack |
| `ars robots ik-track <manifest> ...` | Converts recorded end effector poses into joint inputs |

Most commands need MuJoCo. Signatures, units and refusals are in [INTERFACES](INTERFACES.md).

## TCP control

- IK runs on a private copy of the robot's own model. It returns native position inputs and does not touch the live state. A close solution is accepted; the remaining error and avoided configuration jumps are reported as warnings.
- The scene field `robots[].ik` selects the backend (default `local_lm`), see [IK backends](INTERFACES.md#tcp-inverse-kinematics-backends-ik).
- `max_joint_delta` in `robot_ik` and `tcp_target.ik` limits the joint change from the measured joints. It must list all TCP joints in rad or m. If the limit is exceeded, nothing is written.
- `budget_s=None` limits work only by iterations and restarts. Interactive editing uses 30 ms.
- Policies can call `robot_fk` and `robot_ik`. Both use the robot base frame and change no target or state.

## Search, URDF import and gripper assembly

```sh
ars robots search <name> --source-root <menagerie> --packs-root <content/robots> --cache-root <cache>
ars robots import-urdf <folder or archive> --entry <relative URDF path> --name <id> --out <new folder> --source-url <URL>
ars robots assemble --arm <pack> --gripper <pack> --mount <mount.json> --name <id> --out <new folder> --source-root <menagerie> --cache-root <cache>
ars robots prepare <new folder>/manifest.json --source-root <new folder> --cache-root <cache>
```

**URDF import** works offline on an expanded URDF or a ZIP/tar archive.
- Supported: fixed, revolute, continuous, prismatic and mimic joints, OBJ and STL meshes. Mass, inertia, joint ranges, damping and mesh scale stay as they are.
- COLLADA meshes must be converted first with `python tools/robots/convert_dae.py --blender <blender> <file or folder>`.
- Xacro is not expanded and control gains are not guessed. Joints get motors limited by the URDF effort.
- MuJoCo refuses invalid inertia. Only a moving link without any inertia gets a placeholder (1 g).

**Gripper assembly** with a mount file: every entry is `{"value": ..., "source": "URL or page"}`. Take sizes from drawings or official documents.

| Field | Value |
|---|---|
| `flange` | `{"body": "<flange body>"}` or `{"site": "<flange site>"}` |
| `position`, `quaternion` | Pose of the adapter or gripper base in the flange frame; m, xyzw |
| `geometry` (optional) | MJCF primitive geoms of the adapter, half sizes |
| `omit_geometry` (optional) | Child bodies whose geoms are left out |
| `tcp_body`, `tcp_position` | Body of the gripper and the fingertip center in its frame, m |

The gripper must have one coupled actuator. Its names get the prefix `gripper__`, and the pack gets one control channel `gripper` in its original unit. With `--reference-assets` the new pack refers to the source meshes instead of copying them.

## Parts and port assembly

A pack may have a `part.json` (`ars.robot-part.v1`, [contract](../../base/contracts/robots/parts.py)) with roles, mechanical ports, properties and labels. Every number is `{value, source, level}`. `level` tells how reliable it is: `measured`, `datasheet`, `model`, `inferred`, `designed`, `derived` or `listing`. Leave unknown values out.

- **Ports** have a direction (`provides` or `accepts`), a kind and a standard from [standards.json](../../../../content/robots/standards.json). The origin lies on the mounting face, +X points to the locating pin; +Z points out of a provider and into an acceptor.
- **Joining:** equal or matching standards mount directly. Otherwise ARS uses a reviewed adapter from [content/robots/adapters](../../../../content/robots/adapters/README.md), or designs an adapter plate (10 mm, aluminum). It refuses a joint if the plate is too large for the parent face, or if the reviewed adapter and child exceed the payload of the arm.
- **Mounting faces** come from a port site, the flange site of the model, a cited offset, or the geometry of the last link. ARS refuses an assembly in which the attachment sinks more than 1 mm into the link that holds it.

```sh
ars robots parts validate --repo .
ars robots parts derive --repo . --cache-root <cache> [--pack ur5e]
ars robots assemble --arm content/robots/arms/ur5e --gripper content/robots/grippers/robotiq-2f85 --name ur5e-robotiq-2f85 --out <out> --source-root third_party/mujoco_menagerie --cache-root <cache> --reference-assets
```

Without `--mount`, `assemble` uses the ports.

**Part tree** (`ars.robot-composition.v1`) for robots with more than two parts:

```text
{schema, name, root{part{pack, sha256?}, instance},
 edges[{parent, port?, child{part, instance}, child_port?, yaw_offset_deg?, params?{offset_m?, rpy_deg?}}],
 semantics?{tcp_frames}, composer}
```

`ars robots compose-tree <spec.json> --out <out> --repo . --source-root <menagerie> --cache-root <cache>` attaches the edges in order.
- Instance names may be paths: `left/gripper` gives the MJCF prefix `left__gripper__`. Declare a parent before its children.
- Placement, base mode and scene sensors are scene data and are refused in the spec.
- The TCP of an arm moves to the tool on its flange. Fingertip frames of a hand stay with the hand as `<instance>/<name>`.
- If an arm carries another arm, ARS searches for a carrying pose without contact and within the torque limits.
- Too much load gives a warning. Contact between parts in the home pose is an error, and the manifest is renamed `manifest.refused.json`.

Examples: [robot-composition](../../../../examples/mobile-robots/robot-composition/README.md), [mobile-manipulator-assembly](../../../../examples/mobile-robots/mobile-manipulator-assembly/README.md).

**Supports** (`parts/fixtures.py`): `ars robots fixture design <kind> --parameters params.json --out <dir> --name <name>` generates a `pedestal`, `column`, `lifting_column` or `torso_frame`; `ars robots fixture families` lists the parameters and ranges. A lifting column has a slide joint with the control channel `lift`. Static supports are rigid; bending and strength are not checked.

`ars robots check <manifest>` reports:
- torque of each joint at rest with a 0.5 kg object, which must stay within the force limit
- reach: 9 points of a tabletop box, 0.3-0.6 m in front of the robot, within 1 mm
- on supports, also contact between robot and support

## Gravity compensation of assembled loads

A part declares in `controller.gravity_compensation` whether its real controller compensates gravity. If it does, assembly sets `gravcomp=1` on its moving links and on everything mounted on its flange. Without the declaration nothing is added, and the arm sags under load as a plain P servo does. The engine computes the compensation for the current pose; gains and force limits stay the same.

## Playtest

`ars robots playtest <manifest.json> --out <folder> [--device cpu|cuda:0] [--dt <s>] [--scenarios sweep hold grasp payload push] [--rollout <folder>]` tests a pack in simulation and writes `metrics.json` and videos.

| Scenario | Test |
|---|---|
| `sweep` | Moves each joint over the middle 90 % of its range and opens and closes the gripper; stops at the first self contact |
| `hold` | Holds two poses for 5 s: at most 1 mm and 0.5 degrees |
| `grasp` | Grasps by contact, lifts 10 cm, holds 3 s, shakes, puts down: slip at most 5 mm, penetration 3 mm, placement error 1 cm |
| `payload` | Holds the rated load with the arm stretched out |
| `push` | Pushes an object on a table |

`playtest.json` beside the pack gives rated load, test object, gripper stroke and grasp position, each with a source. Without it only `sweep` runs. The default time step is the verified step of the pack. With `--rollout`, a real recording is replayed and compared; the result is reported only. For arms with P servos the recorded sag (`static_sag`) is taken into account in `hold`.

## Offline end effector replay

`ars robots ik-track <manifest> --recording <recording.json> --bindings <replay_bindings.json> --dataset <id> --out <recording.json>` turns recorded end effector poses or deltas into joint inputs. The binding needs `tcp`, `tcp_from_ee`, `base_from_frame` (m, xyzw) and `source`. Deltas are added to the last target. No recording is written if the start pose or two frames in a row miss 1 mm or 0.01 rad.

## Suction cups

Declare `channels.gripper` with `kind: "suction"`, `meaning: "0 vent / 1 vacuum"` and `contact_radius_m`. The importer turns `<adhesion>` into an equivalent actuator. The front collision geom becomes a sphere, a robust point contact; the face contact of a real cup is not modelled. Suction acts only through rigid contact forces, so it does not hold cloth.

## Dynamic actuator limits

`actuator_limits` in `part.json` gives `max_speed` and `max_effort` per actuator with unit and source (rad/s or m/s, N*m or N; for grippers also mm/s of the opening). A missing entry means "not verified". The speed in simulation follows from force limits and damping of the model, not from this entry.

- **DC motor** (`<dcmotor>`): speed and torque follow from `motorconst`, `resistance`, `gear`, `saturation` and the supply voltage. Example: [mujoco4-dc-motor](../../../../examples/mechanics/mujoco4-dc-motor/README.md).
- **PID actuator** (`<pid>`): `kp`, `kv`, `ki`, `imax`, `slewmax` with one `input` (`pos`, `vel` or `ff`). The integral removes the steady error under gravity. Example: [mujoco4-pid](../../../../examples/mechanics/mujoco4-pid/README.md).

The supported subset is listed under [importer limits](INTERFACES.md#importer-limits).

## Sensor parts (cameras)

A sensor pack in `content/robots/sensors/<id>/` is one rigid body. Its origin is the mounting face, and each stream has a site `optical_<stream>` in OpenCV axes (x right, y down, z forward). `sensor.json` (`ars.sensor-spec.v1`) gives size, frame rate and intrinsics per mode with their source. A fisheye stream has `projection: fisheye` and a `lens`; it gives color only.

- **Mounting:** the scene field `robots[i].sensors[]` binds a sensor to a robot body. Use the agent tools `ars_robot_bind_sensor` and `ars_robot_unbind_sensor`, or check a mount with `ars robots bind-check <request.json> --cache-root <cache>`. The pose is explicit. A mount is refused if the sensor touches the robot at home or during sweeps of the joints near it.
- **Depth noise:** stereo and time-of-flight streams declare noise, quantization, range, holes, outliers and saturation in `model`. Reflectivity comes from the material field `ir_albedo`, or from the color if it is missing.
- **LiDAR** streams have `kind: lidar`. The frame is x forward, y left, z up. Scans are `spinning` or `nonrepetitive`. Read them with the agent tool `ars_lidar_scan` or the policy field `lidars`; RL environments refuse `lidars`. The library has the Velodyne VLP-16, Livox Mid-360 and Hokuyo UST-10LX.
- **Your own camera or LiDAR:** `ars robots sensor-generate <params.json> --out content/robots/sensors --cache-root <cache>` builds a pack from `ars.procedural-camera.v1` (`box`, `cylinder`, `board_lens`) or `ars.procedural-lidar.v1`. Pinhole cameras may have at most 120 degrees horizontal field of view.

Visual meshes must have outward faces; inward faces look black in Nyx. Fix a pack with `python -I tools/robots/orient_visual_meshes.py content/robots/<category>/<pack>`.

## Part search

`ars robots parts search --class arm --where "ars:mass_kg<20" --cache-root <cache>` searches the part files without loading a model. `parts tree` shows the classes, and `parts graph <id>` the relations. See the [part catalogue query](INTERFACES.md#part-catalogue-query).

If a task leaves the robot open, ARS draws one: `parts/draw.py` lists the pairs of arm and end effector that meet the optional `Robot requirements:`.

## Mobile robots and verified time step

`ars robots space build --repo . --source-root <Menagerie> --cache-root <cache> --out <space.json>` lists the possible mobile, legged and humanoid assemblies with their margins against overload and tipping. `parts search` finds them with `scope: space`.

- **Time step:** every part with joints needs `verified_timestep_s`. `ars robots parts verify-timestep <pack> --source-root <Menagerie> --cache-root <cache> --write` finds the coarsest step (0.5-5 ms) at which the part passes its own checks. An assembly uses the smallest step of its parts and is verified once as a whole. A scene may use a finer step, not a coarser one.
- **Solver options:** an assembly takes the stricter value of each option: the smaller tolerance, more iterations, the elliptic friction cone, implicitfast before Euler.
- **Checks:** a moving base drives on flat ground, a standing robot holds its stance for 5 s under an active balance controller. Diverging simulation, deep penetration or a failed grasp refuses the assembly. Tipping margin, stance and drive results are warnings.
- The base brakes when it is idle. Odometry is updated every eight control steps or when it is read.

Tests are in `tests/unit/test_robot_*.py` and `tests/integration/test_robot_*.py`.

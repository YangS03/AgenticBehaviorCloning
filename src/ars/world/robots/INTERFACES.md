# ars.world.robots interface

Main sources: [manager.py](manager.py), [model.py](model.py), [validation.py](validation.py), [importers/mjcf.py](importers/mjcf.py), [adapters/newton.py](adapters/newton.py), [tcp.py](tcp.py), [ik/](ik/__init__.py), [library/asset_identity.py](library/asset_identity.py), CLI [front/cli/robots.py](../../front/cli/robots.py).

Units: positions m, angles rad. The prepared model (IR) uses MuJoCo wxyz quaternions; scene mounts and public commands use xyzw. Actuator values keep their native unit.

## Resources, IR and binding

| Entry | Result and side effects | Refused |
|---|---|---|
| `RobotCatalog(source_root).list()` / `.resolve(entry)` | Model folders with LICENSE and XML / path of one XML | Root not absolute, not Git, or with local changes; bad entry |
| `RobotManager(source_root, cache_root).prepare(manifest_path, expected_sha256=None, *, passive=False)` | `PreparedRobot(ir, directory, xml)` in a content-addressed external cache; `passive=True` applies the rules of scene objects | Wrong SHA, changed source, include across models, absolute paths or `..`, changed cache |
| `manager.compose(parent, child, *, site=None, name, body=None, pos=None, quat=None)` | Rigid attachment on a `site`, or on a `body` with `pos`/`quat` (wxyz) | Attachments with joints, actuators, tendons, constraints or sensors; both or neither of site and body |
| `manager.compose_attachment(manager, managers, cache, prepared, attachment)` | The same for one `ModelAttachment`, which may have its own `source_root` | As `compose` |
| `parts.sensors.procedural.generate(params, out, *, cache_root)` | Writes a camera or LiDAR pack and returns `pack_checks` | Invalid parameters, pinhole HFOV > 120 degrees, `out` already has meshes |
| `parts.sensors.binding.check_request(request, cache)` | Checks one sensor mount. `pose.frame` is mount or optical, `pose.relative_to` body or tcp. Returns the mount pose in the body frame, check rows and the TCP position in the image | Unknown body, mode that does not fit the body |
| `parts.sensors.binding.binding_checks(xml, *, name, body, home='home', window=None, seed=0, samples=200)` | Rows `sensor.collision_enabled`, `sensor.home_clearance`, `sensor.end_effector_sweep`, `sensor.wrist_sweep` (mm, >= 0) and the report-only `sensor.random_pose_contact_fraction` | No home keyframe |
| `RobotManager.diff(before, after)` | `[{path, before, after}]` of two IRs | None |
| `RobotModelIR.read(path)` | IR v1 or v2 with checked fingerprint; new files use `ars.robot-model.v2` | Unknown schema or field, wrong SHA |
| `exporters.export(name, ir, xml, cameras=())` / `robot_files(execution, name, folder)` | `robot.urdf`, `robot.xml`, `meshes/*.obj` and a report of what URDF cannot express. Root link `world` is the mount frame; TCPs and cameras are fixed links; linear coupling becomes `<mimic>`. `robot.xml` is the exact model | None |
| `adapters.newton.add_model(builder, instance, prepared, solver, *, force_sdf=False)` | Adds the model to a builder; a root free joint becomes Newton FREE | Solver other than `mujoco`, ball joints, free joints with initial speed, physics that would be lost |
| `adapters.newton.add_instances(builder, instances, *, managers, cache, solver, phase, passive=False, force_sdf=False)` | Prepares, composes and adds each instance in order; returns `(results, {instance: shape indices})` | As above |
| `adapters.newton.bind(model, pending, *, replicated=False)` | Tuple of `CompiledRobotBinding` after finalize | Joint, actuator or site not unique |
| `adapters.newton.object_render_materials(model, pending, *, replicated=False)` | Texture records of scene objects by shape index | None |
| `pack.load_pack(path, expected_sha256)` / `build.add_robot(builder, instance)` | v1 format: explicit serial mechanism with revolute and prismatic joints | Wrong SHA, path outside the pack |

**Manifest v2:** `schema_version=2, id, source, entry, semantics, semantics_sha256, overrides`. Each override has `kind/name/field/value/reason`. Allowed fields:
- body: mass, ipos, inertia, gravcomp, pos
- joint: range, damping, armature, frictionloss
- geom: friction, priority, size, pos, quat, solref, solimp
- key: qpos, qvel, ctrl
- actuator: gainprm, biasprm, ctrlrange, forcerange, force_limited_grasp
- equality: solref, solimp (unnamed ones are called `ars_equality_<number>`)

An override of gainprm or biasprm writes the actuator as `general` and keeps the other compiled values.

`force_limited_grasp` maps the ends of the control range to the two actuator lengths in `target_range`. The force reaches `force_limit` when the error is `saturation_error`; `damping` multiplies the actuator speed. Linear drives use m, N and N*s/m, rotary drives rad, N*m and N*m*s/rad. MuJoCo applies the limit before the transmission ([force limits](https://mujoco.readthedocs.io/en/stable/modeling.html#force-limits)). In the Franka Hand each finger takes half of the tendon force: 0-255 maps to 0-40 mm per finger, and a tendon force of 140 N gives 70 N per finger ([product manual](https://download.franka.de/documents/220010_Product%20Manual%20Franka%20Hand_1.2_EN.pdf#page=10), [libfranka](https://frankarobotics.github.io/libfranka/0.15.0/classfranka_1_1Gripper.html)).

**Semantics** allow only `joint_groups, tcp, tcp_frames, gripper_tips, hand_tips, home, channels, base, embedded_sensors, collision_exempt`. The main ones are:
- `home`: a keyframe of the model
- `channels`: `{actuators, meaning}` per channel
- `tcp`: `{site}` or `{body, position, quaternion (xyzw)}`; the second form creates the site `ars_tcp`
- `gripper_tips`: `{left_tip, right_tip}` for each parallel gripper channel. The site lies at the center of the pad face with +z towards the other pad, and moves with the finger
- `hand_tips`: one site per finger for each hand channel
- `tcp_frames`: `{site, joints, actuators, gripper?}`
- `base`: the kind of moving base and its drive
- `collision_exempt`: bodies without collision geometry, each with a reason

Unnamed actuators and keyframes are called `ars_actuator_N` and `ars_key_N`.

## Actuators and TCP

`Execution.robots.set_actuator_controls(instance, values, *, generation=None, world_id=0)` checks the whole dict, then writes the native controls. Unknown names, values that are not finite or outside ctrlrange, and an old generation are refused. Values are not clamped. Value and limit are compared after rounding to float32, so a value read back from a snapshot is accepted again. `set_joint_targets(effector_id, values, *, generation=None)` is for v1 mechanisms.

`descriptors(execution, *, worlds=False)` lists TCP frames that can be IK targets: all joints are fixed, hinge or slide, and each is driven one to one by a native position servo. Without `tcp_frames`, a `default` frame is made from `tcp`, `joint_groups.arm` and `channels.arm`. A batched scene returns nothing unless `worlds=True`. A frame has:
- `mount_pose`: world pose of the robot base, for internal use; policies do not get it
- `gripper: {actuators, fingers}`: for each finger `{actuator, joint, body_index, kind: prismatic|revolute, axis, anchor, point, dq_dctrl, q_at_zero, limit, mapping}`, with the linear relation `q = q_at_zero + dq_dctrl * ctrl`. Coupled fingers are included. It is left out for unsupported drives and batched worlds
- `tips`: `{channel: {left_tip, right_tip: {body_index, local_pose}}}`. `jaw_opening(body_q, tips)` is the signed distance between the pads in m; 0 is contact

`TcpSolver(execution, instance, tcp="default", *, world_id=0, allow_objectives=False, log=None).solve(target, *, previous=None, previous_target=None, budget_s=None, params=None, max_joint_delta=None)` takes a world pose (position + xyzw) and changes no live state.

| Argument | Meaning |
|---|---|
| `previous`, `previous_target` | Inputs and pose of the last accepted target, used as start value |
| `budget_s` | Time limit; `None` limits only iterations and restarts |
| `params` | JSON parameters of the agent objective |
| `max_joint_delta` | Largest joint change from the measured joints |

It returns `inputs, ik_pose, position_error_m, orientation_error_rad, iterations, solver, backend, restarts, collision_free` (self collision only), `joint_jump_rad, trust_radius_rad, seed(previous|live), scene_collisions, path_scene_collision, objective_sha256, fallback, status(ok|warning), warnings, time_ms`.

- The solution uses CPU kinematics of the robot's own model, the same for CPU and CUDA scenes.
- Then the solution is checked against the live scene. `scene_collisions` lists `[{link, body, depth_m}]`. `path_scene_collision{samples, first_at, pairs}` checks the straight joint path every 0.05 rad. Both only report, and only in single-world MuJoCo scenes.
- Unknown TCP and targets that are not finite are refused. A large remaining error is a warning, not a refusal.

### TCP inverse kinematics backends (ik)

The scene field `robots[].ik.backend` selects `local_lm` (default) or `mink`. `IkProblem.from_binding(binding, descriptor, options)` takes joints, limits, mount and home pose from the model; no robot names are built in.

| Backend | Method |
|---|---|
| `local_lm` | Levenberg-Marquardt with joint limits (numpy, mujoco). Stops at 0.1 mm / 1 mrad or after 100 iterations. Position has priority over orientation. Repairs self collision with 0.01 m clearance |
| `mink` | QP with [mink](https://github.com/kevinzakka/mink) and daqp, at most 60 iterations. Self collision avoidance is on by default. In `robot_ik` and waypoint motions it also keeps distance to the scene; `local_lm` reports this as unsupported. mink is in the main environment; `tools/env/requirements-ik-mink.txt` installs it elsewhere |

**Common rules**
- The search starts at the last accepted solution, else at the live joints.
- A solution may not jump further than `max_joint_jump` (0.5 rad) + `jump_per_metre` (4 rad/m) x target step. A solution beyond that is not used but reported. `max_joint_jump: null` allows jumps.
- If the first solve misses 1 mm / 0.01 rad or collides with itself, it restarts from `local_restarts` (2) near seeds, home, the middle of the range and `restarts` (8) seeded random poses.
- Dragging in the editor uses at most 2 iterations and 2 restarts per stage within the budget.
- The same input gives the same result unless the time budget runs out.

**Warnings** (never block): `residual`, `configuration_switch_avoided`, `self_collision`, `scene_collision`, `path_scene_collision`, `objective_fallback`, `budget_exhausted`. Each has an English `message`.

**Agent objective** ([objective.py](ik/objective.py), API_VERSION 1): a Python file with one of two forms.
- `residuals(ctx, q)` for both backends returns one or several dicts `{'r': residual vector, 'weight'?, 'jacobian'?: k x len(ctx.joints), 'name'?}`. A missing Jacobian is computed numerically. `local_lm` first reaches the TCP target and then reduces the residual without losing it; `mink` adds the residual as a QP task.
- `build(ctx)` for `mink` returns `{'tasks', 'limits', 'constraints'}`; optional `update(ctx, built)` runs before each solve.
- `ctx` holds api_version, backend, instance, tcp, joints, actuators, qpos_indices, dof_indices, lower, upper, tcp_frame, home, home_full, centre, mount_pose, model, data, seed, previous, goal_local (robot base frame, position + wxyz), qpos, params, state and log(msg). With mink also mink, configuration, dt, default_tasks, default_limits and default_constraints.
- The file is loaded only if the worker sets `allow_objectives`, and its SHA256 must match. It runs in the worker with the user's rights and **without a sandbox**. Commands accept only JSON `params`, never code or paths.
- If the objective fails, returns bad numbers or takes more than 1.5 x the budget, the default objective is used and `fallback.reason` says why. After 5 late solves in a row it is disabled.

[records.py](ik/records.py) copies the objective file into the run folder and writes the backend versions. [key_poses.py](ik/key_poses.py) compares the key poses of a plan with a recorded trial.

**Public command `tcp_target`:** instance, position (m), unit quaternion (xyzw), optional tcp (default `default`) and `ik: {params?, max_residual_m?, max_joint_delta?}`. With `max_residual_m`, a solution with a larger position error is refused. The runtime starts from the last accepted target of that TCP. While the simulation runs or during a drag the budget is 30 ms (`commands.INTERACTIVE_IK_BUDGET_S`); single targets have no time limit, so the result does not depend on machine load. A command of kind `actuators` clears all TCP targets of the instance; reset clears them too.

TCP and waypoint motions use the joint speeds declared by the pack; the acceleration limit reaches the chosen speed within 50 ms. With `base="fixed"`, the actuators in `channels.base` of a wheeled robot are not part of the joint speed limit.

## Verifier plug-in interface

`adapters.verified.scene_with_verified_options(config, cache, *, verify=None)` calls a verifier when a scene runs a composed robot with other solver options or another control rate than the recorded ones. The verifier is `verify(pack folder, provenance, options, control_hz, cache)` and raises if the robot does not pass. The order is: argument `verify=`, then `register_verifier(fn)`, then `DEFAULT_VERIFIER = "ars.world.robots.parts.verification:recheck_scene"`. The default is imported only when it is needed, so the runtime does not depend on `parts`. This is the only accepted link from the robots runtime to `parts`.

## Modes and limits

- Imported MJCF needs `solver=mujoco`. The default integrator is implicitfast; njmax and nconmax are estimated for the scene unless they are set.
- One OneWay soft body with one robot is allowed. The Host works with one actor plus imported robots, but its `contact_points` and `contact_impulse` feedback refuses robots.
- Robot states use `ars.robot-state.v6`; [records](../../base/records/INTERFACES.md) reads the older formats.
- Cameras and sensors in a robot are declarations only. [world.render](../render/README.md) makes images and scans.
- A model that loads is not automatically qualified for dynamics or grasping; run the [playtest](README.md#playtest).

## Importer limits

The version is `IMPORTER_VERSION = ars-mjcf-19` and is part of the cache key.

- MuJoCo MjSpec compiles the source and overrides. The effective `solref` and `solimp` of each geom are written out. ARS does not repair source physics. Generated geometry that cannot be matched is refused.
- A linear equality `slide = b + k * hinge` with `0 < abs(k) < 1` is written as `hinge = (slide - b) / k`. In the first form MuJoCo lets a slide with a small lead sink under gravity.
- Includes are expanded in memory; repeated or circular ones are refused.
- Models with MuJoCo history (delays, sensor history) or user data are refused, and so are stateful actuators other than `filterexact` (feature `stateful_actuator`) and those below.
- **DC motor** ([dc_motor.py](actuators/dc_motor.py)): one input `voltage`, `pos` or `vel`, without state. Refused with `UnsupportedPhysics`: `ff`, `none` and combined inputs (`dc_motor_input`); `inductance`, `thermal`, `lugre`, `ki`, `slewmax` (`stateful_dc_motor`). Change the electrical constants in the MJCF; only ctrlrange can be overridden. The IR row has a `dc_motor` entry with stall torque and free speed.
- **PID** ([pid.py](actuators/pid.py)): one input `pos`, `vel` or `ff`; combined inputs are refused (`pid_input`). `ki` and `slewmax` add one state each. When ARS writes a state, the slew state is set to the current ctrl and the integral to zero. Checkpoints store both. Newton skips `<pid>`, so ARS adds the values after the import.
- **Plastic springs** `springyield` of joints and tendons ([plasticity.py](../physics/effects/mujoco/plasticity.py)): beyond the yield value the rest position moves. The plastic state is stored in checkpoints; `reset` restores the compiled rest position. Flex with `stressyield` cannot be imported.
- **Spool tendons** (`<geom turns>` in a spatial tendon) run on CPU only (`tendon_spool_cuda`); so do damped cables (`damped_cable_cuda`).
- Mass, center of mass and inertia of every body are taken from the MuJoCo compiler, because Newton computes hollow meshes differently.

## Checkpoint parts

`checkpoint.identity(execution)` checks packs, source files, attachments and the prepared bundle again and stores content and bindings without absolute paths. `portable_config(config)` removes only asset paths that can move; mounts, parameters and content hashes stay. Of the environment map (`lighting.environment.hdr`) only the file name stays. `portable_assets(records)` removes the fields that only name the Git checkout of the sources; a checkpoint is compared without them, so it is also valid in a sealed scene. For `ik.objective` the file content is checked too. Bindings are found per instance, not by names such as "left" or "right". A checkpoint needs the external asset files; it does not contain them.

## Scene objects

Each entry of `SceneConfig.objects` has the fields of ModelRobotInstance without attachments. Its semantics may hold only `home`. Channels, TCPs, actuators, equalities and tendons are refused. Objects are not part of bindings, TCPs, actuator commands or the robot identity in checkpoints. Their labels are `<instance>/<model>/worldbody/...`.

## Part catalogue query

`ars robots parts search --class arm --where "ars:mass_kg<20" --limit 50 --cache-root <cache>`, or `--query <json>` with schema `ars.robot-part-query.v1`:

| Field | Meaning |
|---|---|
| `class`, `product` | Node of the class tree; also plain names (`panda` finds `franka.panda`). Without a match the error lists similar ids |
| `where[]` | Conditions with `= != < <= > >= in under exists missing`. A missing number does not match |
| `mounts_on` | Pack path or standard id |
| `related[]` | Relations; `direction` is `in` (default) or `out` |
| `levels` | Accepted evidence levels for `where` and `related` |
| `include_unknown` | Also lists parts without the requested number in `unknown` |
| `fields`, `sort`, `limit` | Output columns; sort key, `-` for descending; at most 100 rows |
| `scope` | Parts (default), `space` (generated assemblies) or `all` |

The result has `parts`, optional `unknown/unknown_count`, `total`, `truncated` and `edges_considered`. `parts tree [node] [--depth N]` returns the class tree with counts, `parts graph <id> [--type T] [--in|--out] [--transitive]` the relations. The index is cached in `<cache-root>/run/robot-cache/parts-index/` by the hash of its input files.

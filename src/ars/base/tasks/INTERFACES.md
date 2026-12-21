# ars.base.tasks interface

Source: [definition.py](definition.py). This module parses plain data and starts no engine.

| Interface | Result, checks and side effects |
|---|---|
| `load_task(path)` | Reads the task and its scene and returns an immutable Task with task_sha256 and scene_file_sha256. schema is ars.task.v1 or ars.task.v2; scene is relative to the task file; scene_sha256 is checked against the file bytes. Unknown or missing fields, wrong hashes or ranges, and any graph/graphs/solution_graph key raise ValueError; IO errors pass through |
| `Task.episode(episode_id)` | Returns episode_id, seed and instruction. The id is a non-negative int (not a bool); seed = self.seed + id; the instruction index is seed % len(instructions) |
| `Goal.parse(raw)` | Returns an immutable Goal; refuses unknown kinds and fields, invalid children and numbers |
| `Goal.references(path="goal")` | Yields `(path, field, role, name, leaf)` for each leaf reference; role is a key of `GOAL_REFERENCE_FORMS` (body, object joint, effector) |
| `Goal.check(scene, bodies=None, joints=None, path="goal", *, joint_types)` | The rule for names in a Goal, see "Goal subjects" in [motion.md](../../agent_workflows_verified/refs/motion.md#privileged-plan-and-goals): a body is a scene body or `<instance>/<link>`; an object_joint is `<object>/<joint>`; an object_state is a name in `object_state_names(scene)`; a joint is an effector id with an index below its joint count. Compiled labels are resolved with `base.contracts.scene.rules.resolve`. Returns a list of errors with leaf path, name, rule and existing names |
| `Goal.bind(scene)` | Raises `GoalReferenceError` (a `TaskError`) if `check(scene)` finds errors, else returns None |
| `TaskError` | A `ValueError` for content that the author can fix (fields, Goal, budgets). Errors of scene loading and hashes are plain ValueError |

The Task fields `name, scene, goal, max_steps, terminate_on_success, seed, instructions, task_sha256, scene_file_sha256` have no Python defaults. In JSON, name is an identifier (`[A-Za-z][A-Za-z0-9_-]*`); `seed` defaults to 0 and is a non-negative int; `terminate_on_success` defaults to true; max_steps is a required positive int; instructions is a non-empty list of strings.

v1 and v2 may have `start_state` (see the [README](README.md#randomised-start-state-start_state)). `ars.task.v2` may also have `policy` (the fields of `ars.agent-policy.v1` without schema). An evaluation session uses it when no policy file is given; `arms` lists several arms, see [agent tiers](../../../../docs/specs/agent-tiers.md).

The Python fields of a Goal are `kind` (required), `of=()`, `subject=""`, `index=0`, `lower=0.`, `upper=0.` and `seconds=0.`. JSON must still give the measurement: body_axis and joint need subject and index, and an interval needs lower or upper, finite and in order. The body_axis index is 0..2 in meters. The joint index is the local joint of the effector in its own unit. all, any, at_least and sequence need at least one child; once, hold_for and always need exactly one. hold_for needs seconds >= 0 (simulated time); other combinations refuse it.

Comparisons go through `goals.within` / `at_most`: the limits are widened by BOUND_ULPS (4) machine epsilons of the dtype of the value, times |limit|. A limit of 0 and integers are compared exactly; Python floats count as float32. hold_for uses the same tolerance (`held_for`). Direction cosines come from a normalized quaternion and are clipped to [-1, 1]. The batched GoalProgram uses the same comparison.

Latches and timers belong to the evaluation of one episode and are not written into the Goal. End conditions and the action protocol are in [evaluation](../../app/evaluation/INTERFACES.md).

## Outcome goals

Every interval accepts a finite `lower`, `upper` or both, inclusive. Omit the irrelevant side.
For example, a lift needs only a minimum height, a force limit only a maximum.
An open side has no JSON value. Batched RL uses infinity internally and the finite boundary as target.
One-sided progress errors use native units (angles in radians).

- `any` needs a nonempty `of`. `at_least` takes integer `k` or `fraction` in (0,1], rounded up to a count.
  Host and RL evaluate all children each sample. Reward is satisfied count divided by required count, capped at one.
- Host `sequence` takes ordered `of` waypoints. A later sample must satisfy each successive waypoint.
  `hold_for`, contact accumulation and indentation start on the previous hit, or at trial start for the first waypoint.
  Optional `max_gap_s` limits each adjacent gap in simulation seconds. Retries count. Completion latches.
  By default a waypoint that already held before the previous hit counts at the next sample. With `"strict": true`
  each waypoint must first be false after the previous hit, so an effect made too early must be undone and redone.
  Only conditions that no earlier waypoint required are looked at, so repeating "still clean" in a later step is fine.
  A momentary dropout of a new condition counts as undone: order steps by position or state, not by contact force alone.
  A waypoint that holds at the start and should count anyway belongs outside a strict sequence.
  Reward is reached prefix fraction. Time and memory scale with the number of waypoints and their child states.

### Replay limits

- The four region names share the same host test. `subject` is a name or list. A body contributes its origin or
  body-local `points` (m), an instance its root, a cuttable its current piece centres and a particle set its particles.
  Give an explicit link for ambiguous roots. A box takes half sizes and a cylinder takes radius and half height
  in metres about `axis` (default z), centred at `position` in `frame`. Alternatively set `region` to a declared
  fill or particle_options container name alone. Whole liquids use recorded active counts and fractions. Other
  members and mixing need the local voxel mask recorded by trials using a named goal (one bit per voxel before
  hex encoding). No implicit shape is assumed for ordinary bodies.
- `stat` is fraction (default) or count. An empty selection gives zero. For cuttables only, select by inclusive
  `min_volume` and/or `max_volume` (m³), or `from_region` with box or cylinder and optional position and axis
  in the uncut rest frame. For example, `"from_region":{"box":[0.1,0.1,0.1],"position":[0.1,0,0]}` selects
  centres at the positive end. Filtering precedes counting. Requires recorded local piece centres.
- `contact_force` (N) and `contact_time` (s) take a working link or instance as `subject` and optional `targets`
  (rigid names or world). Omission matches any external contact. Legacy force `other` maps to a singleton list.
  Particles and deformables cannot be targets. Requires solved `contact_pairs` recorded by a supporting backend.
  Time adds intervals with positive force at both ends. For wiping or stirring, set `min_speed` (m/s) to require
  motion relative to the same contacted body at either the origin or any supplied local point. Omit it for pressing.
  Sampled displacements miss motion between samples. Cost includes readback and a target scan per pair.
- `mixing_index` takes disjoint member groups `subject` and `other`, plus optional `additional` groups.
  Types are inferred. Legacy `material` is optional. The default grid bisects each local axis. Override with
  `cell_size` (m) or `grid` counts per axis. Each point has equal weight. The index divides the occupancy-weighted
  mean within-cell label variance by overall variance, from zero (segregated) to one (equal proportions).
  Missing groups or fewer than two occupied cells fail. Sparse cells and subcell separation limit interpretation.
  Require retention separately. Region and mixing work scales with points plus body label lookups.


## Task v2 and object goals

`text` is required and not empty. `plan_id` and `scene_file_id` are optional SHA256 values. `roles` is a non-empty list of `{role, tier, policy_sha?}` with unique roles and tier 1, 2 or 3. `terminate_on_success` must be true. `Task.to_dict()` holds the absolute scene path for reading on the same machine; it is not a manifest of a sealed package.

`budgets` is optional. The defaults are in [episode.json](../contracts/episode.json); tokens count output tokens only. A task may set any positive value; all but wall_s are ints. The effective max_steps is the smaller of max_steps and sim_steps. `Budgets.exhausted(usage)` returns the first field that reached its limit or an empty string. tokens and turns map a session id to its count and are compared per session; the others count per episode.

Goal kinds (all can be combined):

| kind | Fields and meaning |
|---|---|
| object_joint | subject=`<object>/<joint>`, lower and/or upper; rad for hinges, m for slides; only scalar joints |
| object_joint_velocity | Signed speed of the same joint; rad/s or m/s |
| object_state | subject=a published `object_states` name (state variables of the behavior sidecar), lower and/or upper |
| object_link_axis | subject=`<object>/<body>` or a free body, index=0/1/2, lower and/or upper; frame is world (default) or another body; axis=null gives the position component, axis=0/1/2 the direction component of that body axis in the frame |
| body_speed | subject=body or `<instance>/<link>`; stat=`linear` (default, speed of the center of mass, m/s) or `angular` (rad/s). For "at rest" give only upper |
| relative_pose | subject A, frame B; position[3] and quaternion[4] are the target of A in B; position_tolerance is a distance in m, angle_tolerance the shortest rotation in rad |
| surface_polished | surface with polish, optional region; gloss in [0,1] (0 = roughness before polishing, 1 = after); fraction in (0,1] of the area that must reach it |
| cut_angle | subject=cuttable; axis=0/1/2 (body axis); angle in rad between cut normal and axis, 0 = across, pi/2 = along; index picks a cut, else stat (mean/min/max) over all cuts |
| piece_extent / piece_aspect / piece_face_angle | subject=cuttable (all pieces) or `<object>/<n>`; extent is an edge of the oriented bounding box in m (index 0 longest .. 2 shortest); aspect is index 0 long/middle, 1 middle/short, 2 long/short; face_angle is the inner angle of two neighboring cut faces in rad; stat combines pieces |
| contact_force / contact_time | Sum of solved normal forces between subject and optional targets in N, or accumulated contact time in s, see above |
| contact_patch_area | Area of the largest contact patch between subject and optional targets, m^2 |
| indentation | subject=cloth, soft body, granular material, liquid or cable (or a set of it); entries that emit or remove particles are refused; index=axis of frame; depth along -axis relative to the first sample in m; stat=max is the deepest point |
| particle_set_axis | subject=particle set, frame, index, stat; stat=extent is max-min along the axis in m (thickness or loft of a cushion) |
| crease_angle | subject=cloth_uipc paper or cloth; fold angle in rad; other=`valley`/`mountain`; pick a full-width crease by index/stat or points=[a,b] |
| fold_line_error | Largest distance in m of the crease from the target line points=[a,b]; stat=`max`/`straightness`; frame defaults to `rest` |
| fold_alignment | 3D distance in m between edges or corners and their mirrored points after folding along points=[a,b]; stat=`max`/`mean` |
| sheet_layers | Number of layers; stat=`max`/`median` |
| sheet_flatness | Flatness in m of the sheet or its panels; stat=`height`/`thickness`/`rms`/`panel`/`panel_rms` |
| sheet_outline | Folded outline in world XY; stat=`rectangularity`/`extent` (index 0 long, 1 short side)/`aspect`/`coverage` |
| rod_path / rod_end / rod_route / rod_twist | subject=rod or cable. path: distance of the nodes from the polyline points, m (stat). end: distance of index 0 (start) or 1 (end) from position, m. route: number of pegs passed in order (a node within position_tolerance; with axis, the distance to the line through the peg). twist: total twist in rad, rods only |
| point_in_region / particles_in_region / bodies_in_region / pieces_in_region | subject is a name or list; region is a declared container, `{"box":[hx,hy,hz]}` or `{"cylinder":[r,half height]}` (about axis, default 2) centered at position in frame; the value is a fraction or a count (stat) |
| beanbag_shape | subject=particles of a filled shell; stat=x, y, z, loft, dent, rim, drape, penetration (m) or leaks (count); lower, upper. [Definitions](../../../../examples/fluids-granular/beanbag/README.md) |
| surface_pattern | subject=`particle_options.surface_fluids[].name`; metric such as `volume_ml`, `base_absorbed_ml`, `surface_absorbed_ml`, `fill_fraction`, `coverage`, `symmetry`, `heart_iou`, `tulip_iou`, `lobe_count`, `centroid_offset_m`, `edge_width_mm`; lower, upper |
| surface_canvas | subject=writing surface; metric `total_ink`, `inked_fraction`, `stroke_length_m`, `target_iou`, `target_f1`, `target_recall`, `target_precision`, `wet_fraction`, `mean_wetness`, `absorbed_ml`, `evaporated_ml` or `bleed_spread`; lower and/or upper |
| display_text | subject=name in `writing.displays`, text=the exact full text |
| button_sequence | buttons=watched key joints, expected=order, pressed and released=joint positions (m or rad, different). Each key must be released before the next press; two keys at once fail; it holds only after all keys are released |
| temperature | subject=thermal node, lower and/or upper in K |
| film_state | subject=cloth_uipc film; metric such as `peeled_fraction`, `film_detached`, `film_torn`, `bonded_area`, `peel_force_n` (`FILM_METRICS` in `base.contracts.scene.cloth_uipc`); lower and/or upper |
| particle_load | subject=body; downward force of particles in the last rigid step, N; lower, upper; needs `particle_options.coupling` = `two_way` |
| during | of=[condition, start, end?]. The window opens when start first holds and closes when end holds (that frame is not judged). In the window the condition must hold in every frame; one violation latches a failure. If the window never opens, the goal holds |
| python | statement and obvious, one sentence each; source is `def check(s):` and returns a bool or (bool, {name: number}). Limits are in [python_goal.py](python_goal.py): no imports, no while loops, no names with underscores, no assignment into objects, step and time budget, the first sample is run twice and must agree |

Quaternions and world axes follow `ars.base.contracts.world_frame`. `Goal.bind(scene)` checks scene entities; link and joint names of imported objects are resolved from the published body_names/articulations during evaluation. `Goal.to_dict()` writes only the fields of its kind.

`TASK_FIELD_TAGS`: text, instructions and budgets are meta (tiers 1/2/3); goal, start_state and plan_id are world (tiers 1/2); the rest is structure (tiers 1/2). All `GOAL_FIELD_TAGS` are world.

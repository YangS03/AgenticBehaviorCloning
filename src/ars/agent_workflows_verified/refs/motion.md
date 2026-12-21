---
name: motion
description: Robots and bases, the task card, plans and native MuJoCo planning.
mode: on_demand
readers: [build, worker, builder, finisher]
stage: build
order: 130
---
# Robots, task card, plans, and native MuJoCo

## Robots and bases
<!-- need: contract: robot provisioning, draw protocol, composition, and base rules | evidence: ROBOT.md, guides/human2sim/motion.md, HUM-20 -->
- Use resolved robots; never import/download/invent robots, edit generated manifests, or put packs in `.agent/` (project packs go in scene).
- `draw` in `robot_spec.json`: search (`ars robots search`/`ars_robot_parts_search`; check `has_end_effector`), compose ~5 distinct candidates (gripper/hand on bare arms unless intended; draw prefers EE), check (`ars_robot_check`), call `ars_scene_set_robots` with `draw:{candidates:[...]}`, keep only the drawn robot. Max 1 redraw (`draw:{redraw_reason}`) after measured/trial failure (`HUM-20`).
- Else prefer existing packs; compose via ars_robot_compose (ars_robot_part_families, ars_robot_design_fixture). Place bases on modelled supports/floor, clear of scene/robots, reaching Goal start/end (ars_ik scene_avoidance, include_base for mobile).
- Relocations: prefer an arm composed onto a mobile root (`dynamic_planar`, quadruped, humanoid), drive it (`ars_base_move`), record `by:{"base":"<robot>"}`; else `by:{"fixed":{"cause":"reach|space|unavailable","reason"}}` in `embodiment.relocations` and `log.md`. (Virtual bases `planar3`/`floating6`: state replay only, refused in scenes.)
- Check finger pads (`ars_frames` `geoms=true`; hands list fingertip TCPs in `ars_robot_model`) and jaw opening before grasping (TCP != pad face); hands use `ars_hand_ik`, ramped `target_force`, `ars_contact_forces`. Held start: pads closed on the object (`initial_joints`, `initial_ctrl`), no weld.

## Task card and variable parameters <!-- human_video -->
<!-- need: contract: task-card and params schemas and scoring criteria | evidence: recon_agent/card.py, reference/records.md, base/tasks/definition.py:146-153 -->
Write `<D>/evidence/task-card.json` (ars.h2s-task-card.v1) from video-analysis.md and inventory.json before the plan:
- `statement`: the [task text](refs/task-text.md) (`task.json` `text`), everyday names, no internal/underscore names. `difficulty`: 1 line <= 30 words. `human_s`: positive seconds.
- steps[]: scored states only (end state + vanished prerequisites in once; never route/grasp/carry/staging); one observable object sentence + Goal + video: {frames, contacts}. keep[]: held throughout (always).
- adjustments[]: {id, kind, text, why, frames, objects, ...} (drop_step: replaces; keep_instead: replaces, keep; add_prop: object; relax_tolerance/change_end_state: steps). Drop only for evidenced infeasibility or unchanged contact.
- Tolerances: on/in X = over X within 10% largest dim above rest height held 0.5 s; upright = 20 deg (`object_link_axis` `index:2, axis:2, lower:cos(20 deg), upper:1`); lever/door = past midpoint; loose = in/on the named support (band only if distance is the purpose); counts `at_least`/fraction. CLI: `"$ARS_PYTHON" -m {{module}}.card goals|check --scene <root>`.

```json
{"schema":"ars.h2s-task-card.v1","statement":"Put the three cups upright on the tray.","difficulty":"Full cups spill if tilted.","human_s":12,"steps":[{"id":"place","text":"All three cups upright on the tray.","goal":{"kind":"hold_for","seconds":0.5,"of":[{"kind":"all","of":["..."]}]},"video":{"frames":[180,220],"contacts":["c1"]}}],"keep":[],"adjustments":[]}
```

`<D>/evidence/params.json` (`ars.h2s-params.v1`): `path` resolves to a `scene.json` number (lists match by `name` then index); `range` holds that value; `role` is `diversity` or `difficulty` (`harder: "up"|"down"`):

```json
{"schema":"ars.h2s-params.v1","params":[{"path":"objects/container/position/0","range":[-0.2,0.4],"unit":"m","role":"diversity","evidence":{"level":"inferred","cue":"surface width"}}]}
```

## Privileged plan and Goals
<!-- need: contract: recon-plan v1 schema, Goal predicate kinds, and feasibility binding | evidence: recon_common/docs/PLAN.md, SCHEMAS.md:4-9,45-58 -->
Stage media (`ProjectStore.put_bytes`) and save plans (`ars.recon-plan.v1`) via `ars.base.project.plan.save_plan(store, raw)`. Sim-shot `camera` = keyframe `camera` (`ego` for videos). Optional `student_hint`: qualitative/robot-relative only (no coordinates, angles, internal IDs, privileged images).

```json
{"schema":"ars.recon-plan.v1","task":"example","video":{"sha256":"<sha>","fps":30},"steps":[{"id":"open","text":"Front cam: drawer open.","keyframes":[{"t_s":1.0,"frame":30,"sha256":"<sha>","camera":"ego"}],"sim_shots":[{"sha256":"<sha>","camera":"ego","state":"build"}],"done_when":{"kind":"hold_for","seconds":0.5,"of":[{"kind":"object_joint","subject":"drawer/slide","lower":0.15,"upper":0.4}]},"key_poses":[],"evidence":{"done_when":{"level":"observed","source":"<sha>"},"key_poses":{"level":"assumed","cue":"trial"},"sim_shots":{"level":"observed","cue":"frame 30"}}}]}
```

Goals (`Goal.parse`, m/rad/xyzw): `all` (`of`>=1), `once`/`always` (`of`=1), `hold_for` (`of`=1, `seconds`>=0); `object_joint[_velocity]` (`<obj>/<joint>`), `object_state`, `body_axis` (`subject`, `index` 0..2), `object_link_axis` (+`frame?`, `axis?`), `body_speed` (`upper` = at rest), `relative_pose` (`subject` pose in non-world `frame`, tolerances), `joint` (effector id, `index`), `surface_clean` (`surface`, `threshold`, `region?`), `particle_set_axis`/`particle_set_distance`, `piece_count`/`piece_volume`, `liquid_volume` (`subject`, `container`, mL). Body subjects: `bodies[]` name or `<instance>/<link>` (never bare instance; free joints are not `object_joint`).
More (`base/tasks/INTERFACES.md`): `during` (one phase), `sequence` (`strict`: wrong order fails), `point_in_region`/`particles_in_region` (body parts, contents), cut, force, rod, stitch, sheet, `surface_polished`, `particle_load`/`surface_pattern` (two-way), `beanbag_shape`; `python` if evident.
Two cases end-state leaves miss: a step that must happen on the way but leaves no trace at the end (a container is visited, a lid lifted, an item weighed or poured) goes in as `once` on that state; a constraint that holds only during part of the task (carried upright, kept level, lid kept on while moving) goes in as `during` `[condition, start, end?]` — not `always`, which would wrongly apply it to the whole run.
Feasibility (`steps[].evidence.feasibility: {path, sha256}`): `scene_sha256`, `step_id`, `step_sha256` (sans `evidence.feasibility`), `coverage: {actions_complete, key_pose_indices}`, `robots` (all joints/actuators `[min, max]`), `conditions` (`execution` + `precondition`).

## Native MuJoCo planning
<!-- need: failure: tool-stepping is 70-100x slower, while native MuJoCo contacts diverge from CUDA | evidence: recon_common/docs/MUJOCO.md -->
- `from ars.world.scene.native_scene import native_scene; ns = native_scene("<scene>"); ns.sync(state); ns.control_step(n)` is 70-100x faster for mink IK, clearance (`mj_geomDistance`), and paths (ARS xyzw, MuJoCo wxyz).
- Never accept a grasp, Goal, or trial from native MuJoCo: its contacts differ from MuJoCo-Warp CUDA and it lacks scripts, rules, cloth, cameras, and Goals.
- Servo squeeze = over-closure (`kp * (target - measured)` clipped by `ctrlrange`/`forcerange`). MuJoCo 4 packs: `springyield`, winch spools (CPU-only), `<dcmotor>`.

For a fixed-base mount comparison call `ars.world.scene.mounts.compare_mounts(native, base=..., site=..., joints=[...], mounts=[[x,y,z,qx,qy,qz,qw],...], targets=[[x,y,z],...])`. Use native body, site and joint names. Append xyzw to a target to fit orientation. Each endpoint reports position error in metres, requested orientation error in radians, and penetrating obstacle bodies.

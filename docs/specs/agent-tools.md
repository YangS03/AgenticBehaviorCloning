# Agent tools

This page is the full manual of the ARS tools that an agent can call. The tool list that the agent receives (MCP `tools/list`) holds only one or two sentences for each tool, with its node of the capability tree at the end, `(tree <id>)`. A build session finds the section for a node with `ars_capability_get <id>`. Paragraphs that several tools share are under "Shared notes".

"Class" is the capability class that a session needs to see the tool; see [agent tiers](agent-tiers.md). Objects accept only the listed keys, and unknown parameters are refused. Writes ask the user for approval unless the section or the session settings say otherwise.

## Long calls: RUNNING and BUSY

After 600 s, a started call returns `RUNNING`, its `call_id` and elapsed `running_s`. Repeat the call with the same arguments and its `call_id` to collect the result. A new call without an ID executes again. The next call in the session discards other finished results. A queued call returns `BUSY` with `waiting_for` and `waited_s` and leaves the queue. Retry it when the gate is free. Pause interrupts the caller's active motion.

ars_checks and a render with samples (no `compare_frames`) answer `RUNNING` after 20 s and go on in the background, so the agent can keep working. Once one ends, its result comes once in the next reply's `finished_calls` (`{call_id: {tool, result or error, stale?}}`); `stale` says the scene HEAD moved since the run read its commit. Calling it with its `call_id` waits for it instead. The same call on the same HEAD joins the running one. Trials start after running checks end; the seal and a records write that names a render's files wait for it.

## CLI progress

Work loops emit progress to stderr. Worker startup emits `ARS_STARTUP` (`ars.startup-stage.v1`) at each stage. CLI steps, checks and frames emit `ARS_PROGRESS` followed by JSON with `schema="ars.progress.v1"`, `stage`, `done`, optional `total` and `elapsed_s`. Each stdout or stderr line restarts the subprocess stall window.

## Shared notes

### object-spec

The `spec` of `ars_asset_check` and `ars_scene_add_object`:

Object source. {"kind":"primitives","geoms":[{"type":"box|sphere|cylinder|capsule|ellipsoid","size":[...],"pos":[x,y,z],"quat":[x,y,z,w],"rgba":[r,g,b,a],"name":"..","density":kg/m3}],"free":true,"density":500}; generated geom types take named parameters in metres instead of size (axis +Z, origin at the bounding-box centre): cone {radius,height}, frustum {radius_bottom,radius_top,height}, hemisphere {radius}, wedge {half_extents}, rounded_box {half_extents,radius}, prism {sides,radius,height}, torus {radius,tube_radius}, tube {radius,inner_radius,height}, cup {radius,height,wall,bottom} | {"kind":"mesh","dir":"&lt;folder under .agent with OBJ/STL (+MTL/PNG)>","collision":"coacd|hull|none","density":..|"mass":kg,"rgba":[..],"scale":1,"free":true} | {"kind":"mjcf","dir":"&lt;folder under .agent>","entry":"&lt;file>.xml","blender":"&lt;export dir its meshes come from>"} | {"kind":"import","file":"&lt;.glb/.gltf/.ply/.off/.obj/.stl under .agent>","scale":1,"up":"+Z","collision":"coacd","mass":kg} | {"kind":"library","id":"&lt;asset_id from the retrieve search>","scale":1,"format":"glb|mjcf","free":true,"density":kg/m3}: the server copies the record into .agent/library/&lt;name>/ (GLB import, or its MJCF pack for articulated records and others the library keeps as a pack; scale, free and density only for GLB; density replaces the record's mass guess) and records asset_source (library id and path, sha256, format, licence). Blender: in .agent/ run python -m ars.world.assets.build.blender &lt;script> &lt;dir> (the script exports GLB to the path after --), then use {"kind":"import","dir":"&lt;dir>"}; it prints the exact next step. Optional mesh CoACD options: threshold (concavity tolerance, 0.01..1, default 0.05) and max_pieces (hull count limit, 1..64, default 16). Sizes are MuJoCo half extents / radius / half length in metres; the object frame origin is its position.

### inspect-views

Views, samples and objects of `ars_view_visibility`, `ars_view_coverage` and `ars_view_change`:

Views: designated `cameras` (default all, rendered at most `height` rows) and proposed `views` {id, eye, target, fov_deg, width, height} that need no scene edit. Samples: indices `at` (negative from the end), every `every`-th, and the first-hold samples of `goals` [{name, goal}]. objects: scene instances or &lt;instance>/&lt;glob> over shape labels (default: the goals' objects, else every object). Numbers only, no verdicts; the full rows go to .agent/&lt;out>/inspect.json. Cost: a GPU subprocess (scene compile, then a few ms per view, sample and object).

### stop_if

`stop_if` of `ars_tcp_target`, `ars_robot_motion` and `ars_robot_waypoints`:

First term to reach its threshold after a physics substep. Force sums contact magnitudes per link.

Names: `links` are links of the moving robot as a leaf (`rh_ffdistal`), `<instance>/<leaf>` (as `ars_frames` names them; a composed robot's body labels nest under its parts) or the full label; an unknown link is refused with the instance's links, at most 40 of them. `entity` and `observe` take an object or entity name, `<entity>/<leaf>` or a full body label, as `ars_watch` bodies do.

`stop_if` and `observe` are refused in multi-world scenes and under Host/FBA coupling (cloth, soft volumes) or operation checkpoints: substep monitoring needs native physics in a single world.

A list of 1..16 terms, each with one positive threshold and its object: `{max_force_N, links?, against?}`, `{displacement_m, entity}`, `{tilt_rad, entity}`, `{effort_fraction (0..1], actuator}` or `{effort_fraction (0..1], joint}`. A single `{shape_pair, max_force_N}` object is accepted too. Names have 1..96 characters; `links` and `observe` are lists of 1..16 different names.

### tree-queries-fuzzy

Matching in `ars_knowledge_search` and `ars_capability_search`:

Ranked fuzzy search of this tree (Chinese substrings, English prefixes with typo tolerance, bilingual aliases; space-separated terms must all match). One line per hit: id, English title, kind, ancestor titles (the tools return English only; a Chinese query still matches). When the exact hits do not fill the page (or fuzzy is true), loose hits follow that match part of the query (any of its bigrams, characters or words), marked ~share.

### tree-queries-draw

Sampling in `ars_knowledge_sample` and `ars_capability_sample`:

Draw random nodes of the capability tree. Filter by under, kinds, levels and facts; weight uniform, balanced (every subtree alike) or fresh (rarely chosen first). One line per node, then the seed that repeats the draw.

## 1.1.2 Primitive objects

### ars_scene_add_object

Class: `scene-edit`, write.

Add a new object to the scene at `position` (metres, world, Z up; quaternion xyzw default identity): build + check, one approval, one commit, deferred reload (joint values of unchanged objects are kept). Use `objects=[{name,spec,position,quaternion?},...]` for parallel checks and one atomic commit. `replace=true` removes existing same-name objects and their unshared files in that edit. Find support heights with ars_state / ars_articulations body poses first. A mesh or import whose fitted collision (`collision` coacd) is not built within seconds is committed with one convex hull; the fitted pieces replace it in a later commit, reported once as `fitted_collision` in a later reply. Tools that read the running scene, checks, trials and merges wait for them.

Parameters:

- `name`: new identifier [A-Za-z][A-Za-z0-9_]\*
- `spec`: (see [object-spec](#object-spec)
- `quaternion`: unit quaternion xyzw

## 1.1.3 Mesh and CAD import

### ars_asset_stage

Class: `scene-edit`.

Write one input file (OBJ/STL/MTL/PNG/JPG/XML/GLB/GLTF/BIN/PLY/OFF/JSON/TXT/MD/PY) into the agent work directory .agent/ of the scene repository: `text` or `base64`, at most 512 KiB per call (append=true continues a file). Paths are relative to .agent/. Changes nothing in the scene.

## 1.1.7 Asset check and drop probe

### ars_asset_check

Pass `objects=[{name,spec}, ...]` for parallel preflight and build checks. Each result has its input index.

Asset builds stop after 10 minutes without output.

Class: `scene-edit`.

Build an object from `spec` in .agent/ and check it against the ARS asset contract (paths, OBJ/STL only, names, joints, Newton visibility rule, colours, &lt;=64 colliders, mass, MuJoCo compile, ARS prepare + Newton import). Returns the check report; the scene is not changed. Optional drop_probe samples a stationary packed mesh for one second per point. Supply radius and points [[x,y,start_z,inner_surface_z], ...] in object coordinates (metres).

A pack holds only .xml .obj .stl .mtl .png .jpg .jpeg .json files (AC-01), so no `.py`: behaviour scripts are installed by [ars_scene_set_rules](#ars_scene_set_rules) ([behaviour scripts](../../src/ars/agent_workflows_verified/refs/scene.md#collision-joints-and-deformables)).

Parameters:

- `spec`: (see [object-spec](#object-spec)

## 1.2 Scene object edits

Scene writes that change the running scene (ars_scene_set_*, ars_scene_add_object, ars_scene_move_object, ars_scene_remove_object) commit without a reload by default (status DEFERRED, `pending` = edits waiting, `checked` = what was checked before the commit). The running scene reloads once for all pending edits before the next tool that reads it (state, captures, IK/FK, physics, robot motion, trial start; `tools.LIVE_SCENE_TOOLS`), or with a write that passes `reload: true` (status RELOADED). A failed reload reverts every pending edit with one new commit; the error lists them and the reading tool does not run. ars_recording_render, the ars_view_* checks and ars_scene_object_model read the committed scene and do not reload. Camera and lighting edits (render fields only) are applied to the running scene, which keeps its simulation state.

### ars_scene_drop

Build tier, scene-edit. Release the named objects and keep their stable placement. An optional release height sets their starting Z in metres.

Supply `names` and optionally `release_height`. The result includes `stable` and each object's world position in metres (the centroid for deformables). A failed placement includes the watch's reason. A coupled placement saves the matching rigid and deformable state in the scene's optional `initial_checkpoint` reference. Reopen and trial start use that state.

### ars_scene_move_object

Class: `scene-edit`, write.

Set the placement (position and/or quaternion xyzw) of one scene object in the scene file: one approval, commit, deferred reload. The object restarts at rest at the new pose.

Parameters:

- `quaternion`: unit quaternion xyzw

### ars_scene_remove_object

Class: `scene-edit`, write.

Remove one scene object or root bodies[] entry and its files (model folder, pack, evidence) when no other object uses them. Use `names=[...]` to remove several in one commit. Reload is deferred.

### ars_scene_set_ground

Class: `scene-edit`, write.

Set the floor reference height in metres (world Z). It is the height of the implicit ground plane, which is on by default so nothing falls forever; implicit=false turns it off and needs a reason (your own floor covers every place an object can fall), recorded in the commit. Compile, commit and reload.

### ars_scene_set_params

Class: `scene-edit`, write.

Change MJCF attributes of named elements of one object, e.g. {"pot_g0.size":"0.1 0.1 0.01","pot.inertial.mass":"0.8"} (attributes: pos, quat, euler, size, fromto, axis, range, mass, density, friction, damping, frictionloss, armature, rgba, stiffness, springref): check, one approval, commit, reload. Initial joint positions: {"drawer_slide.initial":"0.15"} (slide m, hinge rad). initial_joints values are absolute positions in the joint range frame; MJCF ref does not shift them, so avoid non-zero ref on object joints. Restitution of the whole object: {"restitution":"0.8"} (0..1, the coefficient of restitution of all its geoms, replacing their solref; 0 = no bounce; [details](../../src/ars/world/physics/INTERFACES.md)). Both this and ars_scene_add_object return `contact_overrides` when the condim/friction/solref/solimp of a higher-priority robot geom apply to contacts of the object instead of its own (MuJoCo priority rule).

## 1.3 Scene and object model reads

### ars_scene

Class: `scene-read`.

Live summary of the ARS scene: entities, articulated objects with their joints, robots with TCP frames and gripper actuators, free bodies, capabilities, control_dt_s (s per control step), time, history, the control lease, scene_version, and per entity its root body world pose and world AABB (m, xyzw, from the current state).

### ars_scene_object_model

Class: `scene-read`.

The model of one scene object, read from the scene repository: its scene.json item (pack, placement, stored initial_joints), the pack manifest and the entry MJCF text (geom sizes and body offsets, at most 256 KiB). With ars_state body poses it gives support surfaces.

## 1.4 Scene revisions and diffs

### ars_scene_diff

Class: `scene-history`.

Structured diff of two scene revisions (default: the last edit): objects added, removed, moved, changed, MJCF parameter changes and files.

Parameters:

- `base`: revision, default HEAD~1
- `head`: revision, default HEAD

### ars_scene_revisions

Class: `scene-history`.

Scene repository timeline (newest first): commit, subject, tool, trailers, gate (ok | rejected | revert) and which revision the editor runs.

Parameters:

- `limit`: 1..200, default 20

## 1.5 Operation history and undo

### ars_history

Class: `history-read`.

The editor operation history (control-history records, cursor, can_undo/can_redo).

### ars_redo

Class: `history-write`, write.

Redo the next history record. Reports the record redone and what it restored.

### ars_undo

Class: `history-write`, write.

Undo the last history record (same as the editor's undo): restores the previous control target, does not rewind physics; stops at history boundaries. Reports the record undone and what it restored.

## 1.7 Scene evidence and build records

### ars_scene_write_evidence

Each payload replaces the entire named field by default. For a partial parameter map, pass `kind="params", mode="update"`. Replacement reports the number of removed keys.

Class: `scene-edit`, write.

Set sidecar field kind in evidence/&lt;object>.json to payload, preserving other fields. params maps element.attribute to evidence records (D15 estimates: level=inferred). Other kinds follow the documented sidecar, e.g. views, parts, limitations; parts roles: carcass|door|drawer|front|handle|shelf|panel|fixed (others are refused; fixed: a part the video shows never moving, which carries no joint). scope defaults to object (existing entity). scope=scene requires object=video and kind indexes, cameras, frames, correspondences, scale, camera_evidence, comparisons, embodiment or contacts; writes global evidence/video.json without an object identity. Recorded replay evidence is frozen. Alternatively entries=[{kind,payload}] writes once. One commit, no reload (status COMMITTED: the running scene never reads sidecars). scope=scene also takes contacts. Files the evidence names outside the scene or under .agent/ (absolute, ../, .agent/...) are copied to evidence/files/&lt;sha256[:16]>/&lt;name>, the field rewritten to that scene-relative path with its sha256. Writing the same bytes again returns UNCHANGED. Receipt uses sha256_prefix (12 hex) and count; a long receipt is cut to one total sha256_prefix and kinds. Rules and examples: [evidence and records](agent-tools.md#ars_scene_write_evidence).

### ars_scene_write_records

Class: `scene-edit`, write.

Commit reconstruction records into the scene repository: files maps a destination to a source path relative to .agent/ or absolute. Destinations: log.md (a .md source; it must keep every "> driver:" line of the committed log.md) or evidence/final/&lt;name> (.jpeg/.jpg/.json/.mp4/.npz/.png, at most 128 MiB each). Frozen replay masks cannot be overwritten. append (text) adds to the end of log.md in the same commit, so a log entry needs no staged copy; files may then be omitted. One commit, no reload (status COMMITTED); these files never change physics or trial identity.

## 2.1.4 Axial constraints and release rules

### ars_scene_set_rules

Class: `scene-edit`, write.

Replace axial constraints {id,joint,parent,anchor,axis?} and release rules {id,when:{joint,gte},then:{release}} using the scene contract; behavior (optional) sets the object behaviour sidecar (ars.object-behavior.v1: state, constraints, drives, Python script), or null to remove it. Layout: [behaviour scripts](../../src/ars/agent_workflows_verified/refs/scene.md#collision-joints-and-deformables) (sidecar and script in `.agent/behaviors/<name>/`, `script.path` relative to the sidecar). The tool checks and compiles the scene with that sidecar, then copies the sidecar and its script byte for byte into `behaviors/` (same relative layout), stores `behavior: "behaviors/<sidecar>"`, commits and reloads; the receipt's `behavior` gives the committed sidecar, script and script SHA256 (what each trial pins and replays). To change the script, edit it in .agent/ and call again: the old installed files it no longer uses are removed. A path already committed in the scene repository is stored as named. Look up ars_capability_search for the sidecar and script API.

## 3.1.1 Stains and wiping

### ars_scene_set_contamination

Class: `scene-edit`, write.

Declare stained surfaces and cleaning bodies. Fields: name, shape label, local AABB region?, named AABBs regions?, mask? (0..1, rows, or {shapes:[...]}: dots, patches, streaks, rings, scatter; projection surface|flat, side +|-, anchor [u,v] for surface only; surface is a one-sided decal measured along the surface; ars_capability_get 3.1.1), linear RGB color?, tools [{body,class,source,min_load?,reference_load?,rate?,radius?}].

### ars_surface_state

Class: `scene-read`.

Remaining contamination per surface and region (polish surfaces: polished fraction, mean gloss, friction). Optional grayscale PNG.

## 3.2.1.1 Cloth

### ars_cloth_state

Class: `scene-read`.

Current cloth centroid, bbox, world-XY raster coverage, stretch, height, set centroids, rigid contact loads (FBA contact rows or libuipc body wrenches), and host particle Goal leaf values (works for both libuipc and FBA cloth); for `cloth_uipc` sheets, also returns detected creases (`sign`, `angle_rad`, `span_frac`, `straightness_m`, `edge_alignment_m`, `rest_origin`, `rest_direction`, `world_origin`, `world_direction`), `layer_count`, `layer_count_max`, `flatness_m`, `panel_flatness_m`, `plane_rms_m`, `outline_extents_m`, `outline_rectangularity`, and sheet Goal leaf values (`crease_angle`, `fold_line_error`, `fold_alignment`, `sheet_layers`, `sheet_flatness`, `sheet_outline`). Units m, rad and N.

`cloth_faces_penetrating_rigid_hulls` counts each cloth face once if any part is strictly inside a particle-colliding box or convex collision mesh. Cloth–cloth crossings are outside this measure. Recorded health rows use the historical key `cloth_intersecting_triangles` for the rigid-hull count; the health summary takes the maximum over samples.

### ars_scene_set_deformables

Class: `scene-edit`, write.

Replace soft volumes (`softs`, two-way FBA) and cloths (`cloths`). **Backend choice** (`backend`: `'uipc'` or `'fba'`, optional): plain cloth (`softs=[]`, no `fba`/`contact_stiffness`) defaults to **`'uipc'`** (libuipc two-way IPC shell on MuJoCo, CUDA-only, 0 penetration, 15-80x faster at fine grids); passing volumetric `softs`, `fba`, or `contact_stiffness` selects **`'fba'`** (two-way FBA, also use `backend='fba'` for cloth+wiping, CPU runs, `newton_warp`, or low-friction μ<0.1 grasps where IPC cogging matters; see tree 3.2.1.3 for one-way VBD). `cloths` rows: grid rows with `name`, `center` [m], `size` [x,y] m, optional `spacing` m (libuipc defaults to 6 mm target floored at 15k verts, explicit finer spacing allowed up to 50k verts; FBA defaults to 8 mm floored by the 5,150-row budget), or mesh rows with `surface` (staged OBJ/STL relative to `.agent/`), `license`, `center`; `quaternion` xyzw, optional `fabric` (`terry`, `microfiber`, `jersey`, `fleece`, `woven_cotton` — reuses `FABRICS`/`FABRIC_STIFFNESS` priors; for libuipc maps shear G to stretch K=2G/(1-ν) [N/m] and shear_young 2(1+ν)G, bend B to DiscreteShellBending κ=B/2 [N·m], full thickness t to contact half-thickness r=min(t/2, 0.15*spacing) [m]), `areal_density` kg/m², `stretch` N/m, `bend` N·m, `thickness` m, `friction`, `color` [r,g,b], `sets`, `fixed_sets` (pinned regions; require existing `evidence/<name>.json` with `frame='world'` and cue). `cloth_uipc` options (uipc only): `colliders` (`auto_colliders=true` by default mirrors all scene rigid objects, robot links and static `PLANE` shapes two-way unless `auto_colliders=false`, which warns on unmirrored bodies; listed `colliders` override per-body friction), `tolerance` (`'tight'` default for accurate force feedback, `'fast'` visual-only), `ground`, `d_hat`, `max_dt`, `cloth_friction`, `collider_friction`, `proxy_stiffness`, `proxy_mass`, `proxy_rotation_factor`, `contact_resistance`. `softs` rows (FBA): `name`, `position`, `size` [x,y,z] m, `cells` [i,j,k], `density`, `young` Pa, `poisson`, `stiffness_damping=0`, `particle_radius`, optional `quaternion`, `sets`, `fixed_sets`. `fba`: FBA options (`face_contacts=true` tightens FBA `particle_radius` from 0.4*spacing to 0.25*spacing); `contact_stiffness` N/m is required for FBA cloth; `self_contact` defaults true. Optional `soft_iterations`, `substeps` (even for FBA), `solver_iterations`, `control_hz`. Finger-pad resolution and cost checks refuse before committing. `softs=[]` removes soft volumes; `cloths=[]` removes both FBA and libuipc cloths.

For bags use `backend="uipc"`, `softs=[]`, `cloths=[{"kind":"bag","name":"bag","center":[0,0,0.003],"handles":"loops","film":"ldpe"}]` and `cloth_uipc` options for colliders and cargo. Center is the base centre in metres. See [drawstring and handle scenes](../../examples/soft-goods/bags/README.md).

For plastic paper / origami sheets use `backend="uipc"` with `preset` (`paper`/`paper_80gsm`/`paper_90gsm`/`cardstock`/`foil`) and/or `gsm`, `triangulation` (`alternating`/`union_jack`), `plastic_bending`, optional pre-scored `creases`, and optional two-sided `back_color` (`tolerance="tight"` required for accurate creases).

A softs row `{kind: "cushion"|"pillow"|"bolster", name, position, fill?, size?, spacing?}` is a filled cushion (`base/contracts/scene/cushions.py`): it expands to a SoftGrid row with `shape` (rounded cushion/pillow planform with a pinched seam, or a round bolster), the fill's density/young/poisson, `plasticity` for the cotton fills (permanent compaction, re-fluffed by stretching) and `cover` (one smooth subdivision, rest UVs); fills `cotton` (default), `cotton_lumbar`, `memory_foam`, `latex`. Any SoftGrid field in the row overrides the expansion (`plasticity: false` keeps a cotton fill elastic). The scene's fba gets the validated defaults it does not set (neohookean, face_contacts with gap 0.02 m, 10 NSN linear iterations, the fill's Rayleigh damping: one fill damping per scene unless fba gives rayleigh_alpha/beta) and soft_iterations defaults to 15.

## 3.3.1 Liquids

### ars_scene_set_liquids

For calibrated free heaps, set the particle material to `rice_repose`, `sugar_repose`, `sand_repose` or `cereal_repose`. The unsuffixed names retain their original friction coefficients.

Class: `scene-edit`, write.

Replace the scene's liquid particles (`particles`). liquids rows: name, fill {container (an object instance with one root link, or `<instance>/<link>`; the water fills its cavity from the bottom) or region [[x,y,z],[x,y,z]] (world AABB, m) or emitter {pos, radius_m, flow_ml_s, body?, quaternion?, joints?, closed?, full?, target?, target_body?} (3.3.4), volume_ml}, optional color (linear RGB), spacing_m (default 2.5 mm), material (`water` by default, `milk` for opaque PBF, `shampoo` or `honey` for viscous MPM). containers: other bodies whose liquid volume is measured (fill containers are always measured); the scene's other particle_options are kept. A container must stand upright at the start and its collision shapes must enclose a cavity (walls and a floor, or a convex decomposition; one convex hull has none). Goals and readings name a container exactly as declared here. liquids=[] removes the water. Solver mujoco, single world; not with cloth, soft volumes, rods, cutting, host, one-way or FBA. For reaction forces set particle_options.coupling to two_way (scene.json or the particle_options argument, which updates the scene options). The compile refuses a fill larger than the cavity and an estimated real-time factor below min_rtf 0.3. Read the volumes with ars_state (`liquids`); judge them with the `liquid_volume` Goal leaf.

surface_fluids: optional 2D container free-surface advection layers `{name, container, initial_ml?, base_materials?, surface_materials?, ...}` (3.3.5; `initial_ml=0` hides the disk until base liquid fills the cup and hands off 3D settled base liquid into the 2D base); read via ars_state (`surface_fluids`) and scored with `surface_pattern`.

For a sealed filled_shell (alias beanbag) use material filled_shell and fill {position (base centre, m), size (XYZ, m), shell, shape, contents, fill_fraction, mass (kg), firmness (Pa), bead_friction, fabric (contact friction)}. Set particle_options.coupling to two_way. Read ars_state beanbags and judge with beanbag_shape (x, y, z, loft, dent, rim, drape and penetration in m or leaks in particles).

## 3.2.1.7 Adhered films and peeling

### ars_scene_set_films

Class: `scene-edit`, write.

Replace libuipc adhered films (`cloth_uipc.films`), `colliders`, and optional `soft_substrates` (deformable StableNeoHookean pads). Each film declares: `name`, `host_body` (a rigid body label `<instance>/<link>`, `"world"`, or a `soft_substrates` name), `position` (centre on host surface, world m), `shape` (`rectangle` with `size`, `disk` with `radius`, or `polygon` with `outline`), `cells` `[nx, ny]`, `material` preset (`foil` with plastic curl via StrainPlasticDiscreteShellBending, `pe_cling` compliant tray/cling film, or `pet_protector` stiff elastic sheet with pressure-sensitive re-adhesion), `adhesion_zone` (`full` or `rim` with `rim_width`), optional `anchor_edge` (`+x|-x|+y|-y`), optional unbonded pull `tab` `{side, length, width, lift_angle_deg, position_frac}`, optional `tear_line` `{kind: "rim"|"line", gc, sigma_max, offset_m}`, and optional overrides (`adhesion_gc`, `adhesion_sigma_max`, `mode_mix_ratio`, `readhesion_ratio`, `thickness`, `bending`, `color`). Compatible with `solver: "mujoco"` and `behavior` scripts (unlike FBA); incompatible with Newton particles, rods, Host, OneWay or FBA. Never author a peeled film or foil seal as a rigid body or switchable weld (`PHY-07`). Read live metrics with `ars_cloth_state` (`film_state`); score tasks with the `film_state` Goal leaf (`peeled_fraction`, `film_detached`, `film_torn`, `torn_fraction`, `readhered_area`, `readhered_fraction`). Passing `films=[]` with no free `cloth_uipc.cloths` clears `cloth_uipc`.

## 4.1 Robot packs and choice

### ars_robot_model

Class: `robot-read`.

Read the scene robot model. Without `section` it returns the compact view: joint tree, drives, TCP and site frames, collision per body, cameras, base and a content `hash`. `section` returns that section's full rows; with `name` one row (for `mjcf`, any named element). `if_changed=<hash>` returns only `{unchanged, hash}` while the model is the same, so later reads cost a few bytes. Name the instance with multiple robots.

### ars_scene_set_robots

Class: `scene-edit`, write.

Replace robots with N v2 pack instances: name, pack (manifest path), base_pose {position, quaternion xyzw}, source_root (default pack directory), initial_joints, initial_ctrl and ik. initial_ctrl maps MJCF actuator names to their native input at the start (for a gripper closed on an object the robot starts holding); unnamed actuators keep the home input or the one initial_joints sets; the receipt `warnings` name initial_joints that an actuator left at its home input drives back at the start (a gripper set closed without initial_ctrl). placement can supply the installation pose. base selects a support mode; the fallback from the wheel model is base dynamic_planar (force-limited, drivable) with fallback_reason; planar3 is refused (state replay only). Paths are scene-relative; assemble/import-urdf packs are supported. A pack must lie outside the scene repository or be committed in it, never in .agent/. Validate, compile, commit and reload.

When the run gives no robot (robot_spec.json `draw`), call it first with `draw: {candidates: [manifests]}` instead of `robots`. Each candidate must be composed in this session (`ars_robot_compose`; a ready pack counts) with no parts penetrating each other at home, meet the run's robot requirements (taxonomy ids of the part search), and differ from the others in its (arm, end effector) pair. The draw needs 5 candidates, or every distinct pair the catalogue offers under the requirements when there are fewer; a single one is an unopposed draw. The driver's seed picks one, preferring undrawn candidates with an end effector by default (bare-flange arms remain allowed and are drawn if only bare arms are supplied); evidence/robot_draw.json records the candidates, their last `ars_robot_check` rows (information for placement and feasibility, not the draw), the seed and the picks, `draw` reports `has_end_effector` / `end_effectors`, and robots other than the drawn pack are then refused. `draw: {redraw_reason}` redraws once from the remaining candidates, after the drawn robot failed a measured check or a trial with its physical cause. HUM-20 checks at seal that the picks repeat from the seed, the drawn robot meets the requirements and the scene robots are the drawn pack.

## 4.2.1 Choosing parts and composing

### ars_robot_compose

Class: `scene-edit`.

Compose ars.robot-composition.v1: root{part{pack}, instance}, edges[{parent, port, child{part, instance}, child_port}], name and composer. Parts are packs from the server's part catalogue (the `pack` of an ars_robot_parts_search row, such as content/robots/arms/ur5e) or .agent/ packs generated by these tools; host-absolute paths are refused. Refuses incompatible ports, exceeded payload ratings and invalid assemblies (parts that collide at home, a mount that cannot be seated, a failed grasp). A mount that sinks into its flange link is lifted onto the highest feature under it, and an adapter plate wider than its cap is kept; both are listed in `warnings`. On a mobile or legged support, tipping, stance, chassis drive and hold-settle results do not refuse: failed ones are listed in `warnings` (check, measured value, threshold), and the robot's own rest-hold drift is listed in `records`; read both before you rely on the robot. A node may also be written as a pack path, {pack} or {part: path}, and `id` for `instance` (the root's defaults to robot); a malformed spec is refused with the expected shape. With no edges the root must be a ready robot pack (a library robot such as franka-panda-robotiq-2f85): nothing is composed, and the returned `manifest` goes to ars_scene_set_robots as it is. Both `ars_robot_compose` and `ars_robot_check` return `has_end_effector` and `end_effectors` (information, not a gate); a bare-flange arm carries a warning note so manipulation candidates are not left without a gripper by mistake. An explicitly requested end effector or mobile base drive that cannot be attached or preserved fails loudly.

### ars_robot_parts_search

Class: `scene-edit`.

Query committed part registries with = != &lt; &lt;= > >= in under exists missing. At most 100 rows come back (a larger limit returns 100; `total` and `truncated` tell the rest). `class` and `product` take a taxonomy id or a plain name (`panda` finds franka.panda; an unknown name is refused with close ids); a ready library robot (arm + gripper) carries its arm's product. `fields` keeps `pack` and the named row keys or facets (`product`, `ars:product` or `tags.ars:product`; `id` and `name` mean pack); an unknown field is refused with the offered ones. `mounts_on` takes a pack path or a standard id (the `pack:` or `standard:` prefix is optional). A sensor row also has `streams` (each stream's kind and its [width, height] modes) and `default_stream`: the names and modes ars_robot_bind_sensor takes.

## 4.2.2 Mounts, supports and adapters

### ars_robot_design_fixture

Class: `scene-edit`.

Generate a fixture part. Refuses out-of-family parameters; dimensions and material evidence remain in part.json.

### ars_robot_part_families

Class: `scene-edit`.

Fixture families, parameter ranges and required inputs.

## 4.2.6 Assembly checks

### ars_robot_check

Class: `scene-edit`.

Quick static rows, back in seconds: torque.&lt;joint> (gravity plus a template object over sampled poses) and reach.&lt;tcp frame> (a tabletop envelope) for any pack; clearance.home_contacts, clearance.contact_fraction and lift.rated_force_N too for a composition rooted on a generated fixture; tree_load rows for a composition on a support. Includes per-body visual and collision coverage. Failed rows are also listed in `warnings`. Read them as feasibility information (can it reach, hold and lift the task load); the trial proves the robot. No physical playtest runs here. The manifest is in .agent/ or the server's part catalogue; host-absolute paths are refused. Thresholds are fixed.

## 4.3 Mobile bases

### ars_base_move

Class: `robot-write`, write.

Drive the chassis to a planar target through swept collision-checked waypoints. Policy targets are relative to the current base. With `on_contact: stop` (the default) a colliding sweep is refused before the move (`blocked`, reason `planned sweep`) and the move stops at the first live contact. With `report` the move goes on: `planned_contacts` lists each pair the planned sweep meets (geoms, deepest `depth_m`, and the first `path_m` and `at` pose along the sweep), `contacts` the live ones, and the caller decides.

Omit `timeout_s` unless you need a hard cap. A positive `stall_window_s` overrides the default 10.8-second no-progress window in simulation time. Advancing a waypoint or reducing its best distance or steered-angle error by half the respective tolerance counts as progress.

| Status | When | Details |
|---|---|---|
| `reached` | Within the final tolerance and at rest | |
| `blocked` | Planned sweep or live contact with `on_contact=stop` | `reason` |
| `stalled` | No progress for the window, including failure to settle | `stall` contains `window_s`, `best_pos_m`, `best_yaw_deg`, and `phase` (drive, turn, settle) |
| `timeout` | Explicit `timeout_s` elapsed | |
| `interrupted` | Stop, pause, controller disconnect, or monitor trigger | `reason` |
| `unsupported` | Base or collision model cannot execute the move | `reason` |
| `limit` | Speed, acceleration, or physics timestep exceeds the drive limit | `reason` |

### ars_base_state

Class: `robot-read`.

Read chassis pose, twist and mode. Policies read their own episode-relative odometry.

## 4.5 Actuators and gripper

### ars_actuators

Class: `robot-write`, write.

Set actuator inputs of one robot instance (flat `{actuator: value}` or per-finger/group `{group: {actuator: value}}`). Both gripper and hand channels accept `target_force` (scalar or per-finger/actuator effort cap within declared `forcerange`) and `ramp_steps` (or `release_steps`) for smooth linear closing/opening ramps. Clears the instance TCP targets. Ordinary writes are undoable.

Parameters that need another class:

- `release_steps` (`sim-time`): Ramp gripper controls over this many control steps.

### ars_joint_torques

Class: `robot-read`.

Proprioception of one robot instance: per joint q (rad / m), qd, tau = actuator torque (N\*m hinge, N slide) and limits; per actuator ctrl (commanded), force, forcerange/force_saturated, servo setpoint vs length and error; TCP goal vs achieved pose (m, rad). Last physics substep. Finite-gain position servos can retain tracking error under uncompensated gravity or contact loads. Motor current is not modelled.

### ars_robot_state

Class: `robot-read`.

Proprioception of robot (scene instance; required with multiple robots), TCP in its base frame: per joint q (rad / m), qd, tau and limits; per actuator ctrl, force, servo setpoint and error; TCP goal vs achieved pose (m, rad); step and time.

## 5.1 TCP target

### ars_fk

Class: `robot-read`.

Compute TCP pose in the named robot base frame without moving anything. q follows joint_order from ars_policy_spec. `tcp` names one of its tcp_frames; default: the policy's, else `default`, else the robot's only frame.

Parameters that need another class:

- `base` (`scene-read`): Evaluate FK at this world x/y/yaw chassis pose and return the world TCP pose.

### ars_tcp_target

Class: `robot-write`, write.

Set a robot TCP target: IK in the worker (solved on the arm's own kinematic model, no other entities), then the arm's position servos track it while physics runs. Absolute: `position` (m, world), `quaternion` (xyzw, default the current TCP orientation). Relative, instead of both: `delta_position` (m) and/or `delta_rotation` (axis-angle, rad) in `frame` world (default) or tcp, composed with this TCP's current commanded target, or the current TCP pose when it has none (`relative_to` says which). The result reports the IK verdict (status, residual, budget_exhausted, self_collision_free, warnings, time_ms; scene_collision_free and scene_collisions: robot link / scene body pairs the solved configuration penetrates in the live scene, depth in m, from the physics collision geometry; path_scene_collision: the same along the joint-space line from the measured joints, first_at = first colliding fraction) and commanded_change_rad (largest joint change of the commanded inputs; 0 means the arm will not move). An approximate solution is applied and reported, unless `max_residual_m` is given: a solution with a larger position residual is refused and nothing changes. max_joint_delta optionally names every TCP joint and bounds the solution relative to measured q (rad/m), independently of the seed. tcp defaults to the robot's default frame. Undoable.

Parameters that need another class:

- `observe` (`sim-time`): Observe final entity state and substep contact peaks.
- `stop_if` (`sim-time`): Stop at the first substep matching any condition.
- `steps` (`sim-time`): `steps` (1..10000 control steps, paused playback only) then advances physics and adds `steps.result`, the same post-step summary as ars_step, and `deviation` (as ars_step); this form needs no approval.

Parameters:

- `quaternion`: unit quaternion xyzw
- `stop_if`: (see [stop_if](#stop_if)
- `delta_rotation`: axis-angle vector, rad
- `settle`: Plan to stop at the target as soon as limits permit.

## 5.2 IK with scene avoidance

### ars_hand_ik

Class: `robot-read`.

Solve multi-fingertip (+ optional wrist) IK for any subset of fingertip sites (`targets`: `{site: [x,y,z] | [x,y,z,qx,qy,qz,qw] | {position, quaternion, normal}}`, `frame`: `'base'` or `'world'`), handling direct joints, fixed/spatial tendons and equality-coupled hands (Shadow E, Aero, Inspire). Returns `actuators`, `joints` (including coupled slave joints), `per_tip` residuals, `wrist` residual, and `self_collisions` / `scene_collisions`; moves nothing.

### ars_ik

Class: `robot-read`.

Compute joints and residual for a TCP target in the named robot base frame, without moving anything. Pose is [x,y,z,qx,qy,qz,qw]; seed follows joint_order; `tcp` as for ars_fk. scene_collisions: robot link / scene body pairs the solution penetrates in the live scene (depth in m); path_scene_collision: the same along the joint-space line from the measured joints.

Parameters that need another class:

- `scene_avoidance` (`scene-read`): Use live scene geometry as a mink IK limit. Needs the robot's `ik.backend` `mink` (ars_scene_set_robots; the default is `local_lm`) and a single-world MuJoCo scene; otherwise refused with that reason.
- `max_joint_delta` (`scene-read`): max_joint_delta names every TCP joint and checks the solution against measured q (rad/m), independent of seed.
- `include_base` (`scene-read`): Solve with planar base coordinates in world bounds.
- `base_weight` (`scene-read`): Solve with planar base coordinates in world bounds.
- `base_bounds` (`scene-read`): Solve with planar base coordinates in world bounds.

## 5.4 Waypoint motion

### ars_robot_waypoints

Use a waypoint’s `allow_contacts=[[link, body], ...]` for intended grasp contacts. Copy the exact names from the swept-path collision rows. Other pairs still stop the segment.

Class: `sim-time`, write.

Execute world TCP poses in order on paused physics. Speed is maximum joint increment per control step (rad/m). Gripper is an actuator control value. Scene avoidance defaults on (mink). The result gives `tracking_error` (commanded - measured per joint, rad/m) at the end of the last waypoint run and `deviation`, as ars_robot_motion.

Parameters that need another class:

- `keyframes` (`view-any`): Capture reached or stopped waypoints.
- `include_base` (`scene-read`): Solve with planar base coordinates in world bounds.
- `base_weight` (`scene-read`): Solve with planar base coordinates in world bounds.
- `base_bounds` (`scene-read`): Solve with planar base coordinates in world bounds.

Parameters:

- `stop_if`: (see [stop_if](#stop_if)

## 5.5 Joint-space motion

### ars_robot_motion

Class: `sim-time`, write.

Interpolate all joints of a supported position-servo TCP from measured q to targets over finite control steps. max_step_delta bounds each target increment (rad/m), not the full displacement. Optional stop_if checks force, displacement, tilt or effort after each physics substep; stopping keeps the last target and does not unload contact. Requires paused playback; no checkpoint mode. The result gives `data.tracking_error` (commanded - measured per joint at the end, rad/m) and, first, `deviation`: one plain sentence per joint farther than 0.05 rad / 0.01 m from its command, e.g. "joint5 is 0.284 rad (16.3 deg) away from its command. ars_contact_forces shows what the arm is touching." A motion starts at the last command; a joint that lags it by more than max_step_delta starts max_step_delta from its measured position instead. A target beyond what steps x max_step_delta (and, with stop_if, the acceleration ramps) allows is not refused either: the joint ends where the bound allows and `data.reached` is false for it.

Parameters:

- `stop_if`: (see [stop_if](#stop_if)

## 5.9 Dexterous grasp synthesis (optional)

### ars_grasp_synthesize

Class: `scene-read`.

Optional tool that synthesises ranked grasp candidates for any dexterous hand pack (standalone, arm+hand composed, or humanoid) and any scene object body (`object`), using the object's live collision geometry. The agent decides whether and how to use the candidates; calling it never mutates the live simulation.

Parameters:

- `object` (required): name of the rigid object in the scene. Its collision shape, mass, centre of mass, friction and pose are read.
- `robot`: robot instance; not needed if the scene has only one.
- `hand`: hand channel of a robot with several hands, such as `right_hand`.
- `fingers`: fingers to use, at least two, such as `["thumb","index","middle"]`. The others stay open.
- `approach_direction`: direction from the wrist to the object, a 3D vector in the world frame.
- `keep_out`: regions to avoid, spheres `{center:[x,y,z], radius:r}` or boxes `{center:[x,y,z], half_extents:[hx,hy,hz]}`.
- `max_force`: largest normal force of each finger in N.
- `num_candidates`: number of results, 1–20, default 5.
- `sim_verify`: test each grasp in a small separate MuJoCo simulation (close, lift, hold, shake), default `true`.
- `use_cache`: reuse the result for the same hand, object shape and constraints, default `true`. The cached grasps follow the object when it has moved.

Returns `candidates[]`, best first. Each one has `wrist_pose`, `wrist_pose_in_base` and `pregrasp_wrist_pose` (xyzw); `joints`, `pregrasp_joints`, `actuators` and `pregrasp_actuators`; `per_finger_joints` and `per_finger_actuators`; `fingertip_targets` (point and normal of each fingertip); `contacts`; `quality` (`force_closure`, `force_closure_epsilon`, `wrench_margin_gravity_n`, `gravity_load_factor`, `penetration_m`); `reachability` for a hand on an arm; and `sim_check` (`passed`, `lift_m`, `slip_m`, `tilt_deg`, `contact_fingers`, `peak_contact_force_n`, `failure_reason`).

`search` counts the wrist poses that were tried and why they were dropped: fingertips too far away, IK error, palm inside the object. If `candidates` is empty, `reason` names the main cause and the parameter to change. The time grows with the number of collision pieces: 2–5 s for one simple shape, 20–40 s for some dozens of pieces. `sim_verify: false` is much faster, and a cached result takes about 20 ms.

## 5.7 Policy action space

### ars_act

Class: `robot-write`, write.

Execute one action for robot (scene instance; required with multiple robots) in this session's action space (see ars_policy_spec). eef delta: delta_position (m) and/or delta_rotation (axis-angle, rad), in the policy's frame (base or tcp), added to the last commanded TCP target; eef absolute: position (m, base) and optional quaternion (xyzw); joint: actuators {arm actuator: value} (absolute or delta per the policy). Optional gripper: one value in the gripper range (one gripper channel only); hand vectors use end_effector {channel: [values]}. An action beyond a limit is refused and names the limit; nothing is clipped. The action sets targets only (it does not advance the simulation); the robot moves while physics runs. Returns the applied target and the robot state afterwards.

Parameters:

- `delta_rotation`: axis-angle vector, rad
- `quaternion`: unit quaternion xyzw

### ars_policy_spec

Class: `robot-read`.

This session's policy (ars.agent-policy.v1: robot, action space, limits, wait_steps) and the named robot instance's specification: arm and gripper actuators with ranges, joints with limits, TCP frames. `cameras`: the projection of each camera this session may capture, at the camera's own size (ars_camera_capture may return a smaller picture: scale by its width): model, width, height, intrinsics {fx,fy,cx,cy} with pixel centres at integers, and for a fisheye `lens` {k, fov_deg} (OpenCV fisheye; black outside the image circle).

## 6.1 Designated cameras

### ars_camera_capture

Class: `view-designated`.

Images from the worker designated fixed and robot wrist cameras. Policy cameras selects names; an empty list selects all designated cameras. No page is needed. Returns only images and camera names.

Parameters that need another class:

- `save_to` (`scene-read`): save_to writes the image to the workspace and returns only path and full sha256.

Parameters:

- `save_to`: A new file path relative to the workspace, or under `.agent/` (the scratch folder `ars_scene_write_records` reads), e.g. `.agent/views/top.png`; checked before the render. Multiple cameras use -000, -001 suffixes. Existing files are not overwritten.

### ars_scene_set_cameras

Class: `scene-edit`, write.

Replace designated cameras. Wrist views use the robot camera model: {id,mount:{kind:sensor,instance,sensor,stream},mode?:[width,height]}. Use a free camera only for cameras the robot lacks: id, model=pinhole or fisheye, width, height, intrinsics {fx,fy,cx,cy}, a fisheye's lens {k:[k1,k2,k3,k4],fov_deg} (OpenCV fisheye, colour only), world or robot_site mount with position and xyzw quaternion. Each arm needs a wrist view unless the task says otherwise. Empty list clears.

### ars_camera_fit

Class: `scene-edit`.

Refine the cameras of source video frames (the evidence/video.json `cameras` file that CAM-01 checks and compare_frames [N, "estimated"] renders), not the designated cameras above. Input: your correspondences `[{point, xyz, observations: [{frame, uv}]}]` (scene points in world metres you can place in the image, in pixels of the cameras file's `width` x `height`); by default the committed `cameras` file and `correspondences`. Per frame it refines `camera_to_world_opencv` (camera +X right, +Y down, +Z forward) by least squares on the pixel error from several starts (the current pose; a DLT pose from 6+ points; a plane pose from 4+ near-coplanar points) and keeps the start whose points all lie in front of the camera with the lowest error. Each `frames` row: `points`, `before` and `after` {median_px, max_px, behind, held_out_median_px}, `held_out` (points named in `held_out`: not fitted, error before and after), `leave_one_out` (each point's error when the fit leaves it out), `uncertainty` {rotation_deg, translation_m} (1 sigma, from the fit's Jacobian), `coverage_pct` of the image the points span, `depth_m`, `moved`, the fitted `camera_to_world_opencv`, `residuals` (worst first) and `flags` (plain advice: too few points, clustered or coplanar points, unstable or ambiguous pose, a point behind the camera). Nothing is judged: you decide which frames to refit, which points to re-mark, and what to commit.

Limits: a pinhole camera with fixed intrinsics (the file's `intrinsic_matrix`, or `intrinsics` {fx, fy?, cx, cy} for every fitted frame); lens distortion is not modelled and stays in the residuals, as does object motion between frames (mark points on objects that have not moved in that frame). One pose per frame from that frame's observations; `xyz` is held fixed. 3 points fit exactly and give no error estimate; 6+ points spread across the image at varied depths constrain a pose. `out` writes a new .agent/ cameras file (the input with the fitted frames' poses replaced, every other field kept); commit it with `commit` (ars_scene_write_evidence object video, kind cameras).

Parameters:

- `frames`: source frame numbers to fit; default every frame with observations
- `correspondences`: `[{point, xyz, observations: [{frame, uv}]}]`: scene points (world metres) and where you see them (pixels of the cameras file's `width` x `height`); default the committed evidence/video.json `correspondences`
- `intrinsics`: `{fx, fy?, cx, cy}` in pixels (finite, fx and fy > 0; fy defaults to fx) for every fitted frame instead of its `intrinsic_matrix`
- `cameras`: an .agent/ cameras file instead of the committed one
- `held_out`: point names kept out of the fit and reported as held-out errors
- `out`: a new .agent/ .json cameras file with the fitted poses; written (and `commit` returned) only when a frame is solved, else `out` is null

### Camera OpenCV conversion

Blender `PERSP` camera (`lens` 50 mm, `sensor_width` 36, `sensor_height` 24, `sensor_fit` `AUTO`, `shift_x/y` 0, `pixel_aspect_x/y` 1 defaults) to OpenCV pinhole intrinsics `K` and pose (`scene_tools/rendering/camera.py`), for output `W x H` pixels and aspect `ax, ay`:

```text
pw = W * ax,  ph = H * ay
fit: AUTO -> sensor = sensor_width, extent = max(pw, ph)
     HORIZONTAL -> sensor = sensor_width, extent = pw
     VERTICAL   -> sensor = sensor_height, extent = ph
f  = lens / sensor * extent
fx = f / ax,  fy = f / ay
cx = (W - 1) / 2 - shift_x * max(pw, ph) / ax
cy = (H - 1) / 2 + shift_y * max(pw, ph) / ay
```

Top-left pixel centre is `(0, 0)`. Pose: `c2w_cv[:3, :3] = R_blender @ diag(1, -1, -1)` and `c2w_cv[:3, 3] = location` (Blender looks along `-Z` with `+Y` up; OpenCV looks along `+Z` with `+Y` down). Inverse: `camera.from_frame` / `render camera-from-frame <id>`.

## 6.2 Binding a camera or LiDAR to the robot

### ars_robot_bind_sensor

Class: `scene-edit`, write.

Fix a sensor part (a camera or LiDAR pack: content/robots/sensors/&lt;id> from the part catalogue, or an .agent/ pack) on a body of a scene robot; ports, TCP frames and grippers stay as they are, and several sensors may share a body. mode end_effector binds on the body of the robot's default TCP, mode any on `body`. pose (xyzw, m) places the sensor mount frame (frame=mount) or the stream's optical frame (frame=optical: OpenCV axes, as a hand-eye calibration gives) in the target body frame (relative_to=body), the TCP frame (relative_to=tcp) or the flange (relative_to=flange: the face the robot pack declares its end effector mounts on, its provenance mount.flange or a part.json mech.flange port; a pack without one is refused with its sites listed), with its source and level. Check the frame a calibration is given in: a dataset's end-effector frame may be turned against the flange (on the Franka Panda the `hand` body is turned 45 degrees about z from it). The sensor collides with the robot and the scene. An unknown stream, or a `designate` mode the stream does not list (ars_robot_parts_search shows each sensor's streams and modes), is refused at once, before any check runs. Refuses an unknown body and any failed hard check: clearance >= 0 mm (mount body excluded) at home, while each actuator below the body sweeps its range in 20 steps, and while the last two joints above it sweep their used range, at every corner of `range`. The used range of a joint is `joint_ranges[joint]` ([low, high] rad or m: the range the recording, replay or plan drives), else its range less 10 % at each end. Contact only in the rest of a joint range (`sensor.wrist_sweep_range_end`) and the random-pose contact fraction do not refuse: failed ones are listed in `warnings`. A refusal names each failed row (value, worst posture, the two geoms); move `pose` or pick another body until they clear. The result `view` gives the TCP pixel at home and, for each TCP frame, `end_effectors`: the pixel box of the end-effector geometry (the TCP body and the bodies below it), its image share, the image edges it enters from, and one phrase such as "enters from the bottom". designate adds camera_rig rows for the listed streams at a listed mode (max side 2048). A LiDAR stream has no modes and cannot be designated; its `view` is null and ars_lidar_scan reads it. Commits a scene revision.

### ars_robot_unbind_sensor

Class: `scene-edit`, write.

Remove sensor binding `id` from scene robot `robot`, with the camera_rig rows mounted on it. Commits a scene revision.

## 6.3 Free views

### ars_view_capture

Class: `view-any`.

Look at the editor view the user sees right now: one JPEG image (same camera and renderer as the editor, physics state at least as new as this call) plus camera pose, step and time. max_side (long side in px, default 1024) and quality (JPEG, default 70) trade detail against input tokens. Without a page, returns designated camera images. Changes nothing.

### ars_view_render

Class: `view-any`.

Look from a camera you choose, without moving the user's view: one image of the live scene (page JPEG or headless worker PNG) plus camera pose, step and time. position and target in m (world, Z up); fov is the vertical field of view in degrees (default the user's, or 45 headless); width/height default to the user's aspect (16:9 headless) with max_side (default 1024) on the long side; quality default 70 applies to page JPEG only. Headless the image is newton_warp: Newton casts camera rays with one fixed directional light and shadows enabled. It ignores scene lighting and PBR look overrides. Use it for framing; judge lighting and look with ars_recording_render (ray-traced). Changes nothing.

Parameters that need another class:

- `save_to` (`scene-read`): save_to writes the image to the workspace and returns only path and full sha256.

Parameters:

- `save_to`: A new file path relative to the workspace, or under `.agent/` (the scratch folder `ars_scene_write_records` reads), e.g. `.agent/views/top.png`; checked before the render. Multiple cameras use -000, -001 suffixes. Existing files are not overwritten.

### Look at what you built

After each commit, `rec script` and `rec edit` render changed objects' sidecar `"views"` (`"build"` before `"check"`) unless `--no-check` is given (`WORKBENCH` at 25%, up to 8 frames and 12 objects; the commit stands if the check fails).

- Per object it prints: frames, `% of view`, share of scan-backed pixels with `|model - scan| > 0.03 m` (`% off` or `no scan behind`), `median <x> m`, prior result on the same frames (`before: <x>% off, commit <hash>` from `renders/commit_check.json`), and the sheet/`summary.json` directory.
- When a changed object's MJCF sets `condim`/`friction`/`solref`/`solimp`/`priority` and `scene.json` has `robots`, it prints any object geom overridden by a higher-priority robot geom (`own -> applied`).
- Ad-hoc working-tree shot: `python -m ars.agent_workflows_verified.scene_tools.render shot --frame <id> --only <glob> [--state open] [--parts [ROLES]] [--label [GLOB]] [--engine NYX]` (`--tol 0.03` default).

## 6.4 Renderers, look and scene lighting

### ars_recording_render

A final-view Nyx fast receipt includes `lighting_diagnostic` for its first drawn sample. Read each source's `peak_rgb`, nearest sampled receiver, clearance in metres and flags. Placement and range estimates are advisory. Use a still at the desired time to inspect a switched lamp.


Class: `scene-edit`.

Render the committed scene (HEAD, so later look edits show) with an ARS renderer into .agent/&lt;out> (.mp4 name, new). With samples (a recorded episode: \*-samples.npz or the run directory holding one): an H.264 video of the chosen cameras (default overview + every designated camera, side by side) and/or PNG stills at video seconds `stills` (&lt;out stem>-&lt;camera>-&lt;s>s.png). Without samples: one still per camera of the scene start state, usable any time to compare the look with source frames. compare_frames (up to 8 items; frame numbers in the numbering of `rec video frames`; with samples it needs stills) puts frame N beside every rendered camera's still nearest in time, an item [N, "&lt;camera>"] beside that camera's only (without `cameras` only the paired cameras render), and plain frames as many as `cameras` pair positionally (source left, render right, labelled, at most 540 px high), writes &lt;out stem>-frame&lt;N>-&lt;camera>.jpg and returns the first 8 pairs as image content in the result, with `compare` rows {frame, t_s, view, still_s, path, size, returned}; a line worker reads the coordinator's source video. Writes &lt;out>.json (ars.recording-video.v1) with sha256 of the samples, video and stills; `ray_traced` says whether the renderer counts as an RTX final render (rubric VIS-09). Every rendered view is measured: status FAIL with `problems` when a view is mostly black, flat or uniform (`content`; each still row has its own). Ray-traced renderers shade and shadow as the final render does, so use them (without samples) for look and lighting checks. Changes nothing in the scene; commit results with ars_scene_write_records. Cost: a GPU subprocess (scene compile + renderer scene build, Nyx tens of seconds) then per frame about 1/render_fps, one rigid world. options are renderer options (e.g. {"spp":64}); Lights are the scene's lighting (ars_scene_set_lighting; default stage when unset) and materials its look files; appearance is an extra ars.render-appearance.v2 profile for one experiment (absolute, or relative to .agent/; default: the one the recording ran with, if any): its materials go first and the lighting fields it sets replace the scene's. view: final (default, the delivery look) or physics (clarity, not looks: every collider in a colour per body, shown non-colliding shapes as a ghost, magenta = collides but not shown, yellow = shown but nothing collides; legend; not ray traced). Both views must agree: check the physics view when you build or import a body. check_geometry=true adds `geometry`: visual vs collision per body (box IoU, volume ratio, silhouette IoU per camera; worst bodies first) with `warnings`; use it when you build or import a body. Refusals carry the renderer reason code. With `section` (an object; `out` must name a new `.png` under `.agent/`, and recording-only arguments are refused), runs the built-in Warp raycaster (`ars render-view`, flat shading, no scene lighting, NYX/OVRTX unchanged) to produce one orthographic/perspective side or section cut view and returns it directly as an image with JSON metadata (`schema: ars.section-view.v1`, `m_per_px`, `cut_face_px`, `visible`, optional `reach`/`reach_line`).

Parameters:

- `samples`: absolute path; omit for the start state
- `out`: .mp4 path relative to .agent/
- `renderer`: `auto` (default, for images and videos) or `check` (to judge light and look). ARS then picks OVRTX or Nyx for this machine and says why in `renderer_choice`. A renderer id is accepted too
- `cameras`: overview and/or designated camera ids, panel order
- `stills`: video seconds
- `video`: false: stills and summary only
- `appearance`: profile path, absolute or relative to .agent/ (experiments only)
- `compare_frames`: up to 8 source video frame numbers N (every camera) or [N, camera] pairs, returned beside the stills as images
- `section`: built-in raycast view/cut object (`out` is `.png`): `view` (`top|bottom|±x|±y|DX,DY,DZ`, default `top`), `box` (`X0,Y0,Z0,X1,Y1,Z1` or 6-item list, `"-"`/null = open; hatched cut faces), `focus` (glob(s) or 6-number bbox), `hide` (glob(s)), `only` (glob), `persp` (bool), `reach` (bool, top ortho only), `beside` (source video frame number N)

### ars_scene_set_lighting

Class: `scene-edit`, write.

Set the scene's render lighting (scene.json `lighting`): the fields environment {hdr, multiplier, rotation_deg}, key_light, lights and view {tone_mapper, exposure_ev} of ars.render-appearance.v2, each optional; a field left out keeps the default stage's. It is the only lighting you write. Scene lighting drives Nyx and OVRTX. Live designated captures use the scene's camera renderer. Recording renders select their own renderer. Lights: directional {direction, color, intensity_lux}, point {position, range, color, intensity_cd}, spot {position, direction, inner_deg, outer_deg, range, color, intensity_cd}, area {position, size, size_y?, shape? rectangle|ellipse, quaternion? xyzw, color, intensity_lm} (a soft one-sided panel emitting along its local -Z, facing down by default; luminance = intensity_lm / (pi * area); ray-traced views only); inner_deg and outer_deg are half angles (light axis to cone edge), 0 < inner_deg <= outer_deg < 180; use only as many lights as the scene's real light sources need: each extra light costs render time and noise. environment.hdr is relative to the scene or ${ARS_CATALOGUE_ROOT}/content/environments/&lt;file> (index.json there lists the shared CC0 maps by setting and light character); a path outside the scene repository and the catalogue is refused. null restores the default stage. Render-only: the physics identity and trials stay valid. newton_warp (headless ars_view_render, default designated cameras) ignores scene lighting. Judge lighting with ars_recording_render in the final view without an appearance override. Returns the stored `lighting`.

Parameters:

- `lighting`: object of the fields above, or null

### ars_scene_set_look

Pass `looks=[{object,look,files?}, ...]` to commit the batch atomically.

Class: `scene-edit`, write. By default the reload is deferred (`DEFERRED`); the running scene refreshes its rendering with `reload: true` or at the next tool that reads it.

Writes `evidence/look/<object>.json` (accepts any scene object or `"ground"` when `implicit_ground` is true; refuses `"ground"` when `implicit_ground` is false) and copies `files` atomically (temp + `os.replace`) under `evidence/look/tex/<object>/` (all destinations must stay under `evidence/look/` without symlinks, Windows junctions, or reparse points, and must not be git-ignored). Look-only edits—files referenced only by look files and not by any MJCF/URDF model—reload via `render_refresh` (Nyx/OVRTX; `newton_warp` ignores PBR looks) and keep `evidence_identity` unchanged so physics trials stay valid; any texture a model references is physical, takes a full reload, and is never pruned. `look: null` removes `evidence/look/<object>.json` and prunes textures under `evidence/look/tex/` no longer referenced by any look or model. Supports `expected_head` (case-insensitive check of the object and actual texture paths written, referenced, or removed) and delegated item workers on their own item; overwriting a texture cited by another object's look or by any MJCF/URDF model (`model_asset_paths`) is refused for delegated workers (a model-referenced texture is physical and may never be overwritten by a worker) and reported to the parent in `shared_textures` (`{dest: [other_objects]}`) and `model_textures` (`[dest, ...]`). Returns the write receipt plus `object`, the stored `look` (or `null`), `files` (`{dest: sha256[:12]}`), and optional `shared_textures` / `model_textures`.

Parameters:

- `object`: scene object name (`scene.json` `objects[]`)
- `look`: `scene-recon.look.v2` object (`schema`, `object`, `materials`, `assign`, optional `note`), or `null` to remove
- `files`: optional mapping `{"evidence/look/tex/<object>/<name>": "<source>"}` from `.agent/` or the run records directory

## 6.5 View measurements

### ars_view_change

Class: `scene-edit`.

Measure what each view shows changing when each of `goals` first holds on a recorded trial: from the first hold of the previous Goal (or the start) to its own (the sub-goal interval; one sample apart shows almost nothing at the control rate), inside the union of the visible masks of the objects the Goal moves, changed_frac (pixels whose shape, colour or depth differ beyond `tolerances`, reported), colour_change (mean absolute RGB change, 0-1) and depth_change_m; writes the before/after crops to .agent/&lt;out>/change-&lt;goal>-&lt;view>.png. (see [inspect-views](#inspect-views)

Parameters:

- `out`: new directory relative to .agent/
- `samples`: absolute path of \*-samples.npz or its run directory; omit for the start state

### ars_view_coverage

Class: `scene-edit`.

Measure per view and sample the image fraction covered by modelled geometry (modelled_frac) versus the empty clear colour (empty_frac), the plane and robot fractions, and the empty fraction on a 6x8 grid (rows top to bottom); writes .agent/&lt;out>/coverage-&lt;view>.png with the samples side by side and empty pixels magenta. Default samples: the first and the last. (see [inspect-views](#inspect-views)

Parameters:

- `out`: new directory relative to .agent/
- `samples`: absolute path of \*-samples.npz or its run directory; omit for the start state

### ars_view_visibility

Class: `scene-edit`.

Measure how much of each object the designated cameras and proposed cameras see on a recorded trial (samples) or the start state, from newton_warp instance segmentation of the committed scene (HEAD). Per object, view and sample: projected_px (the object rendered alone), visible_frac (visible over projected pixels) and occluders (robot links as &lt;robot>/&lt;link>, objects by name, with the fraction of the projection each covers). summary gives per object and view the minimum and mean over the samples, worst the best view per sample and the lowest of those, at_moments the rows at the samples where each of `goals` first holds. (see [inspect-views](#inspect-views)

Parameters:

- `out`: new directory relative to .agent/
- `samples`: absolute path of \*-samples.npz or its run directory; omit for the start state

## 6.6 Contact and state readings

### ars_articulations

Class: `scene-read`.

Full articulation description (ars.articulation.v1) of one entity or all: bodies, joints with type, axis, limits, parent/child frames, actuators and equality constraints.

### ars_contact_forces

Use `filter_object` for rigid contact rows involving an instance. The existing `object` argument selects the object for the additional hand-contact summary.

Class: `scene-read`.

Last solved rigid contacts: body/shape identities, world points (m), normal/tangent/resultant force (N) and contact torque (N\*m) on the second shape. Passing `robot` and/or `object` also returns `hand_contacts`: per-finger touching links, contact points, net normal force along the closing direction, tangential force, and slip speed. Read-only MuJoCo CPU/CUDA sample with time, validity and truncation; single world. Contacts are a prefix bounded by max_contacts and the tool output budget; metadata stays complete. No sample at step zero or after reset; checkpoint mode and RK4 unsupported.

### ars_joint_pose

Class: `scene-read`.

Pose the child body of one revolute or prismatic joint would have at joint value `q` (rad or m, clamped to the limits), the other joints as they are now. Pure computation, changes nothing.

Parameters:

- `joint`: joint label from ars_articulations

### ars_state

Class: `scene-read`.

Current published state: step, time, control_dt_s, playback, history version, scene_version (changes when what ars_scene describes changes), control lease, joint values of every articulated entity, robot TCP poses and actuator inputs, the held body drag, and with PBF liquids `liquids`: per liquid the volume (mL) and fraction in each measured container, in flight and spilled, and the P90 level (m) above each container floor. With `entity` (an articulated entity or a robot instance), only that entity's joints plus its body poses; with a free body or free object, `free_bodies`: world pose and world-frame centre-of-mass velocity (linear m/s, angular rad/s) of its bodies.

## 6.9 Frame tree and relative poses (tf)

### ars_frames

Class: `scene-read` (build and privileged sessions).

Every coordinate frame of the scene as one tree: world, robot bases, links and bodies with their joints, sites and TCPs, camera optical frames and statics; geoms (shapes) only with `geoms=true`. Each row gives the pose local to its parent. No arguments: the whole tree; `under` and `depth`: a subtree. `a` and `b` (default world): the pose of a in b (position, quaternion xyzw, extrinsic XYZ rpy, distance) and the tree path between them. `state`: `live` (default, the published state) or `reference` (the reset pose). Names are those of the scene tools and Goals: `<instance>/<leaf>`, the full label when that is ambiguous, a robot base by its bare instance name, `#kind` on a repeated name. `units` states metres, radians, xyzw, the rpy convention and the camera optical axes. One world only; a multi-world run is refused. Use it before chaining transforms by hand.

## 6.10 Capability and knowledge tree queries

### ars_capability_browse

Class: `capability-read`.

One capability-tree node with its children, one line each; no id gives the top branches. A leaf's children are its test points. Capability and test-point rows end with markers: test point count, `errors: N`, `example` (it has an example). Read in stages: the top level is in your start prompt; open only the branch of the current phase, one level at a time.

Parameters:

- `id`: Node id such as 2.2.1.
- `limit`: Children per page (default 50).
- `after`: Continue after this child id.

### ars_capability_get

Class: `capability-read`.

One capability-tree node as a card: statement, how_to_use, note (when not to use it), its test points (id, title, what each tests), params (with unit and meaning when declared), cost, limits, errors (signature, cause, fix), related nodes, and its links grouped by purpose, each group with a one-line why: `use` (tools and the doc sections with full usage), `see` (examples, videos), `limits_cost` (known-gap docs behind limits and cost). A test point without its own use/see links shows its nearest ancestor's (`from`). Doc links point to the English edition where one exists; Chinese-only docs are listed in the group's `zh_only`. Read the .md links with ars_docs_read, names as written. Empty fields, tags, refs and usage counters are left out.

Parameters:

- `id`: Node id such as 2.2.1.
- `details`: Also the `maintainers` group (scene fields, code symbols, tests, limit witnesses), for changing the framework (default false).

### ars_capability_sample

Class: `capability-read`.

Draw test points for a generated task, or other nodes. (see [tree-queries-draw](#tree-queries-draw) kinds=["testpoint"] draws test points.

Parameters:

- `under`: Only this subtree (node id).
- `facts`: Facts {tag: value}, e.g. {"robot": "dual-arm"}: skip subtrees whose tag filter rejects them.
- `count`: Nodes to draw (default 1).
- `seed`: Repeat an earlier draw (it prints its seed).
- `weight`: uniform (default), balanced (every subtree alike) or fresh (rarely chosen first).

### ars_capability_search

Class: `capability-read`.

Search what ARS can build and simulate, and its test points. The capability tree covers object modelling and look, mechanisms and object logic (springs, latches, scripts), physics effects (cloth, stains and wiping, cutting), robots, motion and planning (incl. native MuJoCo), perception and rendering, task goals, and trials. (see [tree-queries-fuzzy](#tree-queries-fuzzy) Read a hit with ars_capability_get: it links the doc section with the details. Capability and test-point hits end with the browse markers (test points, `errors: N`, `example`). Read in stages: the top level is in your start prompt; open only the branch of the current phase, one level at a time.

Parameters:

- `under`: Only this subtree (node id).
- `facts`: Facts {tag: value}, e.g. {"robot": "dual-arm"}: skip subtrees whose tag filter rejects them.
- `limit`: Hits per page (default 20).
- `fuzzy`: Loose hits even when the exact ones fill the page.

### ars_knowledge_applicable

Class: `knowledge-read`.

Leaves under a subtree, in tree order, that no tag filter on them or an ancestor rejects for the given facts. Always pass under; a scoped session refuses a listing without it or over 20 leaves.

Parameters:

- `facts`: Facts {tag: value}, e.g. {"robot": "dual-arm"}: skip subtrees whose tag filter rejects them.
- `under`: Only this subtree (node id).
- `limit`: Leaves per page (default 50).
- `after`: Continue after this leaf id.

### ars_knowledge_browse

Class: `knowledge-read`.

One knowledge-tree node (title, summary or statement, note, path) with a page of its children, one line each; no id gives the top branches. Continue a long child list with after.

Parameters:

- `id`: Node id such as 2.2.1.
- `limit`: Children per page (default 50).
- `after`: Continue after this child id.

### ars_knowledge_get

Class: `knowledge-read`.

One stored knowledge-tree node with every field (refs, tags, usage) plus its child count and ancestor titles.

Parameters:

- `id`: Node id such as 2.2.1.

### ars_knowledge_sample

Class: `knowledge-read`.

(see [tree-queries-draw](#tree-queries-draw) Always pass under in a scoped session.

Parameters:

- `under`: Only this subtree (node id).
- `facts`: Facts {tag: value}, e.g. {"robot": "dual-arm"}: skip subtrees whose tag filter rejects them.
- `count`: Nodes to draw (default 1).
- `seed`: Repeat an earlier draw (it prints its seed).
- `weight`: uniform (default), balanced (every subtree alike) or fresh (rarely chosen first).

### ars_knowledge_search

Class: `knowledge-read`.

(see [tree-queries-fuzzy](#tree-queries-fuzzy) Title/alias hits rank above summary, statement and note hits; a very broad query is ordered by field then tree order and says so. A scoped session refuses a search without under or with a limit over 20.

Parameters:

- `under`: Only this subtree (node id).
- `facts`: Facts {tag: value}, e.g. {"robot": "dual-arm"}: skip subtrees whose tag filter rejects them.
- `limit`: Hits per page (default 20).
- `fuzzy`: Loose hits even when the exact ones fill the page.

## 6.13 LiDAR scans

### ars_lidar_scan

Class: `view-designated`.

One scan from each LiDAR bound on a scene robot (ars_robot_bind_sensor with a LiDAR pack), or from the listed `lidars`. A policy (tier 3) session scans only the LiDARs its policy `lidars` lists; an empty list or an unlisted id is refused (ids `<robot>_<binding>_<stream>`; an unknown id is refused with the bound ones listed). The worker traces the pack's beam pattern and measurement model (`ars.base.contracts.robots.lidar`) against the visible scene geometry at the current physics state, skipping the sensor's own housing. Per LiDAR the result is a PNG of the returns seen from above in the LiDAR frame (+X up, rings every 1 m, colour = height) and a summary: `lidar`, `pack`, `pattern`, `frame`, `beams`, `returns`, `range_m` {min, median, max}, `nearest_m` (nearest return per 45 degree azimuth sector, keyed by the sector centre in degrees; sectors without a return are left out), `step`, `time_s`. `max_side` (default 512) sets the image size. Changes nothing.

Fields that need another class:

- `ideal`, `pose` (`world`): the noise-free channel (hits, dropped returns, hit counts per scene object, ideal range stats) and the LiDAR world pose.
- `save_to` (`scene-read`): a new `.npz` path (workspace or `.agent/`); several LiDARs get -000, -001 suffixes. The file holds `range` (m, 0 = no return), `reflectivity`, `direction` (unit vectors, LiDAR frame), `ring`, `time`, `world_from_lidar`, `range_ideal` and `entity` (index into `entities`, -1 = miss). Returns `file` {path, sha256}.

Limits and cost: tree node 6.13. One world only. A dense pack (VLP-16 with 5 sub-rays per beam, 144 000 rays) costs tens of ms per frame on the GPU; see examples/sensing-render/lidar-demo/README.md.

## 8.3 Trial marks

### ars_trial_mark

Class: `trial-mark`.

Name the current command boundary of this recon trial, and capture a checkpoint when enabled. To restore a retained mark, write both `plan_id` and `"start":{"from_trial":3,"at_mark":"thirds_aligned"}` (substitute the trial and label) in the revision ready file. Use `"start":"cold"` for a fresh trial. Optional: mark after a hard step is done and the robot has settled.

## 8.7 Pause, play and step

### ars_pause

Class: `sim-time`, write.

Pause continuous physics.

### ars_play

Class: `sim-start`, write.

Start continuous physics when it is paused, at its current speed. Refused while it already runs.

Parameters that need another class:

- `speed` (`sim-time`): `speed` (0.1..4 x real time) sets the speed, also while it runs.

### ars_step

Class: `sim-time`, write.

Advance a paused simulation by `count` physics control steps (1..10000; control_dt_s each). `result`: the state after the steps per robot (q and tau by joint; ctrl, q_target, tracking_error, saturated by actuator; TCP goal vs achieved; joints that moved > 1e-3); `deviation` (top level), one plain sentence per arm joint farther than 0.05 rad / 0.01 m from its command, as ars_robot_motion. PD position servos without gravity compensation: a steady-state tracking error under load.

### ars_watch

Class: `robot-read`.

Named watchers that the physics worker samples while physics advances. A watcher is `{name, kind, every?, ...}`; it is read every `every` control steps (step number divisible by `every`, default 1, at most 10000), inside the worker, without a tool call per sample. Kinds:

- `body_pose {body}`: the world pose of a body (`<entity>`, `<entity>/<leaf>` also for a robot link, or the full label; an unknown name lists the bodies under its first segment): fields `x y z qx qy qz qw dpos drot`.
- `relative_pose {body, frame}`: the pose of `body` in the frame of body `frame`; same fields.
- `tcp {instance, tcp?, frame?=base}`: a robot TCP pose in its base frame (or `world`); same fields.
- `contact {a, b?}`: total contact force magnitude (N) and contact count between shapes of `a` and shapes of `b` (a body, entity or geom name; default: everything else); fields `force_N count`.
- `joint {entity, joints?, values?=[q, qd, tau]}`: per joint, fields `<joint>.q` etc.
- `actuator {instance, actuators?, values?=[ctrl, error]}`: per actuator; `error` (position servos only) is the servo setpoint minus the joint position, `force` is also available.
- `motor {instance, joints?, values?=[current_a, chip_temperature_c]}`: the simulated motors of a robot whose scene entry has `motor_model`; the values are the fields of `ars.base.contracts.robots.motor_state`. Values the real robot does not report need `scene-read`.

`dpos` (m) and `drot` (rad) are the distance and rotation angle from the pose at the start of the advancing call. Actions: `add` (watchers with a new name are added, an existing name is replaced), `remove` (`names`, or all), `list`, `read` (the rows kept since the last read). After `ars_step`, `ars_tcp_target`, `ars_play`, `ars_pause`, `ars_act`, `ars_robot_motion`, `ars_robot_waypoints`, `ars_base_move` or `ars_actuators`, the result carries `watch`: `proprio` (series of the session robot: actuator, tcp in its base frame, joint of a robot) and `world` (the rest), each series `{kind, every, fields, rows, sampled, kept_every}` with rows `[step, *fields]`. The worker keeps at most 4096 rows per watcher (then every other row, `kept_every` doubles); the result keeps about 16000 characters of rows in all, thinned the same way, and always keeps the last row and the stop row. A failed read gives a row of nulls and `error`. At most 16 watchers per session; they stay installed across scene reloads and end with the session. A watcher costs nothing while it is not due; nothing runs per step without watchers. Sessions without `scene-read` (policy) watch only their own robot (actuator, tcp in its base frame, joint).

Parameters that need another class:

- `stop` (`sim-time`): `stop` {name: {any|all: [{field, op, value}]}}, op one of `>` `>=` `<` `<=`: the advancing call ends at the step where the rule holds (`any`: one term, `all`: every term), for real (physics stops there); the result adds `stopped_at` (step) and `stop_reason` (`watch <name>: <term> (<measured>)`), and continuous play pauses with that reason.

### ars_run_controller

Class: `robot-write`.

Runs a Python module you wrote next to physics, in its own child process, for up to `max_steps` control steps in one call. The module defines `step(obs, mem)` and optionally `init(ctx)`. `ctx` is `{params, control_hz, every, max_steps, robots: {instance: {actuators, ranges}}, observe: {name: fields}, step}`; a dict returned by `init` starts `mem`, otherwise `mem` is `{}`. Every `every` control steps (default 1) the worker reads `observe` (the `ars_watch` kinds and keys, without `every` or `stop`) into `obs = {step, time_s, <name>: {field: value}}` and calls `step`, which returns `(cmd or None, stop_reason or None)`. `cmd` is `{actuators: {instance, values}}` and/or `{tcp: {instance, position, quaternion, tcp?}}` (a list of either is allowed); it is checked and applied like `ars_actuators` / `ars_tcp_target` (IK per call for `tcp`) and holds until the next `cmd`. The module gets plain data only; `import ars` fails, `print` goes to `log`.

The run ends at `max_steps`, when `step` returns a stop reason (applied after its `cmd`, no further step), at a watcher stop rule, an interrupt or pause, an exception (`traceback`), a `step` call longer than `step_timeout_s` (default 1 s, at most 30), a refused command, or after `wall_s` (default 120 s, at most 540). The result: `steps_advanced`, `reason`, `stopped_by` (`max_steps`, `controller`, `watch`, `interrupt`, `error`, `timeout`, `refused`, `wall`), `code_sha256`, `path`, `calls`, `commands_applied`, `last_command`, `trajectories` (each observation as `{fields, rows, sampled, kept_every}`, rows `[step, *fields]`, at most 1024 rows per series in the worker, about 12000 characters in the result, grouped `proprio` / `world` like watcher series), `mem` (when its JSON is at most 8000 characters, else `mem_note`), `timing` (`wall_s`; per call `obs_ms`, `controller_ms` round trip, `child_ms` inside `step`, `apply_ms`: mean, p50, p95, max) and `log`. The run is one recorded worker command holding the module text and its sha256, so a trial replay re-runs the same code. Cost: starting the process (tens of ms) plus, per call, one observation read, one pipe round trip and the command check. A tier 3 session commands only its policy robot and observes as `ars_watch` allows; a session without `sim-time` can run a controller only while physics plays, at the play pace.

Parameters:

- `path`: the `.py` file, relative to the workspace, under `.agent/`, or an absolute path inside either; at most 64 KiB.
- `max_steps`: control steps, 1..100000.
- `observe`: up to 16 `{name, kind, ...}` specs (names other than `step`, `time_s`).
- `params`: JSON object passed as `ctx.params`.
- `every`, `step_timeout_s`, `wall_s`: see above.

## 8.10 Plans and the selected plan

### ars_plan_read

Class: `plan`.

Read the scene plan (step id optional). Images are opt-in: image_count, inclusive image_range or image_ids (SHA256). Indices follow plan order; text_only suppresses images. Each image costs input tokens (about 1,200 at 1024 px, 200 at 256 px).

Parameters:

- `step`: Step id; omitted returns all steps.

### ars_route_select

Class: `route`, write.

Choose one allowed reconstruction profile once, then follow its prompt.

## 8.12 Teacher-student channel

### ars_attempt_reset

Class: `episode-control`.

Abandon a running attempt or retry a failed one from the scene start. Every retry starts a fresh student context. At most eight attempts; success closes the episode.

### ars_episode_end

Class: `episode-control`.

Close this episode and retain accepted segments.

### ars_flag_intervention

Class: `leak-review`, write.

Append a semantic leak flag; never block or change the intervention. Pass the episode run_dir when reviewing a closed episode. Severity is info, warning (default) or leak.

Parameters:

- `run_dir`: Absolute run directory within ARS_AGENT_REVIEW_ROOT, or the editor runs root when unset.

### ars_interventions

Class: `leak-review`.

Read teacher interventions in this run, including blocked attempts and rule hits. Optional episode filters by Outcome episode_id; text is null if its input event is absent. Pass the episode run_dir when reviewing a closed episode.

Parameters:

- `run_dir`: Absolute run directory within ARS_AGENT_REVIEW_ROOT, or the editor runs root when unset.

### ars_segment_put

Class: `curate`.

Create, update or reject a segment of one attempt. S1 accepts full segments ending at evaluator success, lasting at least one simulation second with two completed actor actions and valid health. Sample gaps over 0.1 seconds are reported. At most 64 segment IDs; last write wins.

### ars_student_interrupt

Class: `peer`.

Interrupt the student's current turn.

### ars_student_policy_write

Class: `peer`.

Write the student's control spec (policy ars.agent-policy.v1: schema, robot, action_space, eef {tcp, frame, mode, max_translation_m, max_rotation_rad, workspace} or joint {mode, max_delta_rad}, gripper, controller {kp: null, kd: null}, wait_steps, cameras []). It is checked against the schema, this scene's robots and the hard caps (eef.max_translation_m &lt;= 0.05 m, eef.max_rotation_rad &lt;= 0.3 rad, joint.max_delta_rad &lt;= 0.2 rad); a refused policy changes nothing. It applies from the student's next turn, which starts with a short notice of the limits; each write is a new version (logged, recorded in the run directory), and a later write replaces one still pending. A policy that changes the student's tool list (its first one, another action space or eef mode) starts the student on a fresh thread that begins with the last few messages it was sent; a limits-only change keeps its thread (`thread`: new / same). ars_student_read `policy` has the current one and a scene-prefilled draft.

### ars_student_read

Class: `peer`.

Read the student session's events after `since` (an event seq; default 0): messages, tool calls with their results, approvals and turn ends, at most 50 per call (`next` continues, `more` counts the events left). `kinds` narrows them (message, tool_call, approval, done, error). `images` lists every image the student received in this session (from ARS tools and screenshots the user attached), newest first: index (0 = newest), id, source, step, size. Image content is returned only when selected: `image_count` (the newest N), `image_range` [first, last] (indices, inclusive) or `image_ids`. Each returned image costs input tokens (about 1,200 at a 1024 px long side, about 200 at 256 px; the list gives each one's size). `text_only` returns no image content whatever is selected.

### ars_student_send

Class: `peer`.

Send one user message to the student session: steer its running turn, or start a turn when idle. Unaccepted steering is queued for the next turn; UNKNOWN is never resent automatically. Text and labels are leak-checked. Optional annotations use a student camera image id; coords are pixels: label [x,y], arrow endpoints or box/circle bounds [x1,y1,x2,y2].

### ars_student_wait

Class: `peer`.

Wait until the student's current turn ends (timeout_s 1..600, default 60): status IDLE, TIMEOUT or CLOSED, the turn result, the simulation step and time, and the student's last reply since your last message. A TIMEOUT gives each reply once.

### ars_trace_read

Class: `curate`.

Read attempt outcomes and indexed trace rows, at most 200 per call. Images remain available by student image ID.

## 8.13 Checks and scorecard

### ars_checks

Long checks and builds run until done. They stop after 10 minutes without output.

Class: `scene-edit`.

Runs the recon checks with `args`, the same arguments as the checks CLI (`"$ARS_PYTHON" -m ars.agent_workflows_verified.driver.checks ...`), in the agent's folder and environment, and returns `exit_code` and the output tail (stdout and stderr). When the running scene is HEAD, the editor worker first runs the run's device lanes on a second world of the loaded scene (the check world): the ARS-03 rollout on its device, the PHY-02b settle state, the designated-camera render and the goal labels. Reloads, scene writes and control tools wait meanwhile; read tools go on (the worker serves them between job slices), and the agent's own world is not stepped or reset. The CLI starts with the job (`--world-job`) and reads its results as they are written; the other device lanes, ARS-01, ART-10b and VIS-05 run as concurrent subprocesses meanwhile, their rows in the same order as before. A command-line or workspace error (exit 2) ends the call after the first CLI run. While the call is `RUNNING`, each answer also shows the run so far: `modules` (for each finished module, its counts line and its fail or unknown rows), `in_progress` (the items being checked now, each with `elapsed_s`), `commit` (the commit this run checks) and `head_moved` (true when the scene HEAD is no longer that commit, so the result will describe an older commit). The ARS-03 lanes and the CPU FBA lanes run once per physical identity: camera, lighting, look and record edits reuse their rows. `args` may omit `--scene`: the tool adds the current scene. Any rubric item runs alone with `--id <ID>[,<ID>...]`; `--phase pre-trial` runs the trial-start set (ARS-03, PHY-01, PHY-02a, PHY-02b, ROB-03) the driver runs before each trial, so its rows show before you hand over a candidate. PHY-02a world: standalone MuJoCo on the compiled scene; scene robots are held fixed at their start pose (home keyframe + initial_joints) with no actuator force, except a gripper given initial_ctrl, which stays actuated; the model settles for PHY-02.settle_s (2 s) at its timestep, and every non-robot body must stay within PHY-02.displacement_max_m (1 mm) and PHY-02.rotation_max_deg (0.5 deg). An object a robot given initial_ctrl holds from the start is judged in its holding link's frame, within PHY-02.held_displacement_max_m (5 mm), here and in PHY-02b.

Parameters:

- `args`: the checks command line, e.g. `["--profile", "video-human-single", "--phase", "pre-trial"]`.

## 8.17 Workflow instruction docs

### ars_docs_read

Class: `docs-read` (build and privileged sessions).

Read the instruction docs of the calling workflow (refs/*.md and flow texts) whole, as the driver assembled them for this session's profile (`ars.agent_workflows_verified.assemble`): feature blocks resolved. `names`: paths as the session text links them (`refs/scene.md`, `refs/trial.md#running-a-trial`); leading `./` and `../` are dropped, and only names the workflow's doc index lists are read (`ars.base.contracts.agent.docs_index`). One call takes several names, at most 36,000 bytes of result (compact JSON, UTF-8; one doc larger than that comes alone); a larger request is refused with the split to call instead. Codex code mode shows the model about 40,000 bytes of what one exec cell prints, shared by every result printed there, so the agent calls it alone in its own cell and prints the whole result. A name may end in `#anchor` (a capability's `binds.docs` entry, e.g. `docs/specs/agent-tools.md#ars_scene_add_object`; this document is rendered under that checkout path): the result is that section, from its heading to the next heading of the same or a higher level, named `path#anchor`; an unknown anchor is refused with the doc's anchors. An unknown name is refused with the valid names. No names: every doc with its size. Each call adds a `docs_read` receipt (names, bytes) to the session's tools.jsonl. A session without rendered docs gets an error.

Parameters:

- `names`: Doc paths as linked, e.g. refs/scene.md.

## 8.18 Exploration snapshots and debug set-state

Use these two tools only between trials, to explore and debug: go back to the state before a failed step, or set joints, the base pose or object poses directly, and try a variant. The result is never evidence. After a restore or a `set_state` the state is dirty, and the next trial refuses to start before a reset. Both tools are refused during a trial or attempt, a recording that contains `set_state` cannot be replayed, and the published state carries a `set_state` mark until the reset.

### ars_explore_snapshot

Class: `explore-state` (build and privileged sessions), write.

Exploration only. `save` captures the whole scene (robots, objects, contacts and solver carry, actuator inputs, TCP goals; constraint and particle state where the scene supports boundary checkpoints, otherwise the save is refused with the reason) under `label` (1..64 letters, digits, `_ . -`; the same label overwrites); at most 4 are kept, in this worker's memory, and a scene reload drops them. `restore` pauses, releases a body drag, copies the snapshot back and checks it bitwise against the capture (else nothing changes); contact readings refresh at the next step. `list` shows the labels with step, time and bytes; `drop` removes one. After a restore the state is dirty: the next trial refuses to start until a reset. CPU (MuJoCo C): stepping on from a restore repeats the original run bitwise. CUDA (MuJoCo-Warp): the restore is bitwise, but the following steps differ at float-rounding level (contact-rich states: about 1e-5 m after 2 s; `solver_options.deterministic` is off by default).

### ars_set_state

Class: `set-state` (build sessions only, never during a trial or data collection), write.

Debug only, no physics. For building/debugging scenes. Never use in RL data collection, BC data, or h2s/r2s trials: it produces no control commands and the result is not physically reachable. One argument shape for every embodiment: `instance` with `joints` {name: value} (any slide/hinge joint: arm, hand, gripper, wheel, steering, virtual base joints, an articulated object) and/or `base` {x, y, yaw_deg} (the chassis pose in the world frame of `base_pose`: the virtual x/y/yaw joints of a planar base, else the free root of a wheeled or legged base; height, roll and pitch kept), and `bodies` {body label, its last segment or an entity: {position, quaternion xyzw}} for free bodies. Positions are written directly with zero velocity; joints coupled by a linear joint equality (mimic fingers) follow. Every controller layer restarts from the new state: each position servo driving a written joint gets the input that holds it (static balance, gear, tendon and passive spring included, clamped to the declared range; joints without one are listed in `not_held`), the instance's joint targets and TCP goals, the base drive (park brake, skid yaw correction, legged policy history) and wheel odometry (shifted by the same planar move). Before writing, the target is checked for overlap: when a moved body would sit more than 1 mm deeper in any collision-enabled pair (the scene or the robot itself) than it does now, the call is refused, nothing is written and the pairs are returned. After it the state is dirty: the next trial refuses to start until a reset.

## 8.21 Delegated item workers

A build session that was started with `delegation` can give one item of its list to a worker session. The worker has its own MCP token, record and token budget. It has the build tier but only the classes in `tags.WORKER_CLASSES`, changes only its own item through the item tools, and must send `expected_head` with every scene write. Its working directory is `.agent/items/<item>/` in the scene repository, and its sandbox can write only there. `backend` selects the CLI of the worker: `codex` (default) or `agy` (Antigravity CLI). `agy` cannot limit the writable directory by itself; ARS approves only `ars` tools and file edits inside the working directory.

`expected_head` is an optional parameter of every tool that writes to the scene repository, and required for workers. If HEAD has moved since, an object write (add, move, set_params, remove, object evidence) answers CONFLICT only if the entry or files of that object changed; any other write answers CONFLICT in every case. Nothing is written then, and the answer holds `head`, `expected_head` and `changed`.

### ars_delegate

Class: `delegate` (build sessions started with delegation). Starts a worker session.

`brief` (required), optional `scope` (`{names[], region[6]?}`: exact names or `prefix*`, advisory, shown at merge), `frames` (`[[first, last], ...]` source-video frame numbers, validated against the video; default the whole video), `video`, `worker_id` (continue an ended, unmerged worker on its line), `budget_tokens` (default 100k, clamped to the stage budget left) and `timeout_s` (default 3600). `role` (`builder`, the default, or `finisher`) exists only in a multi-worker run (class `delegate-roles`); a single-worker run neither shows nor accepts it, and runs one worker at a time. Starts the worker on its own Git line (worktree `line/<id>` from HEAD) with its role's opening text (flows/human2sim/sessions/<role>.md + line.md) and returns at once with `id`, `role`, `branch`, `line`, `base`, `scope`, `frames`, `session`, `state` and `budget_tokens`. Calls past `max_workers` (default 4, cap 8) queue. The worker ends when its turn ends, when its charged tokens pass `budget_tokens` (state `budget`) or after `timeout_s` (state `timeout`): it is interrupted, then stopped; its usage is kept.

### ars_delegate_status

Class: `delegate`, read.

Without `worker_id`: every worker of this session. With it: `state` (starting, running, completed, failed, budget, timeout, stopped), `tokens`, `usage`, `elapsed_s`, `reason`.

### ars_delegate_result

Class: `delegate`, read.

`worker_id`, optional `wait_s` (0..600): waits that long for the worker to end. An ended worker returns its status plus `files` (under the line's `.agent/` with bytes and sha256), `reported` (its `result.json`), `head`, `diff`, `final_message` and `tool_calls` (tool, status, thread). A running or queued worker returns its status and a note.

### ars_delegate_merge

Class: `delegate`. The preview only reads; `accept: true` writes to the main line and reloads the scene once.

`worker_id`, optional `accept` (bool, default false), optional `resolve` (`{entity: "mine"|"theirs"}`, where `mine` is parent HEAD and `theirs` is the worker's line). The preview without `resolve` is prepared when the worker ends and again after each accepted merge; it is used while HEAD and the line are unchanged. Preview runs a 3-way merge (`git read-tree -m -i --aggressive` into a temporary index + Python per-entity `scene.json` merge) and returns `diff`, `conflicts`, `outside_scope`, `neighbours_changed`, `errors`, and (in stage 3) an in-process MuJoCo `physical` delta. `accept: true` requires a prior preview matching the current HEAD, line tip, and `resolve` (otherwise refuses and asks to re-preview); an empty line returns `status: "nothing to merge"` without committing; otherwise it creates a 2-parent merge commit via `commit-tree`, fast-forwards main, deletes the line worktree and branch, records one `.recon/trajectory.jsonl` edit event, and reloads the editor once.

### ars_line_sync

Class: `line-sync` (line workers only).

Optional `resolve` (`{entity: "mine"|"theirs"}`, where `mine` is the worker's line and `theirs` is parent HEAD). Merges the coordinator's latest scene HEAD into the worker's line worktree using the same 3-way merge, returning `status` (`UP_TO_DATE`, `FAST_FORWARD`, `MERGED`, `CONFLICT`), `commit`, `main_head`, `conflicts` and `diff`.

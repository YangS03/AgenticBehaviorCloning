---
name: scene
description: Building the scene (objects and layout, model sources, cameras, evidence).
mode: on_demand
readers: [build, worker, builder, finisher]
stage: build
order: 110
---
# Scene building, cameras, and evidence

## Objects and layout
<!-- need: goal: require everyday room layout, video-scale work sites, and optimistic locking | evidence: INV-01, VIS-07, HUM-06, tools/scene.py:946-974 -->
- Build floor, moved/touched objects, supports and camera-visible surfaces. Keep rooms plausible except robot supports. Default: every movable item on a reachable surface (mobile reach included) is a separate `free: true` body; static is only for structure, fixed furniture or fixtures, and unreachable items (record `static_reason` in its sidecar if an exception is needed).
- Set `ground_height` via `ars_scene_set_ground`. Remove `scene_anchor` on first object. `support=floor` rests atop floor. Match video floor via `ars_scene_set_look` on `ground` (grey checker default) or a floor object.
- Keep work sites at video scale (`HUM-06`). Only fixed-base `space`/`unavailable` allows compression (declare `moved: {translation_m,rotation_deg,reason}`, shift `ego` poses).
- Check framing gaps via `ars_view_coverage`. Never narrow FOV to hide absent background. Far geometry may be `visual_only` with a reason.
- Check layout, walkways, and hidden spaces (under tables, inside cabinets, tabletops) from above or in section beside a source frame (`ars_recording_render` `section`); eye-level views hide depth, spacing, and overlaps.
- Concurrent writes need `expected_head` (object writes check that object; others check the repo). `status: "CONFLICT"` writes nothing; re-read and retry.

## Model sources
<!-- need: failure: agents fall back to crude boxes instead of library or Blender assets | evidence: reference/scene.md:21-44, ROBOT.md:8 -->
Try in order; never reshape an object to ease grasping, and never build upholstered, organic, contoured, or textured furniture/props from primitives:
1. Furniture, appliances, props, and specific products -> search the asset library first (`"$ARS_PYTHON" -I -m ars.world.assets.library.retrieve "<query>"`, inspect the six-view sheets, add with `ars_scene_add_object` `{"kind":"library","id":<id>,"free":true}` for movable items, MJCF included); if no library match fits, model a Blender GLB (`"$ARS_PYTHON" -m ars.world.assets.build.blender <script.py> <dir>`, then `{"kind":"import","dir":"<dir>"}`—never fall back to primitives).
2. Truly geometric, untextured parts only (walls, floors, plain slabs, rods/shafts, screws, flat boards) -> `kind: "primitives"` (hollow/tubular: `tube`/`cup` or CoACD + separate visual mesh, never box-sector rings).
3. Dimension-exact mechanics (threads, shafts, hole patterns) -> CadQuery (`kind: "mesh"`, texture in Blender).
4. Soft goods, special materials, effects, or mechanisms (pillows, cushions, and towels with no library match -> Blender soft goods, capability `1.1.9`; films, denting cushions, cloth, threads, springs, magnets, lights, stains, cutting, release rules, behaviour scripts) -> search the capability tree (`ars_capability_search`, then `ars_capability_get` on the node): it gives the tool, schema, parameters, and limits.
- Log source errors and library skips (with queries tried) in `## Build <n>`. For articulated imports, add bodies/joints to the `ars_asset_check` folder reusing CoACD colliders (`kind: "mjcf"`, `"blender": "<dir>"`). Stop when check passes and views match.

## Collision, joints, and deformables
<!-- need: contract: non-inferable collider, joint, soft-body, and release-rule rules | evidence: COL-01, PHY-07, PHY-11, SCHEMAS.md:27 -->
- Match collision to every visible link (`COL-01`, `visual_only` only for distant scenery). Keep cavities open. Use primitives or `hull` for convex parts, one collider per small cylinder. Mesh/import default `coacd` fits in background. After 5 s add can use a temporary hull. Check `fitted_collision` for failures. Live tools, checks and merges wait. Keep reachable movable props `free: true`. Adding or merging free bodies bakes small settle shifts automatically. PHY-02a and PHY-02b measure each free root. Coupled rest checks use supporting contacts and filled container regions. Liquid rest is reported per material as tail RMS speed and specific kinetic energy. ART-10b reports hinge and slide drift per joint. Jointed parts touch parent (<= 3 mm gap, `PHY-11`).
- In MJCF name all bodies/geoms/joints. Box `size` is half-size. Use absolute `initial_joints` (m/rad, zero MJCF `ref`). Passive joints are unactuated hinges/slides. Higher contact `priority` wins outright (gripper pads usually 1).
- Visibly deforming items must be cloth, soft, or film (`PHY-07`); never use hinged rigid plates or rigid lids with switchable welds, and never bind, pin, or attach cloth or film to grippers.
- Look up tools, schemas, material parameters, release rules, and behaviour-script setup for deformables, effects, or mechanisms in the capability tree (`ars_capability_search`, then `ars_capability_get`).

## Cameras and video evidence
<!-- need: contract: camera rig schema, OpenCV axes, and video/embodiment evidence fields | evidence: SCHEMAS.md:30-38, VIDEO.md:40-56, HUMAN.md:23-36, recon_agent/card.py -->
- Run `ars_frames` before chaining poses. Set cameras via `ars_scene_set_cameras` (`ars.camera-rig.v1`, <=4194304 px total, 1..2048/side, OpenCV +X right/+Y down/+Z forward, xyzw unit quat; wrist sensors via `ars_robot_bind_sensor` + `mount.kind: "sensor"`). Check occlusion at planned key poses via `ars_view_render`/`ars_view_visibility`.
- `ars_camera_fit` refits source-frame cameras from correspondences (per-frame errors; advice only).

```json
{"id":"top_down","model":"pinhole","width":640,"height":480,"intrinsics":{"fx":525,"fy":525,"cx":319.5,"cy":239.5},"mount":{"kind":"world","position":[0,0,2],"quaternion":[1,0,0,0]}}
```

- Extract frames via `"$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.rec video strip|frames`. Use >= 2 scale cues (`CAM-02`), keep some visible keyframes out of fitting for the silhouette check (`VIS-08`), and list person-occluded items in `frames[].excluded`.
- Per-frame camera estimates (`cameras`, `correspondences`): mark several well-spread points on every compared frame, check each estimate in one `compare_frames: [[N, "estimated"]]` still (subject visible, floor/walls upright), and refine the worst frames of the `CAM-01` report line when their errors are large.
  `cameras` rows name a `frames[].frame` by `frame_id` (no image paths; unknown ids are refused), e.g. `{"kind":"cameras","payload":{"frames":[{"frame_id":120,"width":1280,"height":720,"intrinsic_matrix":[[900,0,640],[0,900,360],[0,0,1]],"camera_to_world_opencv":[[1,0,0,0],[0,0,1,-2],[0,-1,0,1.4],[0,0,0,1]]}]}}` or `{"path": "<estimates file>"}`.
- `evidence/video.json` (`ars_scene_write_evidence(object="video", scope="scene", entries=[...])`): `indexes`, `cameras`, `frames[{frame,sha256,t_s,usage,visible,excluded}]`, `correspondences`, `scale`, `camera_evidence`, `comparisons`, `contacts[]` (hand-object contacts cited by card `video.contacts`, checked by `HUM-16`), and `embodiment{human,mapping,idle,bases,outcome,cameras,sites,relocations,infeasible?}`.

Example video evidence fields:
```json
{"frames":[{"frame":0,"visible":["tray"],"excluded":{"cup":"behind tray"}}],
 "camera_evidence":{"source":"evt-3","level":"inferred","cue":"table edges"},
 "scale":[{"source":"tray width","known_m":0.3,"modeled_m":0.31,"uncertainty_m":0.02,"frames":[0],"level":"inferred","cue":"rim"}],
 "embodiment":{"human":{"excluded":true,"cue":"camera wearer"},"mapping":[{"hand":"right","robot":"arm","steps":["load"],"frames":[0],"level":"inferred","cue":"reaches"}],
 "idle":[],"bases":[{"robot":"arm","position":[0,0,0],"quaternion":[0,0,0,1],"support":"floor","frames":[0],"level":"inferred","cue":"beside table"}],
 "outcome":[{"object":"tray","frames":[0],"level":"inferred","cue":"tray filled"}],"cameras":[{"id":"front","from_frame":0}]}}
```
A card adjustment cites replaced contacts as `"replaces":{"contacts":["c1"]}`.

## Object sidecars
<!-- need: contract: sidecar fields and evidence-level rules for static/gen checkers | evidence: SCHEMAS.md:10-16, RUNTIME_AND_TOOLS.md:58-74 -->
Batch `evidence/<entity>.json` via `ars_scene_write_evidence(object="<entity>", scope="object", entries=[...])` (outside paths copy to `evidence/files/<sha[:16]>/`): `params` maps MJCF numeric attributes/globs (`geom_*.size`) to `{level, source?, cue?, uncertainty_m?, material?}` (`measured|observed|inferred|prior|assumed`; `measured` cites `evt-<seq>` or frame ID); plus `parts` (`carcass|door|drawer|front|handle|shelf|panel|fixed`), `cavities`, `support`, `static_reason`, `visual_only`, `deformation`, `openings`, `asset_source`, `limitations`.

```json
{"object":"object_a","params":{"geom_a.size":{"level":"inferred","cue":"source frame"}},"parts":{"geom_a":"panel"},"support":"floor","visual_only":{},"limitations":[]}
```

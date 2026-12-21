# Offline render tool (scene_tools.render)

`ars.agent_workflows_verified.scene_tools.render` renders the scene and compares it with the input photos and the scan. Cameras are written the Blender way. Lighting is not set here: set the scene's lighting with `ars_scene_set_lighting` ([lights](../../src/ars/agent_workflows_verified/refs/look.md#scene-lighting-and-environments)).

- [Cameras](#cameras) (below): camera fields, aligning with input frames, conversion to OpenCV intrinsics, ad-hoc cameras on the command line
- [look stills and final video](../../src/ars/agent_workflows_verified/refs/look.md#comparison-stills-limits-and-final-video): look stills and comparisons, the seal's final video
- [look files](../../src/ars/agent_workflows_verified/refs/look.md#look-files-and-textures): look files `evidence/look/<object>.json` (per-geom materials without touching the MJCF) and how the ARS front end shows the same materials

In prose, `render`, `rec` and `view` mean the modules `ars.agent_workflows_verified.scene_tools.<name>`, run as `python -m ars.agent_workflows_verified.scene_tools.<name>`; `<C>` is the `ars_checks` tool.

Rendering only reads the scene, gives no rubric verdict and needs no commit: it renders the **working tree** (uncommitted changes included), writes under `<scene root>/.agent/renders/<time>_<engine>/` and logs one `render` trace event per run.

## Common commands

```text
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147                    # input frame 147: photo | render | outlines | depth difference to scan
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147 --frame 504 --only "object_*"
python -m ars.agent_workflows_verified.scene_tools.render shot --orbit object_a:6        # 6 views around one object
python -m ars.agent_workflows_verified.scene_tools.render shot --view top --section=-,-,-,-,-,1.5 --beside 147 --reach
python -m ars.agent_workflows_verified.scene_tools.render shot --view top --section=-,-,-,-,-,0.72 --focus table_a  # under a table
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147 --state open       # every limited joint at its far end
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147 --joint object_a/joint_a=1.2
python -m ars.agent_workflows_verified.scene_tools.render shot --camera all --engine NYX      # cameras from render.json, path traced
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147 --only object_a --parts   # extra sheet: handles, seams, hinge axes over the photo
python -m ars.agent_workflows_verified.scene_tools.render shot --frame 147 --label "object_*"            # write object names on outline and depth sheets
python -m ars.agent_workflows_verified.scene_tools.render check                               # validate render.json, list cameras, looks and textures
python -m ars.agent_workflows_verified.scene_tools.render camera-from-frame 147               # Blender camera fields reproducing an input frame
python -m ars.agent_workflows_verified.scene_tools.render export-blender --camera all [--run] [--hide "object_a/geom_*"]  # export .blend
python -m ars.agent_workflows_verified.scene_tools.render ars-appearance                      # ARS front-end appearance profile
```

Run from the scene root, or pass `--scene <scene root>`.

`--state open` puts every limited hinge/slide joint at the limit farther from its home value (if home is already open, that end is the closed position). `--joint` sets joints one by one.

Other flags:

| Flag | Effect |
|---|---|
| `--show visual\|collision\|all` | visual or collision geometry (default: same rule as the ARS display) |
| `--percentage` | override resolution percentage |
| `--samples` | NYX sample count |
| `--tol` | depth comparison threshold (default 0.03 m) |
| `--no-scan` | skip the scan comparison |

## Engines

| Engine | Use | Speed | Notes |
|---|---|---|---|
| `WORKBENCH` (default) | shape, position, joints | seconds | exact per-pixel ray casting, fixed studio light; shows the textured base colour; PERSP and ORTHO |
| `NYX` | material preview | ~10–25 s per camera, mostly start-up; up to ~50 s at full resolution, with several cameras, or after an automatic re-render (a black NYX image halves the samples, down to 8, and renders again) | gs-nyx path tracing; needs `render_python` in the env config; PERSP only |

`--engine` overrides per run; the default is `render.engine` in `render.json`.

NYX shots and `export-blender` use fixed inspection lighting: one sun and a uniform grey sky, Standard view at exposure 0 (`check`, `shot` and the export print it). It is not the scene's lighting: judge lighting in a ray-traced `ars_recording_render` still.

`evidence/render.json` (`"schema": "scene-recon.render.v1"`; an unknown field is an error) sets the engine, samples, resolution and cameras ([fields](#fields)) of these renders only; ARS renders never read it. Materials come from MJCF and look files ([look files](../../src/ars/agent_workflows_verified/refs/look.md#look-files-and-textures)); a render.json with `lights`, `world`, `view` or `materials` is refused.

## Reading the output

Per view: a sheet `<camera>.png` and the plain render `<camera>_render.png`, under `<output root>/renders/<time>_<engine>/`. Sheet panels:

1. **Reference**: the photo for input-frame cameras; a grey render of the scan for other cameras.
2. **Render**.
3. **Outlines**: each object's outline over the reference, colours in the legend at the bottom. An outline off the photo's edges means wrong position or size.
4. **Model minus scan depth** (object pixels only): grey = agree; blue = model nearer than scan (bulges out or sits too far forward); red = model farther (missing piece or sits too far back); saturates at ±2·tol; black = no scan surface there.
5. **Parts** (only with `--parts`): the dimmed reference with each part's visible outline by its sidecar `parts` role: yellow handles (also semi-transparent fill), cyan doors, drawers and fronts (`door`/`drawer`/`front`), orange `panel`/`shelf`, white `carcass`, grey parts without a role. Lines between neighbouring parts are the seams. Magenta lines are hinge (revolute joint) axes spanning the moving part: thick solid where visible, thin dashed where occluded. Handles, seams and hinge side should land on the photo's; a handle on the other side, shifted seams or a hinge axis on the handle side usually mean the object is mirrored, turned 180° or hinged on the wrong side.
   - `--parts` draws all roles and hinge axes by default; restrict with a comma list, e.g. `--parts handle,front,hinge` (`hinge` = hinge axes). A part's role comes from its own geom name, else from its body's name, as in the checker. Unnamed geoms are ignored by the checker and drawn grey here; objects without sidecar `parts` get grey outlines only.
   - The checker overlays (`<C> --only overlay`) draw model edges and hinge axes in the same colours, from views the checker chooses. They are a visual aid.

`--label` writes each object's name at the middle of its visible part on the outline, depth and parts sheets (box colour = outline colour); `--label "object_*"` labels only matching objects. Off by default, and off in the post-commit check. `summary.json` records `label` and `parts`, the joint values used (`joints`) and, per object, `beyond_tol` (share of its scan-backed pixels off by more than tol) and `median_abs_m`.

## Limitations

- Only MJCF geometry is shown: mesh, box, cylinder, capsule, sphere, ellipsoid. Planes are not rendered; with implicit ground enabled, a grey square ground is drawn 2 mm below it instead of the MJCF plane, so a floor you model at `ground_height` will not z-fight with it.
- Look texture slots ([look files](../../src/ars/agent_workflows_verified/refs/look.md#look-files-and-textures)): base colour, ORM (roughness/metallic), normal and emission textures are rendered; occlusion textures and `occlusion_strength` are ignored (the path tracer computes occlusion). MJCF `<texture>`: [look files](../../src/ars/agent_workflows_verified/refs/look.md#look-files-and-textures).
- Nyx draws glass opaque and omits clearcoat and sheen. Only Nyx Fast clips masks (NYX shots use the reference tracer, so they draw masks opaque). Blender exports these fields.
- Renders do not use ARS's own renderer. The ARS front end (Nyx viewport, designated cameras, `ars_recording_render`) shows the same materials via the appearance profile ([look files](../../src/ars/agent_workflows_verified/refs/look.md#look-files-and-textures)) and the scene's lighting.

## Cameras

Camera fields keep Blender (bpy) names and meanings with two changes: **angles are always degrees, with a `_deg` suffix**, and `resolution_x/y` live in each camera, since every camera is one image. Cameras in the .blend from `render export-blender` map one-to-one to these fields. (`render` = `python -m ars.agent_workflows_verified.scene_tools.render`.)

World frame as in the scene: Z up, metres.

### Fields

| Field | Default | Meaning (as in Blender) |
|---|---|---|
| `name` | required (optional for `frame` cameras, default `frame_<id>`) | camera name, also the output file name |
| `type` | `PERSP` | `PERSP` perspective; `ORTHO` orthographic (WORKBENCH engine only) |
| `location` | required (optional for `frame` cameras) | position [x, y, z], m |
| `rotation_euler_deg` | [0, 0, 0] | Blender `XYZ` Euler angles (deg), R = Rz·Ry·Rx. All zero: camera looks down −Z, image up is +Y |
| `look_at` | — | instead of `rotation_euler_deg`: a point [x, y, z] or an object name (its bounding-box centre). Camera −Z points at the target, +Y as close to world +Z as possible (Blender's Track To constraint). Not both |
| `lens` | 50 | focal length, mm |
| `sensor_width` / `sensor_height` | 36 / 24 | sensor size, mm |
| `sensor_fit` | `AUTO` | `AUTO`: `sensor_width` spans the longer image side; `HORIZONTAL`: spans the width; `VERTICAL`: `sensor_height` spans the height |
| `shift_x` / `shift_y` | 0 | lens shift as a fraction of the longer image side (after pixel aspect). +x moves content left, +y moves it down |
| `clip_start` / `clip_end` | 0.01 / 100 | near/far clip, m |
| `ortho_scale` | 6 | ORTHO: world width of the longer side, m |
| `resolution_x` / `resolution_y` | 960 / 540 | output pixels (before percentage) |
| `pixel_aspect_x` / `pixel_aspect_y` | 1 / 1 | pixel aspect ratio |
| `frame` | — | input frame number; expands to a camera that reproduces that frame exactly (below). Other fields given alongside override the expansion |
| `note` / `evidence` | — | free text, not used in computation |

Output size = `resolution_x/y × render.resolution_percentage / 100` (`--percentage` overrides per run). The percentage scales pixels only; the field of view is unchanged.

### Aligning with input frames: `frame`

`{"name": "k01", "frame": 147}` is input frame 147's camera (same intrinsics, pose and resolution). Its reference image is that frame's photo, so photo and model compare directly.

- Show the expanded Blender fields: `render camera-from-frame 147`.
- Move from that frame: `{"name": "k01_left", "frame": 147, "location": [...]}`; `frame` supplies the rest.
- Aim at an object: add `look_at`; the frame's rotation is then dropped.
- No render.json needed: `render shot --frame 147`.

Input frames usually have an off-centre principal point and may have fx ≠ fy. The expansion encodes the principal point as `shift_x/shift_y` and fx ≠ fy as `pixel_aspect`, so it remains a plain Blender camera and stays exact when exported to Blender.

### Conversion to OpenCV intrinsics

Implemented in [`rendering/camera.py`](../../src/ars/agent_workflows_verified/scene_tools/rendering/camera.py); unit tests compare it with `lib.project`. PERSP camera, output W×H pixels, pixel aspect ax, ay:

```text
physical size  pw = W·ax, ph = H·ay
fit            AUTO: sensor = sensor_width, extent = max(pw, ph)
               HORIZONTAL: sensor = sensor_width, extent = pw
               VERTICAL:   sensor = sensor_height, extent = ph
f         = lens / sensor · extent
fx = f / ax,  fy = f / ay
cx = (W − 1)/2 − shift_x · max(pw, ph) / ax
cy = (H − 1)/2 + shift_y · max(pw, ph) / ay
```

Pixel coordinates follow OpenCV: the centre of the top-left pixel is (0, 0). Pose: `c2w_opencv[:3,:3] = R_blender · diag(1, −1, −1)`; a Blender camera looks down −Z with +Y up, an OpenCV camera looks down +Z with −Y up.

### Ad-hoc cameras on the command line

No render.json entry needed:

| Flag | Camera |
|---|---|
| `--frame N` | input frame N |
| `--camera NAME` / `--camera all` | cameras from render.json |
| `--orbit OBJ[:N]` | N perspective cameras (default 4) around an object (globs allowed, `scene` = all objects), elevation 30°, 35 mm, distance chosen so the bounding box fits |
| `--view SIDE` | built-in WORKBENCH view from `top`, `bottom`, `+x`, `-x`, `+y`, `-y`, or `DX,DY,DZ` (towards the camera); orthographic by default (`--persp` for perspective) |

With none of these: render.json cameras if any, else an orthographic top view plus 4 orbit views.

### Views and section cuts

`--view` renders `view.png` with the built-in Warp raycaster (NYX/OVRTX are unchanged; `--engine` does not apply to `--view`). Output always stays inside the rendered scene's `.agent/renders/` directory.

| Option | Effect |
|---|---|
| `--view SIDE` | camera side: `top`, `bottom`, `+x`, `-x`, `+y`, `-y`, or `DX,DY,DZ` (vector from scene towards camera). Orthographic by default (adds a metre scale bar); `--persp` switches to 50 deg vertical FOV perspective |
| `--section X0,Y0,Z0,X1,Y1,Z1` | draw only geometry inside this world-axis box (`-` leaves a side open). Geometry outside is skipped; cut faces of solids crossed by the box are capped and hatched |
| `--focus GLOB[,GLOB]\|X0,..,Z1` | frame the matching objects or world bbox (+0.3 m margin), clipped to `--section` if given |
| `--hide GLOB[,GLOB]` | hide objects or `object/geom` labels (paired with `--only GLOB`) |
| `--beside N` | place input frame `N` left of the view at the same height |
| `--reach` | orthographic `--view top` only: report floor sizes, walkable and reachable area (0.5 m body under a 1.5 m cut), 5th-percentile passage width, and unreached seats/doors |

Common cuts: floor plan (`--view top --section=-,-,-,-,-,1.5 --beside N --reach`), under a table (`--view top --section=-,-,-,-,-,0.72 --focus table*`), inside a cabinet (`--view +x --section X0,Y0,Z0,X1,Y1,Z1 --focus cabinet*`), tabletop close-up (`--view top --focus tabletop*`).

Standalone CLI (used by `ars_recording_render` `section` on any scene root): `python -m ars render-view --scene <root> [--out <.png inside root>] --view ... [--persp] [--section ...] [--focus ...] [--only ...] [--hide ...] [--beside <image>] [--reach]`.

### Looking into rooms from outside

When the camera is outside the bounding box of all objects (typical for orbit and top views), the WORKBENCH engine and the depth comparison **skip back faces**: walls and ceilings are transparent from outside, like a dollhouse. The scan is treated the same way. `backface_cull` per view in `summary.json` records this. NYX renders physically without this, so from outside a closed room only the outer walls are visible.

### Consistency with Blender

| Item | Status |
|---|---|
| Intrinsics (sensor fit, shift, pixel aspect) | follows Blender source conventions; cameras from `export-blender` rendered in Cycles match NYX outlines |
| Euler angles, look_at | `look_at` is resolved to `rotation_euler_deg` before export; no constraint needed in Blender |
| ORTHO | exportable to Blender; NYX does not support it and errors |
| Fisheye | designated cameras and sensor packs only (`model: "fisheye"`, below); the Blender cameras of this section are pinholes, and a fisheye field here is an error |
| Depth of field, motion blur | unsupported (no such fields; writing them is an error) |

### Fisheye cameras

A scene camera (`ars.camera-rig.v1`) or a sensor-pack stream may be a fisheye: `model: "fisheye"` with `intrinsics {fx, fy, cx, cy}` and `lens {k: [k1, k2, k3, k4], fov_deg}` (OpenCV fisheye, Kannala-Brandt; all-zero `k` is the ideal equidistant lens). A ray at angle `a` from the axis lands at `r(a) = a (1 + k1 a^2 + k2 a^4 + k3 a^6 + k4 a^8)` focal lengths from the principal point; pixel centres are integers. `fov_deg` is the full angle of the image circle, at most 280; the picture is black outside it. `ars.world.render.fisheye.projection` has `project` and `unproject`.

`newton_warp` casts the lens rays exactly. Nyx and OVRTX have no wide fisheye, so `ars.world.render.fisheye.resample` renders one to five pinhole views from the same point in one call and resamples them through the lens, blending where views overlap: one fisheye frame costs that many views. A fisheye camera gives colour only: depth and segmentation are refused, never returned from a pinhole. RL camera observations and the physics view refuse a fisheye.

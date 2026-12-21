# world.render interface

Signatures, renderer contract and scheduling of the viewport stream. For usage, the table of renderers and environment variables see the [README](README.md). Data formats for look and optics are in [contracts/render](../../base/contracts/render/README.md); worker commands are in [runtime](../../app/runtime/INTERFACES.md).

## Modules

Import from the module that defines a name; the packages re-export nothing.

| Module | Content |
|---|---|
| `render.scene` | Scene facts for all renderers: `render_scene`, displayed shapes, pinhole checks, tessellation |
| `render.poses` | `quat_wxyz(xyzw)`, `optical_to_back(optical)` (right/down/forward to right/up/back), `usd_camera_matrix(world_from_optical)`; `shape_world_poses(shape_ids, shape_body, shape_local, body_q, out, fmt)` writes shape poses on the device, `fmt` = `pos_wxyz` (Nyx) or `usd_mat44d` (OVRTX) |
| `render.cameras` | `xform_from_matrix`, `look_at_matrix`, `BoundCamera`, `pose_matrix`, `bind_camera_rig`, `resolve_camera_poses` |
| `render.fisheye` | `projection.project/unproject(view, ...)`; `resample.pinhole_views(view)`; `resample.Lenses(device).render(draw, views, outputs)` |
| `render.registry` | `RendererSpec`, `RendererOption`, `RENDERERS`, availability, warm-up |
| `render.stream` | `RenderStream`: views, frame slot, encoder thread |
| `render.observation`, `render.capture` | RGB-D capture of several cameras on the owner thread |
| `render.newton_warp.tiled`, `.stream` | `NewtonTiledRenderer`; `NewtonStreamRenderer` for the viewport |
| `render.nyx.renderer`, `.materials` | `NyxStreamRenderer`; `nyx_material(nps, material, *, mode, exposure_ev=0.)` maps a look v2 material to Nyx |
| `render.ovrtx.renderer` | `OvrtxStreamRenderer` |

Videos of recordings are made by `app.runtime.media.recording` (`ars video`).

## Synchronous RGB-D rendering

`render.observation.capture_many` captures all cameras at one state with the selected renderer. `newton_warp` gives RGB and depth, the other renderers RGB.

`tiled.render_many(model, state, cameras, description=None, *, supersample_2x=False)` is a separate helper for tests and small tools. `cameras` is a list of `(Camera, world_from_optical 4x4)` (right, down, forward). It returns `{camera.id: {rgb: uint8[H,W,3], depth: float32[H,W]}}`. Depth is along the optical axis in m; invalid values are 0. More than one world raises ValueError. The caller holds the owner lock.

`NewtonTiledRenderer(model, description=None, fields=None, extra=None, textures=())` can be reused:
- `refit(state)` updates the shapes. `update(...)` renders on the device and returns `(colors, depths or None)`. `render(...)` also copies to the host and returns `{rgb[, depth]}`.
- `calibration` is `(fx, fy, cx, cy)`, `optical` is world_from_optical. `cache=True` keeps the rays of the last size and intrinsics.
- It draws a render copy of the model with smooth and creased normals. Physics and collision meshes do not change.

Camera conventions are in the [camera guide](../../../../docs/specs/multicamera-rgbd.md).

## Viewport render streaming

**Rule for new features:** a new geometry type, material or texture feature must work in all renderers, or the asset check must refuse it. Each renderer also declares its anti-aliasing (`anti_aliasing`: method, effective_samples, default_on).

Protocol fields and limits are in [contracts/render](../../base/contracts/render/README.md#viewport-render-streaming). MJCF and OBJ/MTL materials are read by `base.contracts.render.source_material`; textures follow the [MJCF mapping](../../base/contracts/render/README.md#mjcf-textures). An unsupported color texture prints `TEXTURE_UNSUPPORTED` and is replaced by its mean color x rgba.

### Renderer specification

`registry.RENDERERS` lists `RendererSpec(id, availability, create, capabilities=..., options=...)`:

| Member | Meaning |
|---|---|
| `availability(execution)` | Reason code or None; computed once per stream |
| `create(execution, workdir)` | Builds the renderer on the owner thread in a private temporary folder |
| `view_issue(view)` | Reason code if the renderer cannot draw this camera model |
| `options` | `RendererOption(name, kind (int or bool), default, minimum, maximum)`. Unknown names give `OPTION_UNKNOWN`, wrong values `OPTION_INVALID` |
| `warm` | Optional function that runs in the background when a stream starts |
| `loads_alone` | The libraries of this renderer are loaded only on the owner thread, after all `warm` functions have ended. OVRTX sets it: loading usd-core beside another thread that loads a library can deadlock the worker |

Renderer methods are described in the [README](README.md#backend-contract).

### Newton Warp

One world, no clear effect surfaces (`CLEAR_SURFACES_UNSUPPORTED`) and no liquid surface layer (`SURFACE_FLUID_MESHES_UNSUPPORTED`). The option `supersample_2x` (default false) renders at twice the size and averages 2x2 pixels. `newton_warp` does not draw a `look`.

### Nyx

- Needs `gs_nyx` and `torch` (`NYX_UNAVAILABLE`), CUDA (`CUDA_REQUIRED`), one world, and shapes of type PLANE, BOX, SPHERE, CAPSULE, CYLINDER, MESH, ELLIPSOID, CONE, HFIELD or CONVEX_MESH (`GEOMETRY_UNSUPPORTED`).
- Options: `spp` (1-256), `denoise`, `transmission` (default true). A change rebuilds the scene.
- Views with fx != fy or an off-center principal point are drawn on a larger film and resampled.
- Without a look, a shape has its own color or texture, roughness 0.6 and the same light as Newton. `ARS_RENDER_APPEARANCE` applies an [appearance profile](../../base/contracts/render/README.md#render-appearance); an invalid one gives `APPEARANCE_INVALID`.
- Material fields that Nyx cannot draw (blend, clearcoat, sheen, specular, occlusion) are ignored, with one line on stderr per field. ARS draws transmission itself (`nyx/transmission.py`).
- Scenes with a behavior `look` change materials, lights and visibility with the object states.
- One process has one Nyx renderer. A change of image size, fy or number of views restarts it (about 1 s; the first start takes several seconds).
- With denoising, `nyx_fast` takes more samples (up to 256) if a visible light is very bright.
- Nyx and CUDA must use the same GPU (`NYX_GPU_UUID_MISMATCH`).

### OVRTX

- Needs `ovrtx`, `ovstage`, `pxr` and `warp` (`OVRTX_UNAVAILABLE`), either in this environment or in the sidecar environment, and at least `ARS_OVRTX_MIN_VRAM_GB` of GPU memory (`OVRTX_VRAM_INSUFFICIENT`). OVRTX is proprietary NVIDIA software; ARS does not ship it.
- Options: `spp`, `denoise`, `passes`, `sky_dome` (default true: even gray sky if the scene has no environment map).
- Pixels are square: with fx != fy, OVRTX draws with fy = fx and adds a note.
- Particles are drawn as balls, cloth and soft bodies as moving meshes. The scene is one USD stage in ARS world coordinates; poses and vertices are written on the GPU.
- `reset_history()` clears the denoiser history before a cut or a still image.
- Diffuse surfaces look slightly darker than in Nyx under the same light. This difference of the shading models is not corrected.

### Shared scene facts

- `render_scene(execution)` returns a cached `RenderScene`. It is read again only after a reset, a restore or a moved static object.
- `display_shapes(execution)` lists the shapes to draw. A robot link without visual geometry shows its collision geometry.
- `display_mesh(meshes, shape)` returns `(vertices, indices, normals, source)` for rendering only. If the file has no normals, edges sharper than 30 degrees get split normals; normals of the author stay.
- Other helpers: `single_rigid_world`, `single_surface_world`, `vertical_fov`, `centered_pinhole_issue`, `tessellate(kind, scale, segments=32)` (closed, axis Z).

### RenderStream

`RenderStream(execution, session_id, *, workdir=None, cache=None, renderers=None, clock=time.perf_counter, encode=encode_jpeg, warm=True)`; one per worker, created on the owner thread.

| Call | Thread | Result |
|---|---|---|
| `set_view(connection_id, value)` | Transport | ACCEPTED (with the final options), RELEASED, BUSY (another connection holds the stream), REJECTED with a reason, or CLOSED |
| `release(connection_id)` | Transport | Gives the stream back |
| `frame(after, wait_s=0.5)` | Transport | `{status: READY, header, jpeg}` for a frame newer than `after`; else PREPARING, NO_FRAME, NO_STREAM or FAILED (`RENDER_FAILED`, `ENCODE_FAILED`) |
| `mark_dirty()`, `service()`, `close()` | Owner | Marks a new state; captures a frame if one is due; closes |

- **Schedule:** a frame is captured only if view or state changed. The next one follows after max(1/fps_cap, render time/0.30), so rendering takes at most about 30 % of the owner thread; the header then says `budget_limited=true`. Rendering never changes dt or skips steps, but it can slow down the simulation. Only the newest frame is kept.
- **Preparation:** while a renderer starts, `frame()` returns `{status: PREPARING, renderer, stage, completed, total, elapsed_s}`. Physics waits during this time.
- **Capabilities:** `stream_capability(execution)` gives `renderers[{id, supported, reason, anti_aliasing, options}]`, `max_streams`, `max_side`, `max_pixels`, `quality`, `fps_cap` and `view_rate`. `renderer_reasons(execution)` returns `{id: reason or None}`. Without Pillow the reason is `JPEG_ENCODER_UNAVAILABLE`.
- Worker commands `view` and `frame` need no lease and are not part of the control history.

## Python entry index

```python
# world/render/cameras.py / world/render/observation.py (ars.world.render)
xform_from_matrix(m); look_at_matrix(eye, target, up=(0., 0., 1.))
BoundCamera; pose_matrix(position, quaternion); bind_camera_rig(execution, rig, *, cache=None, display=False); resolve_camera_poses(bound, state)
camera_poses_from_bodies(bound, bodies); CameraPoseResolver().resolve(execution, bodies)
capture_many(execution, context, rig_value, sequence)
# render/newton_warp/tiled.py / render/newton_warp/stream.py / render/registry.py / render/stream.py
NewtonTiledRenderer(model, description=None, fields=None, extra=None, textures=()); .refit(state, effects=())
.update(state, width, height, calibration, optical, *, depth=True, cache=False, supersample_2x=False, shape_indices=None, lens=None)
.render(..., segment=False); .close()
NewtonStreamRenderer(model, description=None, fields=None, effects=tuple, profile=None, textures=()); .render(state, views, outputs)
.capture(state, view)  # single view
.finish(job) -> list[Frame]; .close()
render_many(model, state, cameras, description=None, *, supersample_2x=False)
RendererOption(name, kind, default, minimum=None, maximum=None); .check(value); .to_dict()
RendererSpec(id, availability, create, capabilities=Capabilities(), options=()); .view_issue(view); .resolve_options(given); RENDERERS
renderer_reasons(execution, renderers=None); stream_capability(execution, renderers=None)  # None = registry.RENDERERS; encode_jpeg(rgb, quality)
RenderStream(execution, session_id, *, workdir=None, cache=None, renderers=None, clock=time.perf_counter, encode=encode_jpeg, warm=True)
# render/scene.py / render/nyx/renderer.py
DISPLAY_TYPES; DisplayShape; scene_key(execution); render_scene(execution); display_shapes(execution); single_rigid_world(execution)
vertical_fov(height, fy); centered_pinhole_issue(view, *, focal_tolerance=.01, centre_tolerance_px=.5); tessellate(kind, scale, segments=32)
mesh_material(meshes, shape, png=None); cached_png(root, image); has_mesh_uvs(meshes, shape); display_mesh(meshes, shape)
NyxStreamRenderer(execution, workdir, *, id, mode, anti_aliasing, appearance=None); .render(state, views, outputs)
.capture(state, view)  # single view
.finish(job) -> list[Frame]; .close()
# render/poses.py
quat_wxyz(xyzw); optical_to_back(optical); usd_camera_matrix(world_from_optical); FORMATS
shape_world_poses(shape_ids, shape_body, shape_local, body_q, out, fmt)
nyx_material(nps, material, *, mode, exposure_ev=0.)
RenderStream.set_view(connection_id, value); .release(connection_id); .frame(after, wait_s=0.5); .mark_dirty(); .service(); .close()
```

# ars.world.render

Rendering of the viewport and of camera observations: renderers selected by id, one viewport stream per worker, camera math and mounts, RGB-D observations, and scene facts shared by all renderers. Rendering only reads the physics state.

## Scope

- World layer. It reads the Execution of `world.physics`. Scene facts (`ars.render-scene.v1`) come from `world.physics.core.render_export`; the formats for look and optics are in [contracts/render](../../base/contracts/render/README.md).
- Signatures, renderer contract and stream scheduling are in [INTERFACES](INTERFACES.md). Worker commands and the editor protocol are in [runtime](../../app/runtime/INTERFACES.md).
- These renderers draw one world. Camera observations for RL with many worlds use `newton_warp.batched`.

## Render backends and how to select them

| id | Renderer | Conditions and limits |
|---|---|---|
| `newton_warp` | Newton Warp ray casting with one fixed light; color and depth; optional 2x2 supersampling | Default for camera observations. Runs on CPU and CUDA. No transparency: scenes with clear effect surfaces are refused |
| `nyx_fast` | Nyx path tracer, 16 samples per pixel, denoised | Needs CUDA, gs-nyx and torch |
| `nyx_reference` | Nyx reference path tracer, 64 samples per pixel, denoised | As above |
| `ovrtx_fast` | NVIDIA OVRTX real-time path tracer with DLSS denoising | Needs CUDA and the optional OVRTX sidecar environment. No texture updates: scenes with stains, polish or liquid surface layers are refused. Not deterministic |
| `ovrtx_reference` | OVRTX offline path tracer with OptiX denoising | As above |

- **Viewport:** the `renderer` of each view (renderer menu in the editor). If a renderer cannot be used, a fixed reason code says why, for example `NYX_UNAVAILABLE`, `CUDA_REQUIRED` or `MULTI_WORLD_UNSUPPORTED`.
- **Camera observations:** scene field `camera_renderer`, or `ars eval --camera-renderer` for one run. If the renderer cannot draw a changing texture of the scene, another one is used and noted in `renderer_choice`.
- **Videos and pictures** use `renderer: auto`, light checks use `check`. ARS takes OVRTX if it is installed and has enough GPU memory, else Nyx. It also falls back to Nyx if OVRTX cannot draw the scene or cannot start. A renderer that you name is never replaced. On the CPU, `auto` is `newton_warp`, the only renderer that works there; `check` needs CUDA.
- **First start of OVRTX:** with an empty shader cache the first picture compiles the ray tracing pipelines, one per thread at a time, which takes about 16 GB of RAM. When less than 24 GB is free (cgroup limits count), ARS uses 4 threads: about 10 GB and twice the time, and one log line says so. This works with OVRTX 0.6; other versions start as they are.
- Options per renderer (`spp`, `denoise`, `supersample_2x`, `transmission` and so on) are `RendererOption` entries in [registry.py](registry.py).

| Environment variable | Effect |
|---|---|
| `ARS_RENDER_OVRTX` | Unset: use OVRTX if it can be imported; `0` off; `1` always register it |
| `ARS_OVRTX_SIDECAR` | Site-packages (or root) of the OVRTX sidecar environment; default `envs/ovrtx-exp` beside `envs/main`; `none` turns it off |
| `ARS_RENDERER_PREFERENCE` | `auto` (default), `ovrtx` or `nyx`; per run with `ars pipeline run --renderer-preference` |
| `ARS_OVRTX_MIN_VRAM_GB` | Smallest GPU memory for OVRTX (default 6) |
| `ARS_OVRTX_CACHE_ROOT` | Shared OVRTX shader cache; default `ovrtx-cache` beside `ARS_KERNEL_CACHE_ROOT`, else in `ARS_ARTIFACT_ROOT`. Fill it with `ars dev prewarm --ovrtx` (about 0.5 GB per process slot) |
| `ARS_OVRTX_CACHE_SEED` | Read-only cache to copy new slots from |
| `ARS_RENDER_OVRTX_GLASS` | Glass in OVRTX: `openpbr` (default, refraction), `omniglass` or `preview` |
| `ARS_PARTICLE_SPLATS` | `1` draws all particles as separate balls |
| `ARS_RENDER_APPEARANCE` | Applies an appearance profile over the scene |
| `ARS_RENDER_WARMUP` | Imports renderers in the background when a worker starts (on by default) |
| `ARS_RENDER_MESH_CACHE` | Cache of exported Nyx meshes (on by default) |

## Backend contract

A renderer is created on the owner thread of the worker, one per stream.

| Method | Thread | Rule |
|---|---|---|
| `render(state, views, outputs)` | Owner, inside `Execution.read_state()` | Copies what it needs and returns a job; keeps no reference to the state |
| `set_object_states(states)` | Owner | Receives object states for scenes with a `look` |
| `finish(job)` | Encoder | Returns a list of frame dicts. A renderer that launches kernels on the physics device must finish them in `render` |
| `close()` | Owner | Frees device resources; an earlier job may still be in `finish` |

To add a renderer, add one `RendererSpec` in `registry.py`: availability rule, optional rule per view, factory, and optional warm-up.

## Modules

| Module | Content |
|---|---|
| `registry`, `stream` | Renderer table and choice; viewport stream of a worker |
| `scene`, `poses` | Scene facts for all renderers; camera and shape poses |
| `cameras`, `fisheye` | Pinhole math and mounts; fisheye views built from up to five pinhole views (color only) |
| `capture`, `contract`, `observation` | Pinhole capture; RGB-D capture of all cameras at one state |
| `stains` | Stains and polish on surfaces |
| `deformables` | Dynamic geometry of particles, cloth and soft bodies; textures that effects redraw |
| `physics_view` | View of the collision geometry |
| `sensor.depth` | Measurement model of stereo and time-of-flight cameras (`depth_model: "sensor"` in a camera row; 0 means invalid) |
| `sensor.lidar`, `newton_warp.lidar` | LiDAR scan patterns and measurement model; `NewtonLidar` scans one LiDAR per world on the GPU. Example: [lidar-demo](../../../../examples/sensing-render/lidar-demo/README.md) |
| `geometry_check` | Compares visual and collision geometry of each body |
| `newton_warp/`, `nyx/`, `ovrtx/` | The renderers |
| `stage/` | Default stage and checker texture |

## Particle surfaces

The physical phase of a material sets how its particles are drawn (`PARTICLE_RENDER_STYLES` in `ars.base.contracts.render.scene`):

| Phase | Drawn as |
|---|---|
| `liquid` | Continuous surface, refracting (water) or opaque (milk) |
| `plastic`, `paste` | Continuous matte surface in the material color |
| `granular` | Separate grains |

`newton_warp` draws active particles as balls. OVRTX uses volume refraction for clear liquids, Nyx [screen-space transmission](#nyx-transmission).

## Nyx indirect lighting

In gs-nyx 0.1.12 the fast integrator caps each exposure-scaled indirect RGB contribution at 64 per channel. A bright emitter can illuminate nearby surfaces less than in the reference tracer. The ceiling is in integrator units and has no public setting. Use the reference tracer to evaluate bright-emitter lighting.

## Nyx transmission

Both Nyx modes accept the boolean view option `transmission` (default true, shared by a camera batch).
Set it to false for checks or training to keep the opaque tint and skip transmission BVHs and background draws.
In a look, use e.g. `{"shapes":"*/glass/*_11","transmission":1,"ior":1.48,"roughness":0.045,"attenuation_color":[0.83,0.96,0.99],"attenuation_distance":0.045}`.
Liquid surfaces supply their own defaults. Use closed meshes for measurable thickness.

Warp compares the primary ray against opaque triangles, pairs up to eight transparent segments in depth order
and sums screen offsets through each medium as if surrounded by air. The closest Nyx surface supplies gloss.
Absorption uses path length in metres. Roughness spreads the sample. One internal reflection is traced.
Cloth, films and open triangle sheets use straight-through thin-wall transmission. An explicitly declared
optical thickness on a sheet defaults to full transmission; an explicit transmission weight of zero keeps it
opaque. Physical shell thickness continues to control contact. Nyx blends sheet-present and sheet-hidden
captures using two-interface Fresnel weights. Receiver shadows use an approximate normal-incidence weight.
OVRTX exports the thin-wall material directly. Closed volumes retain their volume refraction.
Silhouettes can leak, off-screen samples clamp to the film edge and hidden surfaces cannot supply reflections.
Frustum bounds gate BVH creation. A fixed camera reuses the background until opaque geometry or looks change.
Rigid BVHs stay in local space. Moving vertices refit the tree unless connectivity changes.

# ars.base.contracts.render

Plain data contracts of the render side: cameras, appearance and materials, the render scene, viewport streaming and image content checks. They do not depend on a renderer and do not import Newton or Warp. world.render and its backends (newton_warp, Nyx, OVRTX) use them.

| Module | Content |
|---|---|
| [camera.py](camera.py) | Pinhole and fisheye cameras, camera rig `ars.camera-rig.v1` (`CameraMount`, `Camera`, `SensorCamera`, `CameraRig`, `load_camera_rig`, `camera_names`) |
| [camera_estimates.py](camera_estimates.py) | The only reader of per-frame camera estimates of a source video. Frame identities (sha256, t_s) come from the frames in `evidence/video.json` |
| [lens.py](lens.py) | Fisheye lens model (OpenCV fisheye / Kannala-Brandt) `{k, fov_deg}` |
| [optical.py](optical.py) | Optical conventions (OpenCV axes, pixel centers, miss values of depth and segmentation), renderer `Capabilities`, `ray_traced(renderer_id)` |
| [scene.py](scene.py) | The static scene that all renderers draw, `ars.render-scene.v1` |
| [stream.py](stream.py) | Viewport streaming: browser view, worker frame request and binary frame |
| [appearance.py](appearance.py) | Appearance settings `ars.render-appearance.v2`: lights, environment map, tone mapping, material rules |
| [look.py](look.py) | Look file of one object, `scene-recon.look.v2` |
| [source_material.py](source_material.py) | Reads appearance fields from MJCF materials and single-material OBJ/MTL |
| [mjcf_texture.py](mjcf_texture.py) | Maps MJCF textures the way the MuJoCo renderer does |
| [image_content.py](image_content.py) | Whether an image has content (black, flat or one color); used by VIS-09/10 and camera probes |
| [gpu_slots.py](gpu_slots.py) | Number of parallel GPU child processes of one process (default 2) |

## Cameras

The v2 command `observe_cameras` takes exactly `{"rig": <ars.camera-rig.v1>}`. `CameraRig.from_dict` checks all fields, types, unique ids, the pixel budget and unit xyzw quaternions. The intrinsics fx, fy, cx and cy are required. `load_camera_rig(path)` reads a JSON file. The worker returns RGB-D of one frame. Mounts (world, robot_site, sensor), outputs and errors are in the [camera guide](../../../../../docs/specs/multicamera-rgbd.md).

`SceneConfig.camera_rig` is optional. `camera_renderer` defaults to `newton_warp`; any renderer id of the environment works, such as `nyx_fast` or `nyx_reference`. Without a rig, no view is created. The v2 command `observe_designated_cameras` takes exactly `{"cameras":["fixed","wrist"]}` and no camera parameters. Undeclared names are refused. The runtime picks a backend that can draw the scene; the missing field of an image lists elements that are not drawn. The number of cameras is limited only by the pixel budget `MAX_PIXELS`.

`world_frame.tcp_pose_in_base(world_from_base, world_from_tcp)` returns `base_from_tcp`. All poses are `(x,y,z,qx,qy,qz,qw)` in meters. The student gets this pose as `proprio` and never a world pose. The read-only commands `robot_fk{instance,tcp,q}` and `robot_ik{instance,tcp,target_pose_in_base,seed}` use the IK backend of the robot, do not advance the physics and return nothing about objects; seed may be null.

## Viewport render streaming

`STREAM_LIMITS`: 1 stream per worker, sides up to 2048, up to 4,194,304 pixels, quality 50-95, fps_cap 5-60, at most 0.30 of the owner's time, frame long poll 0.5 s, 30 view messages per second and connection.

- `validate_view(value)` (`ars.render-view.v1`): with `enabled=true` the fields are exactly schema, enabled, seq, renderer, width, height, intrinsics{fx,fy,cx,cy}, world_from_optical, quality and fps_cap, plus optional `options` (at most 16 bools or numbers, declared by the renderer). seq must rise on each connection. world_from_optical is a row-major 4x4 rigid transform with axes right, down, forward. With `enabled=false` only schema, enabled and seq are allowed; this releases the stream.
- `validate_frame_request(value)`: the worker `frame` payload is exactly `{after}`.
- `encode_frame(header, jpeg)` / `decode_frame(raw)` (`ars.render-frame.v1`): `ARSF`, u32 little-endian header length, UTF-8 JSON header (at most 4096 bytes), JPEG. Header fields: schema, session_id, renderer, frame_seq, view_seq, generation, step, time_s, config_sha256, width, height, render_ms, encode_ms, budget_limited.

## Render scene

- `RenderShape`: index, type, body, local_pose (xyzw), scale, color, visual, source_visual, display_fallback, collision, label, material, srgb. `srgb=true` means that `color` is an MJCF rgba (a display color); linear renderers read it with `linear_color(shape)`. Shapes that the default MuJoCo view hides (geom groups 3-5, alpha 0) have `visual=false`.
- `RenderScene`: `shapes`, `meshes` (shape index to mesh source, read-only), `body_labels`, `world_count`, `device`, `key`, `schema`, `visual_shapes()`.

The `render_export` of the physics creates it, and `render.scene.render_scene` caches it by `(generation, environment_version)`. It holds no moving poses. Stain masks are not part of it either: `world.render.stains` bakes them into textures. Nyx and newton_warp follow the mask in every frame. OVRTX cannot update textures, so `auto` uses Nyx for such scenes.

## Final view and physics view

The two views must agree: nothing invisible in the final view may collide, and nothing visible may let objects pass through.

- `final` (default): the chosen renderer with look files or the default stage; geom groups 3-5 are hidden.
- `physics` (`world.render.physics_view.PhysicsView`): clear rather than beautiful, no ray tracing. Colliders are colored by object. Shapes without collision are pale ghosts. Two mismatches stand out: `INVISIBLE` magenta (collides but is not visible) and `PASSES` yellow (visible but has no collider). A legend is in the top left corner.
- `world.render.geometry_check.roles(scene)` compares bounding boxes in the object frame. `check(...)` (`ars.geometry-consistency.v1`) reports `invisible_colliders`, `pass_through_shapes`, `box_iou`, `volume_ratio` and `silhouette_iou` per camera for each object. Values below `LIMITS` give `warnings`; they do not stop a seal.
- Use `ars video <recording> --view physics --check-geometry` (add `--no-video --still <t>` for a still), `render_recording(..., view='physics', check_geometry=True)`, or `view` and `check_geometry` of the agent tool `ars_recording_render`.

A picture that shows only the empty floor of the default stage counts as flat (`image_content.stats(image, stage=mask)`).

## Render appearance

`ars.render-appearance.v2` describes appearance only; it is not part of the physics configuration or fingerprint. All renderers of a scene (viewport, cameras, recordings) use one effective appearance. `compose_appearance` combines the default stage [default.json](../../../world/render/stage/default.json) (key light 8 lux, fill light 2 lux, Neutral, gray checkered `ground` with 0.5 m squares), the [scene lights](#scene-lights), the look files and an optional JSON file named by `ARS_RENDER_APPEARANCE`. Nyx and OVRTX use materials and lights; `newton_warp` ignores them.

- **Top level:**
  - `environment{hdr, multiplier=1, rotation_deg=0}`
  - `view{tone_mapper, exposure_ev=0}`: tone_mapper is Neutral (default, keeps material colors), Reinhard, ACES_1_3 (more saturated, whiter highlights) or Off.
  - `key_light` (default true): the renderer's own directional light.
  - `lights`, any number; each light adds render time and noise:
    - `spot{position, direction, inner_deg, outer_deg, range, color, intensity_cd}`: angles are half angles from the axis.
    - `point{position, range, color, intensity_cd}`
    - `directional{direction, color, intensity_lux, angular_diameter_deg=0}`: the angular size softens shadows in OVRTX; Nyx ignores it with a warning.
    - `area{position, size, size_y=size, shape=rectangle|ellipse, quaternion, color, intensity_lm, camera_visible=true}`: one-sided, in the local XY plane, shines along local -Z (down by default). Luminance is intensity_lm / (pi x area) nit. With `camera_visible=false` it is an invisible light, for example a window. newton_warp ignores it.
  - `materials`: a list of rules `{shapes, material fields...}`.
  - Unknown fields, values out of range and missing files raise ValueError.
- **World and environment map** ([world_frame.py](../world_frame.py)): right-handed, Z up, meters. `environment.hdr` is a lat-long image; row 0 is the zenith. As in Blender, the image center faces +X and u falls counterclockwise seen from above (+Y at u=0.25, -Y at u=0.75). `rotation_deg` is the Z rotation of the Blender Mapping node: 90 moves the image center from +X to -Y. `env_uv` and `env_direction` define the mapping. Quaternions are xyzw everywhere; `WXYZ_FROM_XYZW` reorders them for renderers that need the scalar first. Camera poses are 4x4 optical-to-world matrices (columns right, down, forward).
- **Units:** angles in degrees, directional light in lux, spot and point light in cd. Emission in nit is emission_color x emission_strength x `LM_PER_W` (683); emission_strength is the same as Blender's Emission Strength. `exposure_ev` is an offset from the ARS reference exposure EV100 = log2(1.2); +1 is twice as bright. At offset 0, display white is 1.44 nit.
- **Material fields** (glTF 2.0 and KHR names, linear RGB factors, defaults in `DEFAULTS`): `base_color`, `alpha=1`, `metallic=0`, `roughness=0.6`, `emission_color`, `emission_strength=0`, `alpha_mode=opaque|mask|blend`, `alpha_cutoff=0.5`, `double_sided=false`, `normal_scale=1`, `occlusion_strength=1`, `transmission=0`, `ior=1.5`, `thickness`, `attenuation_color`, `attenuation_distance`, `clearcoat`, `clearcoat_roughness`, `sheen_color`, `sheen_roughness`, `specular`, `specular_color`, `anisotropy`, `anisotropy_rotation_deg`, `ir_albedo` (reflectance in near infrared, for depth sensors only), `extensions` (JSON up to 64 KiB, stored only).
- **Transparent meshes** (`transmission>0`): use a closed mesh with outward faces and normals that respect edges; normals averaged across right angles make glass look like chrome or black. Give `thickness>0` (m) for solid glass and `thickness=0` for a thin shell.
- **Texture slots** with fixed color spaces: `base_color_texture` and `emission_texture` are sRGB; `orm_texture` (R occlusion, G roughness, B metalness), `occlusion_texture` and `normal_texture` (tangent space, +Y) are linear. A texture is multiplied by its factor. A slot is `{path, projection='mesh', texcoord=0, transform?}` (mesh UVs) or `{path, projection=planar_xy|planar_xz|planar_yz, size, offset}`. All slots of a material use the same mapping.
- **Rules:** `shapes` are globs on Newton shape labels (`<instance>/<model>/worldbody/<body path>/<geom>`, `ground`). The first match wins (`material_for`). A wildcard in the instance name can hit other instances and gives a warning: `sink_*` also matches `sink_arm/wrist`, so write `sink_arm/*`. `effective_material` applies, in order, the defaults, the shape color, the texture of the mesh and the rule. A textured mesh without a rule shows its own texture. Relative paths start at the folder of the file.

| v2 field | glTF 2.0 / KHR | Blender Principled BSDF | Nyx |
|---|---|---|---|
| base_color, alpha, base_color_texture | baseColorFactor, baseColorTexture | Base Color, Alpha | AlbedoColor/AlbedoTexture |
| metallic, roughness, orm_texture | metallic/roughnessFactor, metallicRoughnessTexture | Metallic, Roughness (Separate Color G/B) | Metalness, PerceptualRoughness, ArmTexture |
| occlusion_texture, occlusion_strength | occlusionTexture | not used for shading | ignored with a notice |
| normal_texture, normal_scale | normalTexture(.scale) | Normal Map node Strength | NormalTexture; notice if scale is not 1 |
| emission_color/strength, emission_texture | emissiveFactor, KHR_materials_emissive_strength, emissiveTexture | Emission Color/Strength | Emission (nit) |
| alpha_mode, alpha_cutoff | alphaMode, alphaCutoff | clip: Alpha > cutoff; blend: Alpha | mask: Clipping+CutOff (Fast only); blend is drawn opaque with a notice |
| double_sided | doubleSided | Backface Culling off | Sidedness Double |
| transmission, ior, thickness, attenuation_* | KHR_materials_transmission/ior/volume | Transmission Weight, IOR | screen-space transmission by geometric thickness; opaque with render option transmission=false |
| clearcoat(_roughness), sheen_*, specular(_color) | KHR_materials_clearcoat/sheen/specular | Coat, Sheen, Specular IOR Level (x0.5)/Tint | ignored with a notice |
| anisotropy, anisotropy_rotation_deg | KHR_materials_anisotropy | Anisotropic, Anisotropic Rotation | Anisotropy, rotation in steps of 90 degrees |

### Scene lights

`lighting` in scene.json (optional, rendering only) holds `environment`, `key_light`, `lights` and `view` with the meaning above; each may be omitted. `environment.hdr` is relative to the scene file or `${ARS_CATALOGUE_ROOT}/...`. Shared environment maps are in [content/environments](../../../../../content/environments/README.md). The agent sets it with `ars_scene_set_lighting`; `null` restores the default stage.

The environment map is also the visible background in Nyx and OVRTX. `multiplier` scales light and background together. `newton_warp` does not draw it. Use the map only for what is far away (sky, view from a window, horizon); walls, floor and furniture near the robot must be real objects ([look reference](../../../agent_workflows_verified/refs/look.md#scene-lighting-and-environments)).

`compose_appearance(stage, lighting, looks, profile, profile_lighting)`:
- Lights: the four fields of the default stage, replaced field by field by the scene and then by the selected file.
- Materials, first match wins: rules of the selected file, look rules (`look.scene_rules`), rules of the default stage.

Lighting is not part of the physical identity of a scene. A change of light does not invalidate a trial.

### MJCF textures

`source_material.py` reads appearance fields from MJCF materials and single-material OBJ/MTL files. `mjcf_texture.py` is the only mapping of their textures; robots and objects use it in every renderer. It follows the MuJoCo renderer:
- Color: the geom rgba, unless it is the default 0.5 0.5 0.5 1; then the material rgba. The texture is multiplied by it.
- 2D file textures use MuJoCo's built-in UVs on plane, box, sphere, ellipsoid, capsule, cylinder and hfield, times texrepeat (with texuniform also times the geom size). On a mesh with UVs they use those UVs with texrepeat as scale.
- Cube, skybox and procedural textures, and textures on meshes without UVs, show the mean color of the texture. Other layers of this kind are not drawn.
- A look texture replaces the MJCF texture. A look with only `base_color` is multiplied by it.

### Look files (look v2)

`scene-recon.look.v2` ([look.py](look.py)): one `evidence/look/<object>.json` per object, `{schema, object, materials{name: {source, note?, material fields...}}, assign[{geoms, material}], note?}`. object is the file stem. `source` says where the values come from and is required. Every material must be assigned. Texture paths are POSIX paths inside the scene root (.png, .jpg, .jpeg). In `assign`, the first matching geom glob wins.

- `normalize_look` validates a look; `appearance_rules(look, label_prefix, scene_root)` turns it into material rules; `read_scene_looks(scene_root, objects)` reads the looks of a scene and skips invalid files, which VIS-04 reports; `scene_rules(looks, labels)` makes render rules for shape labels.
- The asset importer ([assets](../../../world/assets/INTERFACES.md#gltf-and-mesh-import)) and the agent write looks. To change appearance, edit the look and textures, not the MJCF or mesh.

## Interface

```text
# camera.py
CameraMount.from_dict/to_dict; Camera.from_dict/to_dict/calibration(); CameraRig.from_dict(value, models=None)/to_dict()/sha256()
Camera.view(width=None, height=None)  # fields of a render view: size, intrinsics, lens for fisheye
load_camera_rig(path); camera_names(value); recorded_camera_id(name)
# lens.py (fisheye: OpenCV fisheye / Kannala-Brandt)
MAX_FOV_DEG; radius(angle, k); slope(angle, k); fisheye(value)  # validates {k, fov_deg}
pixel(view, point) -> (u, v) | None  # for many points see world.render.fisheye.projection
# stream.py
VIEW_SCHEMA; FRAME_SCHEMA; FRAME_MAGIC; STREAM_LIMITS; renderer_id(value)
validate_view(value); validate_frame_request(value); encode_frame(header, jpeg); decode_frame(raw)
# appearance.py
APPEARANCE_SCHEMA; APPEARANCE_ENV; TEXTURE_SLOTS; DEFAULTS; LM_PER_W
validate_appearance(value, base='.'); validate_lighting(value, base='.'); load_appearance(path); material_for(profile, label)
compose_appearance(stage, *, lighting, looks, profile, profile_lighting)
effective_material(rule, shape_color, mesh=None); material_fields(value, resolve, where, *, required=frozenset(), extra=frozenset()); uv_transform(transform)
# look.py
LOOK_SCHEMA; LOOK_DIR; TEXTURE_SUFFIXES; scene_path(path, where, scene_root=None)
normalize_look(raw, stem, where=None, scene_root=None); texture_paths(raw); appearance_rules(look, label_prefix, scene_root)
model_asset_paths(names, read); look_texture_paths(names, read); render_only_paths(names, read, scene=None)
# mjcf_texture.py
PRIMITIVES; MESHES; DEFAULT_RGBA; rgba(geom_rgba, material_rgba); unsupported(texture, kind, mesh_uvs=False)
repeat(texture, kind, size); material(record, kind, mesh_uvs); fallback(record); uvs(texture, kind, size, triangles); mean_color(path); fallback_color(texture, color)
# source_material.py
ROLES; MTL_MAPS; render_record(material, textures, obj, geom_rgba, size, package, cache); source_material(material, textures, obj, geom_rgba, package, cache)
```

Tests: [`tests/unit/test_camera.py`](../../../../../tests/unit/test_camera.py), [`tests/unit/test_fisheye.py`](../../../../../tests/unit/test_fisheye.py)

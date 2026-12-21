---
name: look
description: Look files, textures, lighting to match the video, and renders.
mode: on_demand
readers: [build, worker, builder, finisher]
stage: build
order: 120
---
# Look files, lighting, and renders

## Look files and textures
<!-- need: contract: look v2 schema, merge rules, and texture projection constraints | evidence: recon_common/docs/render/LOOKS.md, VIS-04, VIS-05 -->
`evidence/look/<object>.json` overrides render materials without changing MJCF physics (safe after a trial). Merge per geom: MJCF/OBJ -> first matching assign glob on local geom name (specific before "*"). Every entry must hit a shown geom and every material must be assigned (VIS-04).

```json
{"schema":"scene-recon.look.v2","object":"cabinet","materials":{"oak":{"base_color":[0.45,0.3,0.18],"roughness":0.5,"source":"frame 40 patch","base_color_texture":{"path":"evidence/look/tex/oak.png","projection":"planar_yz","size":[0.6,0.5]}},"steel":{"base_color":[0.56,0.57,0.58],"metallic":1,"roughness":0.2,"source":"prior: steel"}},"assign":[{"geoms":"handle_*","material":"steel"},{"geoms":"*","material":"oak"}]}
```

- Slots share one mapping: base_color_texture (sRGB x linear base_color), emission_texture (sRGB), orm_texture (linear: R AO, G roughness, B metallic), normal_texture (linear OpenGL +Y; flip DirectX green). ir_albedo (0-1) is depth-sensor only.
- Mapping: "mesh" (needs OBJ UVs; optional transform) or "planar_xy"|"planar_xz"|"planar_yz" with size: [u_m, v_m] (full face metres, default offset: [0.5, 0.5]). Look base_color is linear, MJCF rgba is sRGB (photo pixel / 255). Pick colours against a white in the same frame: `"$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.rec video colour <frame.png> --white x0,y0,x1,y1 --region <name>=x0,y0,x1,y1` gives albedo (0.78 x object / white, linear) and an exposure_ev; else srgb_to_linear (scene_tools.lib) of a median. Check with "$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.render check. Edit imported GLB materials only in their look file.
- When the texture already carries the colour, start with white base_color (a dark one darkens it twice; render check prints the product) and compare a ray-traced still to the source before adding a tint.

## Materials and Blender models
<!-- need: failure: flat synthetic colours and missing PBR maps degrade student renders | evidence: guides/look.md:24-33, reference/look.md:10-53 -->
Write each object's look file with ars_scene_set_look (textures via files) during its build round. Keep metallic 0 or 1 (non-metal base_color 0.02-0.9), vary roughness on handled parts via orm_texture G, and texture large walls/floors instead of flat colour. The default implicit ground is a grey checker placeholder; match the video's floor by calling ars_scene_set_look on ground (planar_xy, render-only) or by building a floor object.
- Typical metallic / roughness: polished metal 1 / 0.1-0.25 (needs HDRI); brushed 1 / 0.3-0.5; glossy plastic/ceramic 0 / 0.1-0.4; matte plastic/wall 0 / 0.6-0.9; wood 0 / 0.4-0.8 (+ grain normal); fabric/rubber 0 / 0.8-1.0 (+ weave normal). Emission: emission_color + emission_strength (W, x683 nit; 0.002-0.005 at exposure 0).
- Blender GLB: `"$ARS_PYTHON" -m ars.world.assets.build.blender <script.py> <dir>` (Blender 4.5 LTS, metres, Z-up, absolute image paths, export GLB to path after --). Smart-unwrap UVs, smooth-shade curves, Principled BSDF, bake procedural maps to images, then ars_asset_check and ars_scene_add_object `{"kind":"import","dir":"<dir>"}`.

## Scene lighting and environments
<!-- need: contract: lighting schema and environment-map rules for ray-traced renders | evidence: reference/look.md:54-83, guides/look.md:27-28 -->
Match the video's light: sources, direction, colour temperature, brightness, and shadows. The default (8 lux key + 2 lux fill; null restores it) is only a placeholder. Set lighting with ars_scene_set_lighting (render-only: edits after a trial keep it valid).
Start from ## Appearance in video-analysis.md. <!-- human_video -->
1. Estimate from frames: shadow direction gives the key light's direction, shadow softness its size (sharp: sun or small lamp; soft: window or area light); highlights and visible lamps or windows place the sources; a known-white surface gives the colour temperature; frame brightness and contrast set key and fill levels. Daylight, a window, or sky calls for an HDRI; an indoor room needs an indoor HDRI too (multiplier 0.3-0.5).
   Brightness: at exposure_ev 0, white under 4.5 lux shows as display white (1.44 nit); set exposure for the room and match a diffuse surface in the video.
2. Set lights and HDRI, render ray-traced stills from cameras matching video frames (below), compare side by side (compare_frames), adjust, and repeat; fix material differences in each object's look file. Log each round under `## Appearance <n>`: what you compared, changed, and what still differs.

```json
{"lighting":{"key_light":false,"lights":[{"type":"directional","direction":[-0.4,0.8,-1.2],"color":[1,0.96,0.9],"intensity_lux":2},{"type":"point","position":[0.3,0,2.2],"range":10,"color":[1,0.9,0.8],"intensity_cd":8}],"environment":{"hdr":"${ARS_CATALOGUE_ROOT}/content/environments/small_empty_room_1_2k.hdr","multiplier":0.4,"rotation_deg":-120},"view":{"tone_mapper":"Neutral","exposure_ev":0}}}
```

- Types: directional (direction, intensity_lux; blocked by walls/ceiling), point (position, range, intensity_cd), spot (+ direction, inner_deg, outer_deg), area (position, size, optional size_y/shape/quaternion, intensity_lm; size the panel to the physical diffuser).
- For a practical lamp, give the visible bulb or shade a mild emissive look. Put a separate point or spot in clear air on the emitting side, or use a panel sized to the diffuser. A household bulb is roughly 250–1500 lm (20–120 cd if isotropic, flux divided by 4π). Beam angle concentrates a spot. Use the fixture and camera exposure to choose output.
- In an `ars_recording_render` still with `renderer="nyx_fast"`, read `lighting_diagnostic` at the reported sample. Each channel is compared with the stock 0.1.12 indirect range after exposure. Point/spot estimates assume a white face-on receiver at the nearest sampled hit (full-intensity core for spots). Visible panels and meshes use emitted luminance. Hidden panels use their analytic spot array. An absent hit means the rays missed. For `embedded` or `close` (under 1 cm), inspect the named geometry. Move analytic lights clear of the fixture. An emissive surface can intentionally touch its mount. For `over_range`, increase clearance, lower candela or emission, or spread the flux over a larger diffuser. Lower EV when the whole room is too bright. Several sources and indirect paths can add together. Re-render the same view and compare shadow, shade colour and nearby detail against the video.
- directional.angular_diameter_deg (0, <180): soft sun. area.camera_visible (true): false hides the panel. Not every renderer draws them (renderer limits below).
- tone_mapper: Neutral (default) keeps material colours; ACES_1_3 adds saturation and bleaches highlights; Reinhard is flatter.
- Pick from the 11 CC0 HDRIs in content/environments/index.json. Entries give peak_azimuth_deg/peak_elevation_deg (brightest region at rotation_deg 0) and luminance mean/p99/max. Azimuth: about world +Z from +X, counter-clockwise from above; to turn the peak to azimuth A, rotation_deg = peak_azimuth_deg - A. The HDR is part of the visible background: it shows wherever rays miss geometry (sky, views through windows) and adds light and reflections, but never replaces walls, floor, or furniture. Tune exposure_ev only after lights match.

## Comparison stills, limits, and final video
<!-- need: contract: VIS-10 still format, renderer limits, and seal-stage VIS-09 boundary | evidence: recon_common/docs/render/FINAL.md, reference/look.md:107-112 -->
- Judge lighting only in ray-traced `ars_recording_render` stills (renderer: "check", see your Renderer here line; summary ray_traced: true), never ars_view_render, newton_warp, or offline scene_tools.render shot, which use fixed lights. Check problems, luma/contrast rows and advice-only colour of source/compare rows (clip_pct; saturation_ratio render/source, > 1 too vivid; white_balance_shift, 1 = same).
- For VIS-10, render start-state stills from designated cameras matching >= 3 source frames with `compare_frames: [[N, "<camera>"], ...]` (each source frame beside that camera's still, shown and saved as `<out stem>-frame<N>-<camera>.jpg`; [N, "estimated"] uses frame N's estimated camera), and commit summaries, stills, pairs, and final_render.json via ars_scene_write_records under evidence/final/ (redo after look/light/camera/model/start-pose edits):

```json
{"schema":"ars.recon-final-render.v1","renders":["evidence/final/look.mp4.json"],"comparisons":[{"frame":12,"camera":"<id>","still":"evidence/final/<still>.png","side_by_side":"evidence/final/<pair>.png","appearance_difference":"<diff>"}]}
```

- Renderer limits (what each renderer ignores, and the scenes auto and check draw with Nyx): capability 6.4 (ars_capability_search). Save inspectable images under .agent/ on Windows (not tempfile.mkdtemp). Seal renders VIS-09 final video (<= 120 s time-lapse).

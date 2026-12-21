# Offline render backends (scene_tools.rendering)

Backends of `python -m ars.agent_workflows_verified.scene_tools.render`. The manual is
[offline-render.md](../../../../../docs/specs/offline-render.md); this page holds details that the agent does not need.

## Inspection lights

The offline NYX render and `export-blender` always use the same lights ([lights.py](./lights.py)) and ignore the `lighting` of the
scene: one sun (2 W/m², 35° from vertical, `rotation_euler_deg` [35, 0, 30]) and a uniform grey sky (radiance 0.3), Standard view,
exposure 0.

- An agent sets light only through the `lighting` of the scene (`ars_scene_set_lighting`), and only ARS renders use it.
- `evidence/render.json` sets engine, samples, resolution and camera. `lights`, `world`, `view` or `materials` in it is an error.
- A lamp in a scene shows its shade with weak emission and has a separate light source with clearance in front of the emitting
  side. `lighting_diagnostic` of a Nyx fast still reports the nearest lit surface, its exposed RGB and position warnings. See
  [lighting and environments](../../refs/look.md#scene-lighting-and-environments).

## Conversion to Nyx

Blender watts are radiant power, converted with 683 lm/W (the glTF convention). The camera gain is 1/683 (set through ISO, with
f/4 and 1/24 s fixed), so both programs give the same values. `NYX_GAIN_CAL` corrects the remaining difference; in open scenes the
image means agree with Cycles within 0.05 EV.

| Blender | Nyx |
|---|---|
| SUN of strength S | directional light, S × 683 lux, hard shadow |
| world colour × strength | constant environment map, × 683 nit |
| material emission colour × strength | emission, × 683 nit |
| Standard view | tone mapping off |

[nyx_material.py](./nyx_material.py) is a copy of the material adapter of the ARS runtime, so the offline engine and the ARS Nyx
viewport map materials in the same way.

## Differences between NYX and Blender

| Topic | Behaviour |
|---|---|
| Closed rooms | indirect light is darker in NYX: about −0.3 to −0.45 EV per pixel (median) in a white room |
| Emissive surfaces | both albedo and emission are passed to Nyx |
| Sides and normals | double-sided, one normal per face, as in the Blender export |
| Orthographic camera | not supported by NYX |
| Noise | NYX: 64 samples and a denoiser by default; the Cycles export uses the same sample count |
| Transparency | gs-nyx 0.1.9 has none. `alpha` < 1 and `alpha_mode: "mask"` are drawn opaque and a message is printed; Blender cuts at `alpha_cutoff` |

## Free views and section boxes (WORKBENCH only)

[section.py](./section.py) and `cast_section` of [raycast.py](./raycast.py) add orthographic and perspective views from any
direction, a world-aligned section box, an automatic scale bar, a side-by-side source frame and ground reachability. Use them through
`render.py shot --view ...`, `ars render-view` or the `section` argument of `ars_recording_render`; see
[views and section cuts](../../../../../docs/specs/offline-render.md#views-and-section-cuts).

- A ray that enters the box and first meets a back face is inside a solid; that part is drawn as a hatched cap (`hatch`). Thin
  slices are capped too.
- Output always goes to `.agent/renders/` of the rendered scene, or to a `.agent/*.png` that the tool call names.

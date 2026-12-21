# Render environments

Equirectangular HDR environment maps (Radiance .hdr, 2048x1024) shared by every scene. A scene uses one through its
`lighting.environment.hdr` (`ars_scene_set_lighting`; [scene lighting](../../src/ars/base/contracts/render/README.md#scene-lights)) as
`${ARS_CATALOGUE_ROOT}/content/environments/<file>`. The map lights the scene (image-based lighting) and gives metal
and gloss something to reflect. Pick the one whose setting and light character match the source video, then set
`multiplier` and `rotation_deg` (about world Z, base/contracts/world_frame.py) so its bright side lies where the video's
light comes from.

## Background use

Nyx (`nyx_fast`, `nyx_reference`) and OVRTX also draw the map wherever a camera ray hits nothing, so it is the scene's
visible background; one `multiplier` scales lighting and background together, and there is no switch, separate
background image or blur. `newton_warp` draws no map. Use it as background only for distant scenery (sky, the view
through a window or doorway, an outdoor horizon): walls, floor, furniture and anything near the robots are real
objects, because the map is infinitely far away (no parallax, no contact shadows). How to pick, turn and scale it:
[look reference](../../src/ars/agent_workflows_verified/refs/look.md#scene-lighting-and-environments).

## Maps

[index.json](index.json) lists each map: id, file, setting, description, light character, licence, source page, SHA256,
and light facts measured from the file by [hdri_facts.py](../../tools/assets/hdri_facts.py) (`--check` compares):
`peak_azimuth_deg` / `peak_elevation_deg` (brightest region above the horizon at `rotation_deg` 0; azimuth about world
+Z from +X, counter-clockwise from above, so `rotation_deg = peak_azimuth_deg - A` turns it toward azimuth A) and
luminance `mean` / `p99` (solid-angle weighted) / `max`.

| id | setting | light character |
|---|---|---|
| [lebombo](lebombo_2k.hdr) | indoor | indoor living room; warm interior lamps and window daylight, medium contrast |
| [blinds](blinds_2k.hdr) | indoor | indoor kitchen; warm window daylight through blinds, medium contrast |
| [small_empty_room_1](small_empty_room_1_2k.hdr) | indoor | indoor office/room; midday window daylight, soft, medium contrast |
| [photo_studio_london_hall](photo_studio_london_hall_2k.hdr) | indoor | indoor living room/apartment hall; soft midday daylight, low contrast |
| [small_workshop](small_workshop_2k.hdr) | indoor | indoor workshop; mixed natural + artificial light, low-medium contrast |
| [empty_warehouse_01](empty_warehouse_01_2k.hdr) | indoor | indoor industrial warehouse hall; fluorescent overhead light, medium contrast |
| [photo_studio_loft_hall](photo_studio_loft_hall_2k.hdr) | indoor | indoor bright loft/studio-like room; sunny window light, medium contrast |
| [monochrome_studio_02](monochrome_studio_02_2k.hdr) | studio | neutral photo studio; white cyclorama with softbox lamps, medium contrast |
| [kloofendal_overcast](kloofendal_overcast_2k.hdr) | outdoor | outdoor overcast sky over grass field; very soft diffuse daylight, low contrast |
| [qwantani_mid_morning](qwantani_mid_morning_2k.hdr) | outdoor | outdoor clear sky, sun visible; hard directional morning sun, high contrast |
| [courtyard](courtyard_2k.hdr) | outdoor | outdoor urban courtyard; clear sky, sunny, medium contrast |

## Licence

All maps come from [Poly Haven](https://polyhaven.com) (2K HDR downloads). Poly Haven publishes every asset under CC0 1.0
([licence page](https://polyhaven.com/license)); its API has no per-asset licence field, so the CC0-1.0 in index.json
comes from that site-wide policy. Files are byte-identical to the downloads (SHA256 in index.json).

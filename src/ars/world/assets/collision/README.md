# ars.world.assets.collision

Fits collision shapes to visual meshes: convex decomposition (CoACD) with a cache, a loop that refits until the collision surface is close enough, and mesh colliders for cavities such as cups and jugs.

| Module | Content | Used for |
|---|---|---|
| [convex](convex.py) | Welding, decimation, connected parts, CoACD, merging of pieces | Packing, cutting, `tools/assets/convex_decompose.py` |
| [convex_cache](convex_cache.py) | Cache by file hash and by geometry (independent of translation, uniform scale and vertex order) | Packing |
| [fidelity](fidelity.py), [fidelity_geom](fidelity_geom.py), [fidelity_refine](fidelity_refine.py) | Refit loop, deviation measurement, opening probes, refinement | `collision: "coacd"` |
| [cavity_sdf](cavity_sdf.py) | Finds cavities and openings with a signed distance field | `detect_cavity_openings` |
| [vessel](vessel.py) | Watertight mesh colliders for cavities | `build_cavity_collider`, `pouring_vessel_collider` |

Overview is in [world/assets](../README.md).

## Convex decomposition and collision fidelity

With `collision: "coacd"`, the kinds `mesh` and `import` run a fidelity loop. It measures the largest distance between the visual surface and the outer collision surface in both directions (COL-02). The target is `max(2 mm, 1 % of the diagonal)`.

1. **Prepare:** weld vertices that were split at UV or normal seams, and decimate meshes above 12,000 faces. Deviation is always measured on the original mesh.
2. **Fit, cheapest first.** The loop stops at the first fit that meets the target and blocks no opening:
   1. one hull per loose part
   2. a shell grid for containers: the bottom stays one piece, walls are cut into sectors
   3. spatial refinement by planes
   4. CoACD with the options of the spec
   5. CoACD with threshold 0.02, then 0.01
3. **Merge** neighboring pieces if their common hull adds less than 2 % of their volume.
4. **Protect openings:** rays along six axes test each cavity. A fit that blocks more than 25 % of the probes is `sealed` and is used only if there is nothing better.

Limits and behavior:
- At most 64 pieces. Small objects without a cavity (diagonal below 8 cm) get 6-12, so small things on a table do not create too many contacts.
- The time limit is 90 s; on a busy machine without a usable fit it may extend to 135 s. Fits that finish before the limit are repeatable with a fixed `seed`; hard meshes that reach the limit may differ by a piece or two.
- If two fits meet the target, the one with fewer pieces wins. If none does, the one with the smaller deviation wins. A refit is never worse than the earlier pieces.
- The measurement is written to `<name>.collision-fidelity.json`. Library objects with qualified pieces reuse them.

## Colliders for containers

`vessel.py` makes a watertight `GeoType.MESH` collider from any container mesh, also with open or single-wall surfaces, handles, several openings or compartments. PBF liquids, MPM grains and FBA cloth can use it. It assumes no up axis and no symmetry.

- `build_cavity_collider(mesh_or_path, *, min_wall_m=0.0046, outer_inset_m=0.0, min_bore_m=0.010, voxel_size_m=None, preserve_outer=True, target_faces=24000, device=None, output_path=None)`: finds the cavity, keeps openings of at least `min_bore_m`, thickens the wall inwards to `min_wall_m`, and reports the deviation of surface, outer wall and rim in mm.
- `detect_cavity_openings(mesh_or_path, *, voxel_size_m=None, is_solid_collider=False, opening_names=None, device=None)`: returns all openings (`CavityOpenings`, `OpeningInfo`); `opening_names` maps names to reference points.
- `pouring_vessel_collider(...)`, `detect_spout_geometry(...)`, `extract_vessel_shell(...)`: the same for a container with one spout; also reports `spout_tip_deviation_mm`.

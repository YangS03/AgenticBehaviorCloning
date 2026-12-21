# Dexterous-hand factory

![The room that the scene follows: Poly Haven industrial_workshop_foundry, CC0 1.0](reference.jpg)

A factory hall of 12.4 × 8.8 m with six stations and seven kinds of robot hands and grippers. The robots hold every object by contact only.

```bash
../venv-ars/bin/python examples/mechanics/dexhand-factory/build_assets.py --out <work>/scene     # downloads assets to ARS_CACHE_ROOT
../venv-ars/bin/python examples/mechanics/dexhand-factory/run.py --device cuda:0 --cache-root <cache> --media-dir <media> --renderer nyx_reference --spp 32
../venv-ars/bin/python examples/mechanics/dexhand-factory/station2.py --out <work>/s2 --device cuda:0 --cache-root <cache> --media-dir <media> --renderer nyx_reference --spp 32
```

`run.py` plays stations 1, 2 and 4. `station2.py` plays and films station 2 alone.

| Station | Robot | Result |
|---|---|---|
| 1A | UR5e + Allegro hand | Puts a brass nut into a sorting bin |
| 1B | iiwa 14 + Shadow Hand E | Puts a relay housing into a fixture |
| 1C | xArm7 + gripper | Puts a bolt into a bin |
| 2 | Two UR10e, each with a Sharpa Wave hand | One hand holds a free-standing bottle, the other unscrews the cap and puts it down |
| 3 | UR5e + Wuji hand | Holds a pose above a 3×3 cube; turning it with one hand is not solved |
| 4 | Panda + LEAP hand above, UR10e + Sharpa hand below | The LEAP hand pushes a needle through the linen in a hoop; the Sharpa hand takes it below and pulls the needle and its thread through |

Station 4 runs in its own scene, `scene_embroidery.json`, because its cloth solver is much slower than the rest of the hall.

## Limits

- **Embroidery:** station 4 makes one pass of the needle, not a line of stitches. The cloth solver sees the fingertips as rigid, without pad compliance or torsional friction, so the thin needle can turn between two fingertips and slowly slides while it is held. The grip is enough for one pass.
- **Cube:** the layer clutch has separate `unlock_cone` and `capture_angle` settings, but this station does not use them yet.

## Assets

- **Library:** 29 models from NVIDIA USDCraft (Apache-2.0) and one from NVIDIA SimReady, `barrier_fence_metal_a02` (CC BY 4.0). `library_assets.py` lists them.
- **Poly Haven, CC0 1.0:** [`industrial_workshop_foundry`](https://polyhaven.com/a/industrial_workshop_foundry) as the reference for the room, `empty_warehouse_01` as the environment, and the textures `concrete_floor_worn_001`, `factory_brick`, `corrugated_iron_02`, `metal_plate_02`, `plywood` and `white_plaster_02`.
- **Blender:** the building, the cranes, the fixtures and the parts on the benches (`blender_models.py`).

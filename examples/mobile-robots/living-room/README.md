# Living room

![A mobile manipulator at a living-room table](images/rgb.jpg)

A mobile manipulator (AgileX Ranger, Kinova Gen3, Robotiq 2F-85) drives 1 m to a table, lowers its gripper with the elbow up and lifts a ceramic jar by contact and friction. The room follows Poly Haven [`lebombo`](https://polyhaven.com/a/lebombo) by Greg Zaal (CC0 1.0).

```bash
../venv-ars/bin/python examples/mobile-robots/living-room/run.py --out /tmp/ars-living-room --device cuda:0 --renderer ovrtx_reference
```

The run simulates 12.4 s and writes a video. The jar rises by about 16 cm.

- [`elbow_up.py`](elbow_up.py) is the IK objective that keeps the elbow up. The arm follows smooth splines without stops.
- `--verify-stacked` also checks [`ur10e-piper-stacked.json`](ur10e-piper-stacked.json), an arm mounted on another arm.
- `build_assets.py` rebuilds the meshes and textures, and `audit_scene.py` checks supports and overlaps.

## Assets

- **NVIDIA SimReady, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):** `decor_book_b02`, `decor_book_b05`, `dishware_mug_a01`, `utensil_servingTray_wooden_b01`, `dishware_bowl_large_b01`, `food_produce_orange_f01`, `food_produce_apple_j01`, `food_produce_pear_d01`, `sofa_soft_b02`, `decor_vase_c01`.
- **NVIDIA USDCraft, [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0):** glass jug `ds_R090_07`.
- **Poly Haven, CC0 1.0:** models `potted_plant_02` and `WoodenTable_02`; textures `laminate_floor_02`, `painted_plaster_wall`, `dark_wood`, `rough_linen` and `brick_4`.
- **Blender:** the other furniture, lamps and curtains (`blender_build.py`).

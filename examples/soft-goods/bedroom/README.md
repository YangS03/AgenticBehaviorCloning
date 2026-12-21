# Hotel bedroom

<img src="images/rgb.jpg" width="32%" alt="Two ALOHA arms folding a towel on a bed"> <img src="images/rgb-duvet.jpg" width="32%" alt="Panda pulling a duvet corner"> <img src="images/rgb-pillows.jpg" width="32%" alt="Panda placing pillows">

Three tasks in one hotel room, all by contact and friction. The room follows Poly Haven [`hotel_room`](https://polyhaven.com/a/hotel_room) by Greg Zaal (CC0 1.0).

| Script | Robot | Task |
|---|---|---|
| `run.py` | ALOHA | Fold a towel with two arms |
| `run_pillows.py` | Franka Panda | Fluff a cotton pillow, move it to the headboard and lean a second one on it |
| `run_duvet.py` | Franka Panda | Pull the corner of a duvet over the bed; it pushes the pillow along |

## Run and reproduce

All meshes and textures are in this directory.

```bash
../venv-ars/bin/python examples/soft-goods/bedroom/run.py --device cuda:0 --cache /tmp/ars-cache --samples /tmp/bedroom_samples.npz --metrics /tmp/bedroom_metrics.json
ARS_RENDER_OVRTX=1 ../venv-ars/bin/python -m ars video /tmp/bedroom_samples.npz --scene examples/soft-goods/bedroom/scene.json --appearance examples/soft-goods/bedroom/appearance.json --renderer ovrtx_reference --option spp=64 --camera hero_view --camera towel_closeup --fps 30 --speed 1.0 --device cuda:0 --out /tmp/bedroom_towel_fold.mp4
```

`run_pillows.py` and `run_duvet.py` take the same options. `build.py` regenerates the scenes (`--blender` also the meshes).

Cloth, pillows and duvet use the FBA solver, because `cloth_uipc` cannot share a scene with soft bodies. The simulation is slower than real time: about 0.6 s per control step for the towel and 1.3 s for the duvet.

## Assets

- **NVIDIA USDCraft, Apache-2.0:** phone `ds_R318_03`, clock `ds_R150_01`, lamps `ds_R140_03` and `ds_R139_03`.
- **NVIDIA SimReady, CC BY 4.0:** `fixture_ceilinglamp_b01`, `dishware_mug_a01`, `decor_book_b02`, `dishware_plate_a04`.
- **Poly Haven, CC0 1.0:** pillows [`throw_pillows_01`](https://polyhaven.com/a/throw_pillows_01); textures [`dark_wood`](https://polyhaven.com/a/dark_wood) by Dario Barresi, Dimitrios Savva and Rico Cilliers, and [`cotton_jersey`](https://polyhaven.com/a/cotton_jersey) by colormass and Rico Cilliers.
- **Blender:** the other furniture, curtains and lamps (`model_blender.py`).

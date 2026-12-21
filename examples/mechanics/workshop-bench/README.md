# Workshop bench

![xArm7 at a workbench with several mechanisms](images/rgb.jpg)

An xArm7 at a workbench with five mechanics rigs in one simulation of 11.5 s. The room follows Poly Haven [`small_workshop`](https://polyhaven.com/a/small_workshop) (CC0 1.0).

```bash
../venv-ars/bin/python examples/mechanics/workshop-bench/build_assets.py --out /tmp/workshop-bench/scene
../venv-ars/bin/python examples/mechanics/workshop-bench/run.py --out /tmp/workshop-bench/run --device cuda:0 --render cuda:0 --renderer ovrtx_reference --width 960 --height 540 --spp 64 --cameras main bench_closeup rigs_detail
```

`--video --fps 30` writes a video, and `--renderer ovrtx_fast` a quick preview.

| Rig | What happens | Example |
|---|---|---|
| Blocks | The arm sweeps sleeping blocks; they wake and fall asleep again | [sleeping](../mujoco4-sleeping/README.md) |
| Slope | A rubber block stays and a brass block slides | [slip](../mujoco4-slip-sensing/README.md) |
| Wire press | A copper wire stays bent and a steel wire springs back | [plasticity](../mujoco4-plasticity/README.md) |
| Motors | A DC motor stalls at 54° and a PID actuator holds 90° | [DC motor](../mujoco4-dc-motor/README.md), [PID](../mujoco4-pid/README.md) |
| Winch | A winch lifts a 2 kg weight by 0.3 m and puts it down | [winch](../mujoco4-tendon-spool/README.md) |

The arm touches only the blocks, and nothing is welded or moved by script. Sleeping needs CUDA, but CUDA has no spool, so the winch here uses a simple one-way tendon.

## Assets

The scene uses the files in [content/examples/workshop-bench](../../../content/examples/workshop-bench).

- **NVIDIA USDCraft, Apache-2.0:** cabinets, saw, compressor, clamp, junction box, outlet, toolbox, caliper, motors, pulley. `library_assets.py` lists the models.
- **NVIDIA SimReady, CC BY 4.0:** `bucket_utility_gray_a01`, `consumable_belt_serpentine_a01`, `measurement_ruler_speedsquare_a02`, `crate_black_a02`.
- **Poly Haven, CC0 1.0:** 9 textures and 32 models, listed in `cc0_assets.py`.
- **Blender:** the building parts and the rigs (`blender_models.py`).

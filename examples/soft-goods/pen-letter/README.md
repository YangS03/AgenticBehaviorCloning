# Write a letter

![Two Panda arms at a desk, one writing with a pen](images/rgb.jpg)

Two Pandas at a desk write "ARS" on a loose sheet of A5 paper with a fountain pen and put the pen back into its holder. This is act 1, the only act that is verified and the default. Acts 2 to 5 fold the letter, spill water on it, crumple it and throw it away. They are in development and can fail.

![The sheet after act 1, with the letters ARS](images/writing.jpg)

```bash
../venv-ars/bin/python examples/soft-goods/pen-letter/run.py --out <out_dir> [--render]
```

- `--render` writes frames and pictures with Nyx, and a half-speed video when all five acts run.
- `--acts N` runs the first N acts (default 1). `--skip-writing` starts at act 2 with a blank sheet.
- `--spp`, `--frame-stride` and `--cache` set the samples per pixel, the frame interval and the cache directory.

| Act | Goal |
|---|---|
| 1. Write and put the pen back | Ink on at least 99% of the target strokes and at least 75% of the ink on them (4 mm tolerance), so a missing stroke fails; pen upright in the holder |
| 2. Fold (in development) | Two creases, three layers |
| 3. Spill (in development) | Part of the paper is wet and the ink has spread |
| 4. Crumple (in development) | The sheet is less than 16.5 cm across |
| 5. Throw away (in development) | The paper is in the bin and the pen still stands in its holder |

Pen, paper, ruler and mug move by contact only. Ink and water share one canvas on the paper (`WritingEffect`). Wet paper gets darker and softer, and no water volume is lost.

`task_write_return.json` is act 1 as a task: write, put the pen back, do not knock over the mug. `harden_eval.py` checks it with the solution, repeated runs and wrong attempts, such as a missing stroke.

## Limits

- Only act 1 is a working example.
- Needs CUDA: the paper is `cloth_uipc` and the water PBF.
- Wet paper does not tear.

## Assets

All packs and textures are in this directory. To rebuild them, set `ARS_PEN_LETTER_ASSETS` and run `model_blender.py` in Blender 4.5, then `build.py`.

- **NVIDIA SimReady, CC BY 4.0:** `dishware_mug_a01`, `dishware_glass_tumbler_a01`, `trashCan_office_black_a03`, `misc_notebook_a02`, `misc_notebook_a03`, `misc_notebook_a04`, `stationery_marker_thin_blue_a01`, `decor_photoFrame_b01`.
- **NVIDIA USDCraft, Apache-2.0:** `ds_R121_06`, `ds_R139_03`, `ds_R114_03`, `ds_R166_03`, `ds_R150_02`, `ds_R522_01`.
- **Poly Haven, CC0:** textures and the environment `small_empty_room_1`.
- **Blender:** the room, books, writing pad, pen and ruler.

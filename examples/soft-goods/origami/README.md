# Origami

![Panda, a sheet of paper and a ruler on a cutting mat](images/rgb.jpg)

A Panda, a brass ruler and a folding blade fold paper by contact and friction: in half, in quarters, and as a Z with one valley and one mountain fold.

```bash
../venv-ars/bin/python examples/soft-goods/origami/run.py --out <work_dir> --sequence all --cells 24
```

- `--sequence half_quarter` or `zfold` runs one part, and `--gsm 80` or `90` selects the paper.
- `--elastic` turns off permanent creases for comparison.
- `--render --video-dir <media_dir>` writes videos with Nyx.

## Scene and physics

- **Paper:** `cloth_uipc` with the preset `paper_80gsm`, `paper_90gsm` or `cardstock`. The crease stays when the paper bends beyond `yield_angle`.
- **Mesh:** 24 × 24 cells, so that mesh lines lie on the folds at 1/2, 1/3 and 2/3. The quarter fold uses a thinner contact shell and a light score line for its four layers.
- **Look:** `color` and `back_color` draw the two sides differently.
- **Goals:** `fold_goals()` checks the crease angle, the position of the fold, the number of layers, flatness, alignment and outline together. A loose, partial or crumpled fold fails. The agent tool `ars_cloth_state` gives the same values.

## Limits

- Needs CUDA and `solver: "mujoco"`. It does not work together with Newton cloth, soft bodies, rods, FBA, Host or OneWay.
- Keep `tolerance: "tight"`. Creases are not reliable with `fast`.
- The mesh adds a false static friction of 0.01 to 0.06. Do not rely on friction below 0.1.

# Cut florets off a broccoli

![A knife cutting broccoli on a board](images/rgb.jpg)

A knife on a slide cuts through the stems of a broccoli. Physics runs on the CPU and Nyx renders on CUDA.

```sh
../venv-ars/bin/python examples/articulated/special-objects/broccoli-cut/demo.py stems "$ARS_ARTIFACT_ROOT/stems"          # four vertical cuts
../venv-ars/bin/python examples/articulated/special-objects/broccoli-cut/demo.py crosswise "$ARS_ARTIFACT_ROOT/crosswise"  # one horizontal cut
```

Each command writes a half-speed MP4 to the given directory.

The broccoli is one watertight mesh, about 149 × 143 × 106 mm and 149 g. The pieces keep the mass and inertia of their material. `min_piece_volume_m3` (default 1e-12 m³) discards smaller slivers.

The broccoli is an original Blender mesh (CC0, `model.py`). The board is NVIDIA SimReady `kitchenware_cuttingBoard_b01` (CC BY 4.0) and the knife is USDCraft `ds_R069_01` (Apache-2.0), both converted and simplified.

# Cucumber, towel and water

![A cut cucumber on a board and a bowl of water](images/rgb.jpg)

A knife cuts a cucumber on a board next to a towel. The script then lifts each piece and drops it into a bowl of water.

```sh
../venv-ars/bin/python examples/articulated/special-objects/cucumber-water/demo.py OUTPUT
```

The run writes `cucumber-water.mp4` to `OUTPUT`. It needs CUDA, `pyuipc` and Nyx.

A position servo drives the blade. The script moves the pieces with a rigid-body handle, not with a gripper. The towel is a libuipc cloth, and the water is PBF with two-way coupling.

The board (`kitchenware_cuttingBoard_b01`) and the bowl (`kitchenware_bowl_c01`) are NVIDIA SimReady assets (CC BY 4.0). The knife is USDCraft `ds_R069_01` (Apache-2.0). The cucumber is an original Blender mesh.

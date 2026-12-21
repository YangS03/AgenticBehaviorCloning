# Cutting a rope with shears

![Two shears and the cut pieces of a rope](images/rgb.jpg)

A 60 cm rope hangs between two fixed ends and runs through two kitchen shears. The finger presses each upper blade, and the rope falls into three pieces of 20 cm.

The rope is a MuJoCo cable with 30 segments. `cut_force_n` (1.5 N) and `cutters` make it cuttable: it breaks where both blades of one pair of shears press at the same place with at least that force. `cut_history` records the place, the tool and the blade forces.

The Goal in `interaction.json` asks for three pieces (`piece_count`) of 0.19 to 0.21 m (`piece_length`).

Each cut rebuilds and recompiles the model, which interrupts the simulation; the run prints this time as `rebuild_s`.

The shears are USDCraft `ds_R045_07` (NVIDIA, Apache-2.0).

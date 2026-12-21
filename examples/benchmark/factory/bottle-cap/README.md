# Unscrew the bottle cap

Unscrew the red cap of the brown bottle with your two hands. Put the cap on the bench and let go of it. Keep the bottle upright, standing on the bench or held in a hand, and do not drop it. Leave the cap and the bottle still for half a second.

Two UR10e arms with Sharpa Wave hands do the task. Run the expert from this directory.

```sh
../../../../../venv-ars/bin/python expert.py --out output --video
```

[Success video](success.mp4) and [sampled start](start.json), seed 0. The expert takes 26.2 s of simulated time. At the end the bottle stands on the bench, the cap lies beside it and both hands have let go.

The cap is closed by 1.25 turns of a 3 mm thread. It turns at about 0.1 N·m and stays on under a straight pull of 200 N, so only turning frees it. Nothing holds the bottle: one hand has to take up the turning torque.

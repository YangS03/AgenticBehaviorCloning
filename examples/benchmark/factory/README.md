# Factory bench

| Task | Definition | Expert | Success video |
| --- | --- | --- | --- |
| [Unscrew the bottle cap](bottle-cap/README.md) | [task.json](bottle-cap/task.json) | [expert.py](bottle-cap/expert.py) | [Video](bottle-cap/success.mp4) |

Two UR10e arms stand at one workbench, each with a Sharpa Wave hand. The agent moves both arms in one timed call and names them `left` and `right`.

The agent sees a fixed view of the bench and one D405 on the palm side of each wrist (1280 × 720, [sensor profile](../../../content/robots/sensors/intel-realsense-d405/sensor.json)). The camera calibration is nominal.

The room is part of the [dexterous-hand factory](../../mechanics/dexhand-factory/README.md), which lists the source and licence of every asset.

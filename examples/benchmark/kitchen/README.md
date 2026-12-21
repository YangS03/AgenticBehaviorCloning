# Warm kitchen

| Task | Definition | Expert | Success video |
| --- | --- | --- | --- |
| [Pour water](pour/README.md) | [task.json](pour/task.json) | [expert.py](pour/expert.py) | [Video](pour/success.mp4) |
| [Flatten dough](dough/README.md) | [task.json](dough/task.json) | [expert.py](dough/expert.py) | [Video](dough/success.mp4) |
| [Lift by the handle](pot/README.md) | [task.json](pot/task.json) | [expert.py](pot/expert.py) | [Video](pot/success.mp4) |

All three tasks use a KUKA iiwa 14 with the four-finger Wonik Allegro Right. The carafe, the press and the saucepan are free bodies that only the hand can move. Each episode starts with the open hand well away from the object. The seed varies the position and yaw of the object a little.

Each expert plays its `motion.json` through the `ars_run_controller` tool with [controller.py](controller.py) and ends with `ars_finish`. The motions are open loop and planned for seed 0 on `cuda:0`.

The agent sees a third-person view and a colour view from an Intel RealSense D405 on the palm side of the wrist, looking along the palm at the fingertips. The camera calibration is nominal ([sensor profile](../../../content/robots/sensors/intel-realsense-d405/sensor.json)).

The scenes and assets are in the [kitchen scene directory](../../fluids-granular/kitchen-pour/eval/).

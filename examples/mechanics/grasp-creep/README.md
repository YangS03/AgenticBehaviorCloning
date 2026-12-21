# Hold a jar in a parallel gripper

![Panda gripper holding a can](images/rgb.jpg)

A Panda holds a jar for 5 s. The script measures how far the jar moves in the hand and how fast it creeps, then replays the run from a checkpoint under load.

```sh
../venv-ars/bin/python examples/mechanics/grasp-creep/run.py
```

As a goal, wrap `relative_pose` (subject `jar/canister`, frame `arm/hand`) in `hold_for`.

## If an object slips slowly

Check the normal force and the finger speed in each substep. When the finger speed oscillates, the contact opens for moments and friction cannot carry the load. This happens with high damping, low inertia and long steps. The Panda and YAM packs avoid it with a joint `armature` that stands for the drive inertia.

A small slip from soft contact remains. Too little friction, an off-centre load or tilted pads can still drop the object.

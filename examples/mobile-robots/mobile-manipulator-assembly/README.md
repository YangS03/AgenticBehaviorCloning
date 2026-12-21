# Assemble a mobile manipulator

![Gen3 arm and gripper on a wheeled base](images/rgb.jpg)

The script builds a robot from library parts: an AgileX Ranger base, a column, a Kinova Gen3 arm and a Robotiq 2F-85 gripper. The robot then drives to a table and lifts a small box by contact only.

```sh
../venv-ars/bin/python examples/mobile-robots/mobile-manipulator-assembly/run.py --out <directory outside the checkout> [--render cuda:0] [--pack <composed pack>]
```

`report.json` contains the checks and the result of the grasp.

## The parts

[ranger-gen3-2f85.json](ranger-gen3-2f85.json) is the composition (`ars.robot-composition.v1`).

- **Ranger:** a four-wheel base that `base_move` drives. It carries up to 150 kg.
- **Column:** the adapter `agilex-ranger-kinova-gen3` from [content/robots/adapters](../../../content/robots/adapters/README.md). With `height_m` 0.20 the arm base is level with the 0.75 m table.
- **Gen3 and 2F-85:** both use the ISO 9409-1-50-4-M6 flange and need no adapter.

## What the script does

1. `compose_tree` builds the robot and checks payload, tipping, drive, arm hold and grasp, like `ars robots compose-tree`.
2. `torque_checks` and `reach_checks` from `ars.world.robots.parts.checks` test the arm for this task.
3. The robot drives 1 m, moves above the box with `tcp_target`, closes the gripper, lifts and holds for 1 s.

The box rises by about 14 cm. The box slips about 1 cm during the lift and then stays.

## Limits

- The reach is fine, but the second arm joint exceeds the torque margin of 0.7 when the arm is stretched out.
- `tcp_target` does not move this robot with the IK backend `mink`. Use the default backend.
- `ars robots playtest` does not accept composed packs with their own verified physics options.

# I2RT YAM ABC kit

The I2RT YAM ABC station: a gantry with a top D405 camera and two YAM arms with flexible_4310 grippers and wrist D405 cameras. The arm bases are at (0.2525, ±0.31, 0.76) m.

## Interface

- `left`, `right`: 6 joint position targets each (rad).
- `left_gripper`, `right_gripper`: gripper travel.
- TCP frames: `left`, `right`; `default` is `right`.

Limits and gripper drive are those of [yam-v1-linear-4310](../yam-v1-linear-4310/README.md). Grip force is 50 N per finger.

## Limits

- The table, the walls and the objects of the upstream scene are not included.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `grasp`, `hold`.

## Use

`ars robots prepare content/robots/arms/yam-abc-kit/manifest.json --source-root content/robots/arms/yam-abc-kit --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[yam-abc-reproduce](https://github.com/i2rt-robotics/yam-abc-reproduce/blob/7d9f9d135a2b949de54a349856b65863f81319e1/third_party/policy/abc/assets/put_bottles/put_bottle.xml), Apache-2.0. The source of each file is in [provenance.json](provenance.json).

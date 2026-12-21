# Galaxea A1 with fixed fingers

The 6-axis Galaxea A1 arm. The fingers of the vendor model do not move, so the pack has no gripper channel.

## Interface

- `arm`: 6 joint position targets (rad). J6 is limited to ±105°, the narrower value of the vendor hardware table.
- TCP: 60 mm along +Z of `arm_seg6`; an estimate, not a calibrated grasp centre.

## Limits

- No public movable model of the 100 mm gripper matches this arm.
- The flange of the model reaches 789 mm; the vendor states 700 mm. The hardware revision may differ. Do not use the pack for the A1X, A1Y or A1Z.
- There is no gravity compensation, because no source confirms it. The arm sags by about 3 mm when it holds still.
- Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.rest`, `hold`.

## Use

`ars robots prepare content/robots/arms/galaxea-a1-fixed-gripper/manifest.json --source-root content/robots/arms/galaxea-a1-fixed-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Galaxea robot_descriptions. `package.xml` says BSD; the repository has no licence file. Files: [SOURCE.md](SOURCE.md).

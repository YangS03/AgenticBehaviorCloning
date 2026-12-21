# Tianji TJ gripper with wrist bracket

The parallel gripper and the D405GA camera bracket of the Tianji Marvin Pro V3.0. The root frame is the flange face of the arm, +Z outwards.

## Interface

`gripper`: travel per finger (m); 0 is open (about 82 mm), 0.04 is closed. A command of 0.043 closes with the full 30 N per finger, −0.003 opens with full force.

## Limits

Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/tianji-marvin-gripper/manifest.json --source-root content/robots/grippers/tianji-marvin-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[Marvin Pro V3.0](https://github.com/tianjizn/robot-assets/releases/download/Marvin_Pro_V3_URDF/Marvin_pro_V3.0_M6_696_D405GA_TJgripper.tar.gz) of tianjizn/robot-assets, CC-BY-4.0. The source of each file is in [provenance.json](provenance.json).

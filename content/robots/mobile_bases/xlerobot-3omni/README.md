# XLeRobot base with three omni wheels

The base of XLeRobot: a RÅSKOG cart on three omni wheels, without arms and head. It moves in every direction.

| Quantity | Value | Basis |
|---|---|---|
| Mass | 10.205 kg | the robot (12 kg) minus arms, head and mounts |
| Inertia | uniform box of the size of the cart | estimated |
| Payload | 1.795 kg | the arms and the head of the demo robot; no vendor rating exists |
| Drive | three STS3215 servos, about 29.4 N in translation | 0.981 N·m rated torque at 12 V, 0.05 m wheel radius |
| Wheel distance for the kinematics | 0.125 m | hardware control code |
| Friction | 0.93 | tilt test of a 4 inch VEX omni wheel on a foam mat |
| Arm mount | position of the left arm from the URDF | hole pattern unknown |

## Limits

- The climbing ability is not published.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/mobile_bases/xlerobot-3omni/manifest.json --source-root content/robots/mobile_bases/xlerobot-3omni --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The source of each value is in [part.json](part.json); files and licence are in [provenance.json](provenance.json).

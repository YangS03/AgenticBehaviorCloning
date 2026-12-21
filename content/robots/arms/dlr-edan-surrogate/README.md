# DLR EDAN surrogate

A stand-in for the arm and hand of the DLR EDAN wheelchair robot. It is not a DLR model: no public model of EDAN, the LWR-III arm or the DLR/HIT Hand II exists. It uses a third-party KUKA LWR 4+ arm, which has the same link lengths, and a hand built from boxes and capsules.

## Interface

- `arm`: `lwr_1` to `lwr_7` (rad), limits ±170° and ±120° in turn.
- `gripper`: `hand_synergy`, flexion angle (rad); 0 is open, 1.5708 is closed. One actuator drives all 15 flexion joints. The empty hand stops at about 0.44 rad, when the thumb meets the ring finger.
- TCP site `tcp`: centre of the grasp (inferred).

## Model

- Arm: 16 kg, spread over the links by mesh volume (inferred). Torque limits 176, 176, 100, 100, 100, 38, 38 N·m. Joint PD with kp 1000 N·m/rad (inferred). Gravity compensation is on.
- Hand: phalanges 55, 25 and 25 mm, 1.5 kg in total, 10 N fingertip force ([DLR/HIT Hand II](https://www.dlr.de/en/rm/research/robotic-systems/hands/dlr-hit-hand-ii)). The palm size, the finger layout, the thumb angle, the flange adapter and the TCP are inferred.

## Limits

- The eighth axis of EDAN at the arm base and the wrist of the LWR-III are not modelled. Finger abduction is fixed.
- The mounting pose on the wheelchair is not public. The pack root is the arm base flange.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `sweep`.

## Use

`ars robots prepare content/robots/arms/dlr-edan-surrogate/manifest.json --source-root content/robots/arms/dlr-edan-surrogate --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[CentroEPiaggio/kuka-lwr](https://github.com/CentroEPiaggio/kuka-lwr/tree/f9b638a3afe41e8bd6efc0a2e8b47b3d5e4c5f6c/lwr_description): the LICENSE file is the Unlicense, `package.xml` says GPLv2. It is not published by KUKA or DLR. Files: [SOURCE.md](SOURCE.md).

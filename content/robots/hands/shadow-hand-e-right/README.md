# Shadow Dexterous Hand E, right hand

A five-finger hand with a movable wrist. Compose it with an arm; how: [robot library](../../README.md).

## Interface

- `hand`: 20 joint position targets (rad).
- TCP frames: `thumb_tip`, `index_tip`, `middle_tip`, `ring_tip`, `little_tip`.
- Port `mount`: `shadow:elbow-8xM6`.

Mass: 4.3 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `actuation.rest`.

## Use

`ars robots prepare content/robots/hands/shadow-hand-e-right/manifest.json --source-root content/robots/hands/shadow-hand-e-right --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/shadow_hand), Apache-2.0. Conversion and references: [provenance.json](provenance.json).

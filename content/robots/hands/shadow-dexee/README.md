# Shadow DEX-EE

A three-finger hand with 12 joints. Compose it with an arm; how: [robot library](../../README.md).

## Interface

- `hand`: 12 joint position targets (rad).
- TCP frames: `F0_tip`, `F1_tip`, `F2_tip`.
- Port `mount`: the vendor publishes no bolt pattern; use an [adapter](../../adapters/README.md).

Mass: 4.1 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`.

## Use

`ars robots prepare content/robots/hands/shadow-dexee/manifest.json --source-root content/robots/hands/shadow-dexee --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/shadow_dexee), Apache-2.0. Conversion and references: [provenance.json](provenance.json).

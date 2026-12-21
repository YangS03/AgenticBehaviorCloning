# Wuji Hand, right hand

A five-finger hand with 20 joints. The other hand is [wuji-hand-left](../wuji-hand-left/README.md). Compose it with an arm; how: [robot library](../../README.md).

## Interface

- `hand`: 20 joint position targets (rad).
- TCP frames: `thumb_tip`, `index_tip`, `middle_tip`, `ring_tip`, `little_tip`.
- Port `mount`: the vendor publishes no bolt pattern; use an [adapter](../../adapters/README.md).

Mass: 0.58 kg. Fingertip force: about 15 N.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.rest`.

## Use

`ars robots prepare content/robots/hands/wuji-hand-right/manifest.json --source-root content/robots/hands/wuji-hand-right --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[Wuji Technology](https://github.com/wuji-technology/wuji-hand-description/tree/bbc2f64eec834aae616eacc2db1f69016f860c2d), MIT. Conversion and references: [provenance.json](provenance.json).

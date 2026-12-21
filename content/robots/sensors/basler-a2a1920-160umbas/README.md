# Basler ace 2 a2A1920-160umBAS

An industrial USB camera, with an example lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 29 × 29 × 36.3 mm. Mass: 85 g.
- Mount: frame `mount`, 3 x M3 and 2 x M2, all 4 mm deep..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 1936×1216; 31.104° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/basler-a2a1920-160umbas/manifest.json --source-root content/robots/sensors/basler-a2a1920-160umbas --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://docs.baslerweb.com/a2a1920-160umbas).

# Daheng MER2-160-227U3M-L

An industrial USB camera, with an example lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 29 × 29 × 29 mm. Mass: 61 g.
- Mount: frame `mount`.

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 1440×1080; 23.39° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/daheng-mer2-160-227u3m-l/manifest.json --source-root content/robots/sensors/daheng-mer2-160-227u3m-l --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://en.daheng-imaging.com/show-107-2030-1.html).

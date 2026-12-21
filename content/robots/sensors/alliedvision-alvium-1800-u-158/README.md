# Allied Vision Alvium 1800 U-158

An industrial USB camera, with an example lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 29 × 29 × 38 mm. Mass: 65 g.
- Mount: frame `mount`, front: 4 x M2, 2 mm deep, on 24 mm square. Top and bottom: 2 x M3 each, 2.5 mm deep..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 1456×1088; 23.643° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/alliedvision-alvium-1800-u-158/manifest.json --source-root content/robots/sensors/alliedvision-alvium-1800-u-158 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://www.alliedvision.com/en/products/area-scan-cameras/alvium/alvium-u/view/1128).

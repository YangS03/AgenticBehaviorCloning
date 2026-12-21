# Arducam B0469

A 2 MP USB camera module. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 38 × 38 × 1.6 mm. Mass: 7.726 g.
- Mount: frame `mount`, two sets of four corner holes on 34 mm and 28 mm squares. Bore diameters unspecified..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 1920×1080; 90° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/arducam-b0469/manifest.json --source-root content/robots/sensors/arducam-b0469 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://cdn.arducam.com/downloads/datasheet/B0469_OV2710_2MP_USB2.0_Camera_Datasheet.pdf).

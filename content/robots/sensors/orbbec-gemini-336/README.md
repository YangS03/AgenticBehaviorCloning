# Orbbec Gemini 336

An active stereo depth camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 90 × 25 × 30.7 mm. Mass: 99 g.
- Mount: frame `mount`, 1x 1/4-20 UNC, 2x M3 (`unc-1/4-20`).

## Streams

| Stream | Type | Output |
|---|---|---|
| `depth` | depth | 1280×800 at 5/10/15/30 fps; 90° horizontal field of view |
| `ir_left` | infrared | 1280×800 at 5/10/15/30 fps; 90° horizontal field of view |
| `ir_right` | infrared | 1280×800 at 5/10/15/30 fps; 90° horizontal field of view |
| `color` | colour | 1920×1080 at 5/10/15/30 fps; 86° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/orbbec-gemini-336/manifest.json --source-root content/robots/sensors/orbbec-gemini-336 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://github.com/orbbec/OrbbecSDK_ROS2/tree/main/orbbec_description), Apache-2.0. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

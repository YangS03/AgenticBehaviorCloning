# Orbbec Femto Bolt

A time-of-flight depth camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 115.3 × 40.26 × 64.95 mm. Mass: 348 g.
- Mount: frame `mount`, bottom 1/4-20 UNC; Femto Bolt also has 4x M2.5 side threads (`unc-1/4-20`).

## Streams

| Stream | Type | Output |
|---|---|---|
| `depth_nfov_unbinned` | depth | 640×576 at 5/15/30 fps; 75° horizontal field of view |
| `depth_nfov_binned` | depth | 320×288 at 5/15/30 fps; 75° horizontal field of view |
| `color` | colour | 3840×2160 at 5/15/25 fps, 1920×1080 at 5/15/25/30 fps; 80° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/orbbec-femto-bolt/manifest.json --source-root content/robots/sensors/orbbec-femto-bolt --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://github.com/orbbec/OrbbecSDK_ROS2/tree/main/orbbec_description), Apache-2.0. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

# Stereolabs ZED 2i

A stereo camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 175.3 × 30.3 × 43.1 mm. Mass: 229 g.
- Mount: frame `mount`, 1/4-20 bottom and M3 mounting holes (`unc-1/4-20`).

## Streams

| Stream | Type | Output |
|---|---|---|
| `color_left` | colour | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 110° horizontal field of view |
| `color_right` | colour | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 110° horizontal field of view |
| `depth` | depth | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 110° horizontal field of view |

The default stream is `color_left`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/stereolabs-zed-2i/manifest.json --source-root content/robots/sensors/stereolabs-zed-2i --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://github.com/stereolabs/zed-ros2-description/blob/main/urdf/zed_macro.urdf.xacro), Apache-2.0. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

# Stereolabs ZED Mini

A stereo camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 124.5 × 26.5 × 30.5 mm. Mass: 62.9 g.
- Mount: frame `mount`, 4x M2x0.4; max insertion 2.3 mm.

## Streams

| Stream | Type | Output |
|---|---|---|
| `color_left` | colour | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 102° horizontal field of view |
| `color_right` | colour | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 102° horizontal field of view |
| `depth` | depth | 2208×1242 at 15 fps, 1920×1080 at 15/30 fps, 1280×720 at 15/30/60 fps, 672×376 at 15/30/60/100 fps; 102° horizontal field of view |

The default stream is `color_left`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/stereolabs-zed-mini/manifest.json --source-root content/robots/sensors/stereolabs-zed-mini --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://github.com/stereolabs/zed-ros2-description/blob/main/urdf/zed_macro.urdf.xacro), Apache-2.0. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

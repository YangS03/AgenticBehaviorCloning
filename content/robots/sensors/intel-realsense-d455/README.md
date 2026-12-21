# Intel RealSense D455

An active stereo depth camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 124 × 29 × 26 mm. Mass: 116 g.
- Mount: frame `mount`, bottom 1/4-20; two rear M4 threads (`unc-1/4-20`).

## Streams

| Stream | Type | Output |
|---|---|---|
| `depth` | depth | 1280×720 at 30 fps, 848×480 at 30 fps; 87° horizontal field of view |
| `ir_left` | infrared | 1280×720 at 30 fps, 848×480 at 30 fps; 87° horizontal field of view |
| `ir_right` | infrared | 1280×720 at 30 fps, 848×480 at 30 fps; 87° horizontal field of view |
| `color` | colour | 1280×800 at 30 fps; 90° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/intel-realsense-d455/manifest.json --source-root content/robots/sensors/intel-realsense-d455 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://raw.githubusercontent.com/realsenseai/realsense-ros/ros2-master/realsense2_description/urdf/_d455.urdf.xacro), Apache-2.0. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

# Luxonis OAK-D Pro

An active stereo depth camera. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 97 × 29.5 × 23.1 mm. Mass: 91 g.
- Mount: frame `mount`, 2x M4 (VESA 75) on the back; 1/4"-20 thread on the bottom.

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 4056×3040; 66° horizontal field of view |
| `mono_left` | colour | 1280×800; 80° horizontal field of view |
| `mono_right` | colour | 1280×800; 80° horizontal field of view |
| `depth` | depth | 1280×800; 80° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/luxonis-oak-d-pro/manifest.json --source-root content/robots/sensors/luxonis-oak-d-pro --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Geometry and frames: [vendor description](https://raw.githubusercontent.com/luxonis/depthai-ros/887248d72cc6b9515793f828645346408b9cad47/depthai_descriptions/urdf/models/OAK-D-PRO.stl), MIT. The source of each value is in [sensor.json](sensor.json); files and conversion in [provenance.json](provenance.json).

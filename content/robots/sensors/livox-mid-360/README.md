# Livox Mid-360

A LiDAR with a non-repetitive scan pattern. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 65 × 65 × 60 mm. Mass: 265 g.
- Mount: frame `mount`.

## Streams

| Stream | Type | Output |
|---|---|---|
| `lidar` | LiDAR | 200000 points/s, 360° around, elevation -7° to 52°, 10 Hz; range 0.1 m to 40 m at 10 % reflectivity, 70 m at 80 % reflectivity |

The default stream is `lidar`. The scan pattern, the range and the noise model are in [sensor.json](sensor.json).

## Use

`ars robots prepare content/robots/sensors/livox-mid-360/manifest.json --source-root content/robots/sensors/livox-mid-360 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://www.livoxtech.com/mid-360/specs).

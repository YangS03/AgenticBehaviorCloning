# Hokuyo UST-10LX

A planar scanning LiDAR. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 50 × 50 × 70 mm. Mass: 130 g.
- Mount: frame `mount`.

## Streams

| Stream | Type | Output |
|---|---|---|
| `lidar` | LiDAR | 1 channel, 1081 columns over 270°, 40 Hz; range 0.06 m to 4 m at 10 % reflectivity, 10 m at 90 % reflectivity |

The default stream is `lidar`. The scan pattern, the range and the noise model are in [sensor.json](sensor.json).

## Use

`ars robots prepare content/robots/sensors/hokuyo-ust-10lx/manifest.json --source-root content/robots/sensors/hokuyo-ust-10lx --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://www.hokuyo-aut.jp/search/single.php?serial=167).

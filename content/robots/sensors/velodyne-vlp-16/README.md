# Velodyne VLP-16

A spinning LiDAR with 16 channels. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 103.3 × 71.7 mm. Mass: 830 g.
- Mount: frame `mount`, 1/4-20 mount 7.1 mm deep; two 0.16 in pin features (`unc-1/4-20`).

## Streams

| Stream | Type | Output |
|---|---|---|
| `lidar` | LiDAR | 16 channels, 1800 columns over 360°, elevation -15° to 15°, 10 Hz; range 0.5 m to 55 m at 10 % reflectivity, 100 m at 80 % reflectivity |

The default stream is `lidar`. The scan pattern, the range and the noise model are in [sensor.json](sensor.json).

## Use

`ars robots prepare content/robots/sensors/velodyne-vlp-16/manifest.json --source-root content/robots/sensors/velodyne-vlp-16 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://cdn.shopify.com/s/files/1/1750/5061/files/63-9229_Rev-H_Puck__Datasheet_Web.pdf).

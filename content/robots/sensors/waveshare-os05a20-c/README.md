# Waveshare OS05A20 (C)

A 5 MP USB camera module. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 25 × 24.3 × 1.6 mm. Mass: 5.605 g.
- Mount: frame `mount`, 4 through holes, diameter 2.1 mm on 21 x 13.5 mm centers..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 2592×1944; 83.4° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/waveshare-os05a20-c/manifest.json --source-root content/robots/sensors/waveshare-os05a20-c --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://docs.waveshare.com/assets/images/OS05A20-5MP-USB-Camera-C-details-size-b6d0d85328d77919f49aa74f125d3072.webp).

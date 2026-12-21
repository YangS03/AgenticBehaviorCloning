# Hikrobot MV-CS050-10UC

An industrial USB camera, with an example lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 29 × 29 × 30 mm. Mass: 80 g.
- Mount: frame `mount`, m2 and M3 mounting threads on housing panels, 3 mm deep. See page 1 for positions..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 2448×2048; 38.774° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/hikrobot-mv-cs050-10uc/manifest.json --source-root content/robots/sensors/hikrobot-mv-cs050-10uc --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://cdn.shopify.com/s/files/1/1018/5434/7546/files/MV-CS050-10UMUC_USB3.0_Area_Scan_Camera_datasheet_20250826.pdf?v=1792619474).

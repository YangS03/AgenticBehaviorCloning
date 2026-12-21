# IDS U3-38J0XCP-C-HQ Rev 1.2

An industrial USB camera, with an example lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 29 × 29 × 17 mm. Mass: 61 g.
- Mount: frame `mount`, 4 x M3, maximum insertion depth 3 mm..

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour | 3864×2176; 26.281° horizontal field of view |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/ids-u3-38j0xcp-c-hq-rev12/manifest.json --source-root content/robots/sensors/ids-u3-38j0xcp-c-hq-rev12 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://en.ids-imaging.com/IDS/pdfsheet_pdf.php?sku=1008735).

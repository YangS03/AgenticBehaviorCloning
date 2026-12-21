# GoPro HERO9 with Max Lens Mod

An action camera with a fisheye lens. It is a sensor pack: a scene mounts it on a robot, a stand or the world.

- Size: 71 × 55 × 33.6 mm. Mass: 185 g.
- Mount: frame `mount`, folding GoPro mounting fingers under the housing.

## Streams

| Stream | Type | Output |
|---|---|---|
| `color` | colour, fisheye | 1352×1014, 2704×2028 at 60 fps |

The default stream is `color`. Intrinsics and optical frames are nominal values from the field of view, not the calibration of one unit.

## Use

`ars robots prepare content/robots/sensors/gopro-hero9-max-lens-mod/manifest.json --source-root content/robots/sensors/gopro-hero9-max-lens-mod --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

The geometry is generated from the published dimensions; the source of each value is in [sensor.json](sensor.json) and [procedural.json](procedural.json). Vendor data: [data sheet](https://www.cined.com/gopro-hero9-black-released-5k-recording-larger-battery-and-front-display/).

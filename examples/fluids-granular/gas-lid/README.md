# Gas under a lid

![Vapour rising under a lid](images/rgb.jpg)

A source emits vapour that rises, spreads and slides along the faces of a lid.

Load `scene.json`, or pass its `gas` object to `ars_scene_set_liquids` together with the liquid list. `gas=null` removes the source.

| Field | Meaning |
|---|---|
| `rate_hz`, `lifetime_s` | Tracers per second and their lifetime |
| `drift_m_s`, `rise_m_s` | Sideways drift and rise speed |
| `diffusion_m2_s` | Random spread |
| `radius_m`, `color` | Look of a puff in Nyx, RGB from 0 to 1 |

A Python goal can read `sample["gas"]["max_z_m"]` and the counts of emitted, live and expired tracers.

## Limits

- The tracers are passive: they put no force on rigid bodies.
- Only rigid boxes stop the gas.
- The plume values are chosen, not a thermodynamic model.
- The cost grows with rate × lifetime × number of boxes.

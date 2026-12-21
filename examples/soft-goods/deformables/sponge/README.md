# Sponge

![A soft sponge block](images/rgb.jpg)

A soft block of 12 × 8 × 4 cm falls, or its top is pressed down and released.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/sponge/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 commands examples/soft-goods/deformables/sponge/compression.json examples/soft-goods/deformables/sponge/commands.json --device cpu --output-root <output> --cache-root <cache>
```

Newton gives every node of a regular grid the mass of a full cell. The block therefore weighs 0.054 kg, 2.3 times density × volume. Take this into account when you set `density`. See the notes on [soft bodies](../README.md#soft-bodies).

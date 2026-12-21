# Seal

![A soft seal](images/rgb.jpg)

A soft seal (0.21 kg) falls, or its top is pressed down and released.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/seal/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 commands examples/soft-goods/deformables/seal/compression.json examples/soft-goods/deformables/seal/commands.json --device cpu --output-root <output> --cache-root <cache>
```

The mesh `seal.npz` was made for this project and is CC0-1.0. See the notes on [soft bodies](../README.md#soft-bodies).

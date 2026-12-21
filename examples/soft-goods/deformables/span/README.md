# Rope between two points

![A cable spanning horizontally](images/rgb.jpg)

A rope of 0.4 m (8 segments, radius 8 mm) is fixed at both ends and sags.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/span/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

Eight solver iterations are enough here. See the notes on [ropes](../README.md#rods).

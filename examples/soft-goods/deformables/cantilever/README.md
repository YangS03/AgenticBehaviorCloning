# Cantilever rope

![A cantilevered cable sagging](images/rgb.jpg)

A rope of 0.4 m (8 segments, radius 8 mm) is fixed at one end and sags.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/cantilever/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

The scene uses 32 solver iterations, because 8 are not enough for a free end. See the notes on [ropes](../README.md#rods).

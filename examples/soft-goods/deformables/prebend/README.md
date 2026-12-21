# Rope around a post

![A pre-bent cable around a cup](images/rgb.jpg)

A rope of 20 segments (radius 6 mm) is fixed at both ends and wraps around a post of 55 mm radius.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/prebend/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

`scene.json` lists the 21 nodes of the bent start shape, which is also the rest shape. The scene uses 32 solver iterations. See the notes on [ropes](../README.md#rods).

# Tablecloth

![A tablecloth draped over a sphere](images/rgb.jpg)

A thin cloth falls (`scene.json`) or drapes over a sphere with self-contact (`drape.json`).

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/tablecloth/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

The mesh is a regular grid with equal mass per vertex. The particle radius is 5 mm. See the notes on [cloth](../README.md#cloth).

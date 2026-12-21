# T-shirt

![A T-shirt](images/rgb.jpg)

A small T-shirt mesh with open neck, sleeves and hem (160 vertices, 288 triangles).

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/tshirt/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

| File | Content |
|---|---|
| `scene.json` | Thin cloth, particle radius 5 mm |
| `slab.json` | Thick cloth of 2 mm, built from tetrahedra |
| `contact.json` | Thin cloth with self-contact |
| `boundary.json` | The same with named vertex sets for commands |

The mass of the slab comes from the volume of its mesh. It is 12.7% below density × area, because the coarse mesh cuts the corners.

`surface.npz` was made for this project and is CC0-1.0. See the notes on [cloth](../README.md#cloth).

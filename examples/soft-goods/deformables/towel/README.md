# Thick towel

![A towel](images/rgb.jpg)

A towel 5 mm thick, built as a slab of tetrahedra with 0.5 kg/m².

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/towel/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 commands examples/soft-goods/deformables/towel/fold.json examples/soft-goods/deformables/towel/fold-commands.json --device cpu --output-root <output> --cache-root <cache>
```

- `scene.json` drops the towel, and `contact.json` adds self-contact.
- `fold.json` with `fold-commands.json` folds it and lets go. The commands move the vertices directly, without a gripper. The towel still moves when it is released, so this is not a stable fold.

See the notes on [cloth](../README.md#cloth).

# Press plate

![A pad under a press](images/rgb.jpg)

A rigid plate, driven by MuJoCo, presses a cloth or a soft body solved by VBD.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/press/cloth.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
```

Use `soft.json` for the soft body. The coupling is one-way: the soft object does not push back on the plate.

- `one_way.full_surface: true` tests contacts on the whole surface, not only at the nodes.
- `soft_contact_margin` (0.01 m) is the detection distance, not a thickness.
- `soft_iterations` (16) belongs to VBD and `solver_iterations` (20) to MuJoCo.

For robots with soft objects, see the [physics interfaces](../../../../src/ars/world/physics/INTERFACES.md).

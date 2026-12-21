# SuperDex shell, soft body and rod

![A shell and a soft block of the Host solver](images/rgb.jpg)

Three scenes for the optional SuperDex engine. Each has one soft object and one free plate.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/host/tet.json --steps 60 --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 commands examples/soft-goods/deformables/host/tet.json examples/soft-goods/deformables/host/commands.json --device cpu --output-root <output> --cache-root <cache>
```

`shell.json` and `rod.json` run in the same way. `commands.json` moves the object `sponge` and works only with `tet.json`. The engine needs Python 3.12.

- SuperDex advances after each control step, with 4 substeps. Its contact force acts on the rigid bodies in the next step (`feedback=auto`).
- `ars read <output>/host-state.json` reads the engine state without the engine. The fourth value of a rod node is its twist.
- The Young's moduli are 100 kPa for the shell and 1 MPa for the rod.

## Limits

- One world. SuperDex runs outside the CUDA graph.
- Use at least 4 substeps: the shell diverges with one. ARS stops a run that diverges.
- Published velocities are differences of positions.

See the [conventions](../README.md#conventions).

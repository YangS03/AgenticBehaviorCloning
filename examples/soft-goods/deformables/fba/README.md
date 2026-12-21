# FBA scenes

![Cloth and soft body of the FBA solver](images/rgb.jpg)

Cloth and soft bodies with the optional FBA solver.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/fba/cloth.json --device cpu --eager --steps 100
.\tools\scripts_win\Start-Editor.ps1 -Scene examples/soft-goods/deformables/fba/mujoco.json -Device cuda:0 -Eager -Checkpoints
```

| Scene | Content |
|---|---|
| `cloth.json` | Falling cloth; in the editor you can hold and move the region `tip` |
| `tet.json` | A soft body with a neo-Hookean material |
| `mujoco.json` | Cloth and a free MuJoCo body that push on each other |
| `panda-tet.json` | A Panda and a soft body; needs the MuJoCo Menagerie |

## Lift the sponge in `panda-tet.json`

Wait after each step until the arm stops.

1. Move the TCP to (0.5545, 0, 0.2931) and set the gripper to 115.
2. Set Z to 0.4111, then X to 0.5145.
3. Set the gripper to 255. The sponge falls on the table.

Do not close the gripper fully (0). The sponge collapses and sticks to a finger after release.

## Grasp cloth by contact

- Use the full Schur coupling, at least 4 substeps and no `lambda_cap`. Set `fba.contact_stiffness` (N/m) and keep the mesh at 5 mm or finer.
- Close the gripper perpendicular to the cloth, with the edge of the cloth below the top of the pads. Command a gap slightly smaller than the cloth.

See the [FBA interface](../../../../src/ars/world/physics/backends/fba/INTERFACES.md) for the details.

## Limits

- One world, without a CUDA graph (`--eager`). Ropes and robots driven by FBA itself are not supported.
- When several layers of cloth are pinched, vertices can enter the finger while it closes and lifts. Only the static hold is reliable.

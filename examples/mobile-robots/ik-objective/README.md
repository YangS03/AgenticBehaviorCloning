# Custom IK objective

![Panda reaching with its elbow raised](images/rgb.jpg)

[`elbow_up.py`](elbow_up.py) keeps the elbow of an arm high while the TCP follows its target. `scene.json` loads it as an objective of the default IK backend `local_lm`.

```powershell
.\tools\scripts_win\Start-Editor.ps1 -Scene examples/mobile-robots/ik-objective/scene.json -Device cpu -Port <port> -AllowIkObjectives
```

Drag the TCP to a low point in front of the base: the elbow stays up and the TCP still reaches the point.

## Write an objective

- `residuals(ctx, q)` returns least-squares residuals. The solver reduces them only where they do not disturb the TCP or cause self-collision. See the [robot interfaces](../../../src/ars/world/robots/INTERFACES.md).
- Pass parameters through JSON: `ik.objective.params` in the scene, or `tcp_target.ik.params` for one target. This file accepts `centre_blend`, `posture_weight`, `elbow_body`, `elbow_min_z`, `elbow_margin` and `elbow_weight`.
- The same file works with the backend `mink`, after you install `tools/env/requirements-ik-mink.txt`. Write `build(ctx)` only for native mink tasks.

## Rules

- An objective is Python code that runs with your user rights and without a sandbox. Without `-AllowIkObjectives` the scene does not load.
- The file must be inside the scene directory. Reload the scene after a change. Each run stores a copy of the file.
- If an objective fails, returns non-finite values or takes too long, that solve uses the default objective. After five slow solves in a row it is switched off.
- IK only knows the robot. It does not avoid objects in the scene.

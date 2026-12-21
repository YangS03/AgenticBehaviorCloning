# Checks with real backends

These scripts check long interactions that are too slow for the unit tests. Run them with the Python of an ARS environment. `OUTPUT` is an absolute path outside the repository; the scripts write `runs/`, `cache/` and a JSON report there.

| Script | Arguments | Checks |
|---|---|---|
| `control_history_static.py` | `DEVICE MODE OUTPUT` | Undo and redo of static positions. `MODE` is `mujoco`, `vbd`, `one_way` or `host` (SuperDex shell) |
| `control_history_controls.py` | `DEVICE OUTPUT` | Undo and redo for the TCP and actuators of two robots, soft regions and body springs |
| `control_history_worker.py` | `DEVICE OUTPUT WORKER_PYTHON` | Control lease, disconnects, repeated requests |
| `ik_approximate.py` | `DEVICE OUTPUT` | An approximate TCP solution can be applied and undone |
| `multi_robots.py` | `DEVICE OUTPUT` | Robots of the [multi_robots](../../examples/mobile-robots/multi_robots/README.md) scene do not affect each other |

```bash
python -I -B tests/validation/control_history_static.py cpu mujoco OUTPUT
python -I -B tests/validation/control_history_worker.py cuda:0 OUTPUT WORKER_PYTHON
```

# Examples

The examples are grouped by what they simulate. Each has its own README with a picture and a run command. Write outputs and caches outside the checkout.

| Directory | Content |
|---|---|
| [articulated](articulated/README.md) | Drawers, latches, threads, cutting, breaking and folding cardboard |
| [cleaning](cleaning/README.md) | Wiping stains, polishing metal, soaking up a spill |
| [fluids-granular](fluids-granular/README.md) | Water, milk, rice, dough, melting, boiling and gas |
| [mechanics](mechanics/README.md) | Motors, springs, contacts, friction, grasping and peeling |
| [mobile-robots](mobile-robots/README.md) | Mobile manipulators, combined robots and custom IK |
| [sensing-render](sensing-render/README.md) | LiDAR and renderers |
| [soft-goods](soft-goods/README.md) | Cloth, paper, film, rope, cushions and embroidery |
| [playground](playground/README.md) | Reinforcement learning tasks and scenes to try by hand |
| benchmark: [factory](benchmark/factory/README.md), [kitchen](benchmark/kitchen/README.md), [study](benchmark/study/README.md) | Nine dexterous tasks for evaluating agents |
| [converters](converters/README.md) | Turn DROID and LeRobot recordings into ARS inputs |
| [dev](dev/README.md) | Debug scenes and experiments for developers |

Good first examples are [living-room](mobile-robots/living-room/README.md), [kitchen-pour](fluids-granular/kitchen-pour/README.md), [bedroom](soft-goods/bedroom/README.md), [cafe-bar](cleaning/cafe-bar/README.md), [workshop-bench](mechanics/workshop-bench/README.md), [dexhand-factory](mechanics/dexhand-factory/README.md) and [art-studio](sensing-render/art-studio/README.md).

## Evaluate an agent

`benchmark/suite.json` lists the benchmark tasks and the agent to test. Set your model in it, then run:

```sh
ars eval run examples/benchmark/suite.json --output <dir>
```

`--dry-run` replays the scripted experts instead of calling the agent. `--plumbing-only` only checks the setup.

## Measure the speed of an example

An example can have a `perf.py` that tells the performance runner what to measure.

```sh
../venv-ars/bin/python -I tools/dev/perf_guard.py showcases --repo . --example <dir>
```

```python
from pathlib import Path

PERF_SPEC = {
    "renderer": "ovrtx_reference",   # required: ovrtx_reference | ovrtx_fast | nyx_reference | nyx_fast | newton_warp
    "sim_seconds": 5.0,              # required: simulated time, above 0 and at most 60
    "fallback_renderer": "nyx_fast", # used when the first renderer is not available
    "warmup_steps": 10,              # steps before the timing starts
    "render_frames": 10,             # frames in the median
    "render_warmup": 2,              # frames before the timing starts
    "width": 640,
    "height": 480,
    "use_cuda_graph": None,          # None: chosen from the scene
    "options": {},                   # renderer options such as spp
    "camera": None,                  # {"eye": [...], "target": [...], "up": [0, 0, 1]}; None: the camera of the scene
    "appearance": None,              # path; None: appearance.json next to perf.py
    "per_step_timing": False,        # also report mean and p95 of a step
    "event_threshold_ms": None,      # slower steps count as one-off events, not as normal steps
    "event_label": "one_off_event",
}

def prepare(work_dir: Path, repo_root: Path) -> Path:
    """Build the scene inside work_dir and return the path of scene.json."""
    return Path(__file__).resolve().parent / "scene.json"

def setup_actions(execution):
    """Runs once after loading. May return a function step_action(step_index, dt)."""
    return None

def step_action(execution, step_index: int, dt: float) -> None:
    """Runs before each control step when setup_actions is missing."""
```

- Only `renderer` and `sim_seconds` are required. Without `prepare`, the runner loads `scene.json` next to `perf.py`.
- For several cases in one directory, define `PERF_CASES = ("water", "mpm")` and a dictionary `PERF_SPECS`.
- The runner uses one process per example. It reports the load time (`load_s`), the median step (`step_ms`), the median frame (`render_ms`) and the peak GPU memory (`peak_vram_mib`).

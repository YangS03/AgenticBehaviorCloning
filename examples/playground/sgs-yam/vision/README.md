# Cameras and render randomization

Camera setup and randomized rendering for image policies on the [YAM tasks](../README.md). Needs Linux and CUDA.

```bash
../venv-ars/bin/python examples/playground/sgs-yam/vision/sheet.py <task.json> <cache> <out> --trajectory <.../trajectories/trial-0>
../venv-ars/bin/python examples/playground/sgs-yam/vision/bench.py <task.json> <cache> [--worlds 1024]
```

| File | Content |
| --- | --- |
| `cameras.json` | Two cameras: the D405 at the wrist (224 × 126) and a fixed camera beside the robot |
| `render.json` | Ranges for `task.randomization.render` |
| `sheet.py` | Writes a sheet of randomized images, one per world |
| `bench.py` | Measures the time for physics and images |
| `validation_set.py` | Renders the same states with the training renderer and with Nyx |
| `gap_check.py` | Compares real and simulated images: KID, a real/sim classifier and nearest neighbours |

## What is randomized

- **Parts:** each part is red, white or black PLA, with small changes of the colour.
- **Table and background:** wood, laminate, rubber, cloth or concrete on the table, and an HDRI environment as background.
- **Light:** 8 groups of lamps with an elevation of 15 to 80° and a strength of 0.3 to 2.0.
- **Image:** exposure, saturation and white balance.
- **Second camera:** a new pose, with a field of view of 58 to 80°, in every episode. At least three corners of the board stay near the edges of the image. The camera stays 0.55 m or more from the shoulder, and the arm hides at most 30% of the board at the start.

The general code is in `src/ars/app/learning/cameras.py` and `src/ars/app/learning/render_randomization/`.

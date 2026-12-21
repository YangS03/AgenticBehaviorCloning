"""Four metal boxes on plates tilted 30 degrees: the surface materials decide which ones slide.

rubber_floor: rubber plate (sliding 1.0) holds a default box; ice_floor: ice plate (0.05) lets it slide; band_bottom /
band_top: a metal box (0.4) with a 1 cm rubber region at its bottom (holds) or at its top (slides).
"""
from pathlib import Path
import json

import numpy as np

from ars.base.contracts.scene.rules import resolve
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--samples", type=Path, help="write a recording for ars video")
    args = parser.parse_args()
    config, _ = load_project(HERE / "scene.json")
    execution = compile_scene(config, device=args.device, use_cuda_graph=False, cache=Path(args.cache))
    try:
        boxes = {b.name: resolve(execution.model.body_label, b.name) for b in config.bodies}
        start = execution.state_0.body_q.numpy()[:, :3].copy()
        samples = [execution.snapshot()] if args.samples else None
        for _ in range(args.steps):
            execution.step()
            if samples is not None and execution.step_count % 2 == 0:
                samples.append(execution.snapshot())
        if samples is not None:
            from ars.base.records.samples import write_samples
            write_samples(args.samples, samples)
        end = execution.state_0.body_q.numpy()[:, :3]
        print(json.dumps({name: round(float(np.linalg.norm(end[i] - start[i])), 4) for name, i in boxes.items()}))
    finally:
        execution.close()

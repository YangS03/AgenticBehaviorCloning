"""Panda polishes the marked area of a dull metal panel with a free polishing pad (the panda-wipe panel strokes)."""
from pathlib import Path
import importlib.util
import json

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent


def strokes():
    """The panel strokes of examples/cleaning/panda-wipe (grip the pad, lanes over the panel with a 2 N press)."""
    spec = importlib.util.spec_from_file_location("panda_wipe", HERE.parent / "panda-wipe" / "wipe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wipe


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=Path, help="write a recording for ars video")
    args = parser.parse_args()
    config, _ = load_project(HERE / "scene.json")
    execution = compile_scene(config, device=args.device, use_cuda_graph=False, cache=Path(args.cache))
    try:
        samples = [execution.snapshot()] if args.samples else None
        strokes()(execution, panel_only=True, samples=samples)
        if samples is not None:
            from ars.base.records.samples import write_samples
            samples.append(execution.snapshot())
            write_samples(args.samples, samples)
        row = effect(execution, "wiping").read()["surfaces"][0]
        table = execution.snapshot()["surface_state"]["panel"]["polish"]["gloss_at_least"]
        print(json.dumps(dict(row, gloss_at_least_50=table[50], gloss_at_least_80=table[80], steps=execution.step_count)))
    finally:
        execution.close()

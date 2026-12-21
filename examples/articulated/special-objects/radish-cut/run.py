"""Cut the radish with the example's contact-driven knife and record the episode."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from ars.base.records.samples import write_samples
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent


def run(ex, seed):
    rng = np.random.default_rng(seed)
    poses = [
        (float(x + rng.uniform(-0.003, 0.003)), float(rng.uniform(-0.45, 0.45))) for x in (-0.035, 0.0, 0.036)
    ]
    samples = [ex.snapshot()]
    previous = np.array([-0.025, 0.0, 0.10])
    previous_yaw = 0.0

    def move(target, yaw, steps, follow=None):
        nonlocal previous, previous_yaw
        for w in np.arange(1, steps + 1) / steps:
            p = (1 - w) * previous + w * np.asarray(target)
            a = ((1 - w) * previous_yaw + w * yaw) / 2
            quaternion = [0.0, 0.0, float(np.sin(a)), float(np.cos(a))]
            state = samples[-1]
            if follow and follow[0] in state["body_names"]:
                name, kerf = follow
                pose = state["body_q"][state["body_names"].index(name)]
                body = Rotation.from_quat(pose[3:])
                along, feed, normal = body.apply(kerf["axes"])
                origin = np.asarray(pose[:3]) + body.apply(kerf["origin"])
                p -= normal * np.dot(p - origin, normal)
                quaternion = Rotation.from_matrix(np.column_stack((-normal, along, -feed))).as_quat().tolist()
            ex.drag_rigid("knife", p.tolist(), quaternion)
            ex.step()
            samples.append(ex.snapshot())
        previous, previous_yaw = np.asarray(target), yaw

    for i, (x, yaw) in enumerate(poses):
        move([x, 0.0, 0.104], yaw, 30)
        follow = None
        if i == 0:
            move([x, 0.0, 0.065], yaw, 55)
            move([x, 0.0, 0.065], yaw, 12)
            print("halfway", samples[-1]["pieces"], flush=True)
            follow = ("radish", samples[-1]["kerfs"]["radish"][0])
            move([x, 0.0, 0.104], yaw, 35, follow)
        count = len(samples[-1]["pieces"]["radish"])
        move([x, 0.0, 0.035], yaw, 105, follow)
        if len(samples[-1]["pieces"]["radish"]) == count:
            # Maintain the downward load as the edge seats on the board.
            move([x, 0.0, 0.018], yaw, 30, follow)
            move([x, 0.0, 0.018], yaw, 15, follow)
        move([x, 0.0, 0.104], yaw, 40)
        print("stroke", i + 1, samples[-1]["pieces"], flush=True)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=394)
    args = parser.parse_args()
    config = load_project(HERE / "scene.json")[0]
    execution = compile_scene(
        config, device=args.device, use_cuda_graph=args.device != "cpu", cache=args.cache
    )
    samples = run(execution, args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    write_samples(args.out / "samples.npz", samples)
    print(json.dumps(samples[-1]["cut_history"]))

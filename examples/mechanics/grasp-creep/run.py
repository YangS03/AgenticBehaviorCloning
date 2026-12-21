"""Hold the initial tendon command and measure canister travel in the hand frame."""
from pathlib import Path

import numpy as np

from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene


def hold(execution):
    model, data = execution.solver.mj_model, execution.solver.mj_data
    hand = next(i for i in range(model.nbody) if model.body(i).name.endswith('_hand'))
    jar = next(i for i in range(model.nbody) if model.body(i).name.endswith('_canister'))

    def relative():
        return data.xmat[hand].reshape(3, 3).T @ (data.xpos[jar] - data.xpos[hand])

    execution.step()
    start = relative()
    travel = []
    for _ in range(round(5 * execution.config.control_hz)):
        execution.step()
        travel.append(np.linalg.norm(relative() - start))
    return np.array(travel) * 1000


if __name__ == '__main__':
    ctx = RunContext.create(task_id='grasp-creep', candidate_commit='0' * 40)
    config = load_project(Path(__file__).with_name('scene.json'))[0]
    scene = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache, checkpoints=True)
    try:
        scene.step(49)
        checkpoint = scene.capture_checkpoint()
        mm = hold(scene)
        scene.reset()
        scene.restore_checkpoint(checkpoint)
        np.testing.assert_array_equal(hold(scene), mm)
        print(f'Peak displacement {mm.max():.4f} mm, net rate {mm[-1] / 5:.4f} mm/s')
    finally:
        scene.close()

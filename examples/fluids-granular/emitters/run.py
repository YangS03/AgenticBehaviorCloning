"""Scripted valve opening and force-limited gripper closure."""
from pathlib import Path
import sys
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene


def drive(e, name, i):
    if name == 'tap':
        controls = {'handle': .8 if i < 67 else (.06 if i < 86 else 0.)}
    else:
        c = .021*max(0., min(i/18., 1., (63-i)/15.))
        controls = {'grip_l': c, 'grip_r': c}
    e.robots.set_actuator_controls('rig', controls)
    e.step()


if __name__ == '__main__':
    name = sys.argv[1]
    config, _ = load_project(Path(__file__).parent/name/'scene.json')
    e = compile_scene(config, device='cuda:0', use_cuda_graph=True, cache=Path(sys.argv[2]))
    try:
        for i in range(105):
            drive(e, name, i)
            if i % 10 == 4:
                print(i, e.snapshot()['particle_regions'], flush=True)
    finally:
        e.close()

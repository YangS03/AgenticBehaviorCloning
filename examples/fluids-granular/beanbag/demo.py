"""Parallel-jaw drag, compression and recovery, rim shaping or a free parcel load."""
import argparse
import os
from pathlib import Path


from ars.base.project.loading import load_project
from ars.base.tasks.particle_goals import beanbag_shape
from ars.base.contracts.physics.effects import effect
from ars.world.scene.compiler import compile_scene


def build(mode):
    scene, _ = load_project(Path(__file__).with_name(mode+'.json' if mode in ('seat','sack','pouch','drag','back') else 'scene.json'))
    return compile_scene(scene, device='cuda:0', use_cuda_graph=True, cache=Path(os.environ['ARS_CACHE_ROOT']),
                         checkpoints=False if mode == 'seat' else 'boundaries')


def step(e, mode, frame):
    t = frame / e.config.control_hz

    def ramp(a, b):
        return min(1, max(0, (t-a)/(b-a)))

    if mode == 'seat':
        if t < 1.8:
            z = float(e.state_0.body_q.numpy()[0,2])
            # Gravity compensation at rest, then reduce support without pressing down.
            target = max(z, .631+98.1/400-.32*ramp(.5,1.75))
            e.drag_body(e.model.body_label[0], (0.,0.,target), (0.,0.,0.,1.))
        elif frame == int(1.8*e.config.control_hz):
            e.release_body()
    else:
        press = squeeze = grip = travel = lower = 0.
        if mode == 'fluff':
            press = .318*(ramp(.35, 1.1)-ramp(1.7, 2.25))
            squeeze = .33075*(ramp(2.4, 3.15)-ramp(3.4, 4.15))
        elif mode == 'back':
            press = .439*(ramp(.25,1.1)-ramp(1.7,2.45))
        elif mode == 'pouch':
            lower = .526*ramp(.1,1.1)-.19*(ramp(1.6,2.4)-ramp(3.,3.7))-.16*ramp(4.,4.45)
            grip = .053*(ramp(1.1,1.6)-ramp(3.7,4.))
            travel = .04*ramp(2.4,3.)
        elif mode in ('drag', 'sack'):
            depth, close, lift, distance = (.228,.094,.066,.46) if mode == 'drag' else (.297,.06,.066,.034)
            lower = depth*ramp(.18,.88)-lift*ramp(1.5,1.92)-(depth-lift)*ramp(4.03,4.48)
            if mode == 'sack':
                lower += lift*ramp(3.1,3.7)
            grip = close*(ramp(.85,1.46)-ramp(3.77,4.06))
            travel = distance*ramp(1.9,3.68)
        e.robots.set_actuator_controls('rig', dict(press=press, north=squeeze, south=squeeze,
                                                  lower=lower, left=grip, right=grip, pull=travel))
    e.step()


def run(e, mode, capture=None):
    cloth = effect(e, 'cloth_uipc')
    penetration = leaks = 0
    for i in range({'back': 493, 'seat': 1920}.get(mode, 270)):
        step(e, mode, i)
        penetration = max(penetration, float(cloth.boundary.stats[0]))
        leaks = max(leaks, int(cloth.boundary.stats[1]))
        if capture and i % (e.config.control_hz // 20) == 0:
            capture(e.state_0)
        if i % 30 == 0:
            print(i, beanbag_shape(e.state_0.particle_q.numpy().tolist()), cloth.boundary.readout(cloth.positions), flush=True)
    print('peak penetration (m)', penetration, 'peak leaked samples', leaks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['drag', 'seat', 'back', 'fluff', 'sack', 'pouch'])
    parser.add_argument('--clip', type=Path)
    args = parser.parse_args()
    execution = build(args.mode)
    if args.clip:
        from film import movie
        with movie(execution, args.clip, args.mode) as write:
            run(execution, args.mode, write)
    else:
        run(execution, args.mode)
    execution.close()

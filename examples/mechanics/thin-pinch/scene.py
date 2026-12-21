"""Run with PYTHONPATH=src from the repository root."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from ars.world.robots.grasp import extract_object_geometry, introspect_hand, synthesize_grasps
from ars.world.robots.grasp.thin_motion import ThinSupport
from ars.world.robots.grasp.thin_pinch import synthesize_thin_pinch
from ars.world.robots.library.catalog import library_pack


def part(shape, thickness):
    h = thickness/2
    if shape == 'card':
        geoms = [f'type="box" size=".027 .043 {h}"']
    elif shape == 'coin':
        geoms = [f'type="cylinder" size=".022 {h}"']
    else:
        geoms = [f'type="box" size=".007 .003 {h}" pos="{.015*np.cos(a)} {.015*np.sin(a)} 0" euler="0 0 {a}"'
                 for a in np.arange(20)*np.pi/10]
    collision = ''.join(f'<geom {g} mass="{.015/len(geoms)}" friction=".45 .001 .0001"/>' for g in geoms)
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="radian"/><worldbody>'
                                       f'<body name="part" pos="0 0 {h}"><freejoint/>{collision}'
                                       '</body></worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return extract_object_geometry(m, d, 'part')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pack', choices=['leap-hand-right', 'wonik-allegro-right'])
    parser.add_argument('shape', choices=['coin', 'card', 'washer'])
    parser.add_argument('mm', type=float)
    parser.add_argument('scene', choices=['baseline', 'edge', 'wall', 'open'])
    parser.add_argument('--clip', type=Path)
    parser.add_argument("--props", type=Path)
    parser.add_argument("--azimuth", type=float, default=65)
    args = parser.parse_args()
    pack = library_pack(args.pack)
    xml = str(pack/json.loads((pack/'manifest.json').read_text())['entry'])
    model = mujoco.MjModel.from_xml_path(xml)
    sem = json.loads((pack/'semantics.json').read_text())
    obj = part(args.shape, args.mm/1000)
    if args.scene == 'baseline':
        result = synthesize_grasps(model, sem, obj, hand_model_xml=xml,
                                   constraints=dict(num_candidates=3, sim_verify=True, use_cache=False,
                                                    fingers=['thumb', 'index']))
        print([c['sim_check'] for c in result['candidates']])
        return
    support = ThinSupport(direction=(0, 1) if args.scene == 'wall' else (1, 0),
                          edge_m=max(obj.points_world[:, 0])+.002 if args.scene == 'edge' else None,
                          wall_m=-min(obj.points_world[:, 1])+.001 if args.scene == 'wall' else None)
    hand = introspect_hand(model, sem, model_xml=xml)
    for plan, world, result in synthesize_thin_pinch(model, hand, obj, support):
        print(plan.strategy, result, flush=True)
        if args.clip:
            from film import record
            record(model, world, plan, args)
        return
    print('No verified pinch')


if __name__ == '__main__':
    main()

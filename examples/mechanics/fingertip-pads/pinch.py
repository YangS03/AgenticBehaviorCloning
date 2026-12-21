"""Replay Station 4's uncached three-candidate test on a hand pack."""
import argparse
import json
from pathlib import Path
import runpy

import mujoco

from ars.world.robots.grasp import extract_object_geometry, introspect_hand, synthesize_grasps
from ars.world.robots.grasp.thin_motion import ThinSupport
from ars.world.robots.grasp.thin_pinch import synthesize_thin_pinch


def object_geometry(shape):
    if shape != 'needle':
        thin = Path(__file__).parents[1] / 'thin-pinch' / 'scene.py'
        return runpy.run_path(str(thin))['part'](shape, .0005 if shape == 'card' else .002)
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="needle" pos="0 0 .03"><freejoint/>'
        '<geom type="cylinder" size=".00055 .028" mass=".0005" friction="1.2 .005 .0001"/>'
        '</body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return extract_object_geometry(model, data, 'needle')


def trial(pack, shape, edge=False):
    xml = str((pack / json.loads((pack / 'manifest.json').read_text())['entry']).resolve())
    sem = json.loads((pack / 'semantics.json').read_text())
    fingers = ['F0', 'F1'] if pack.name == 'shadow-dexee' else ['thumb', 'index']
    model = mujoco.MjModel.from_xml_path(xml)
    obj = object_geometry(shape)
    if edge:
        hand = introspect_hand(model, sem, model_xml=xml)
        support = ThinSupport(edge_m=max(obj.points_world[:, 0]) + .002)
        hit = next(synthesize_thin_pinch(model, hand, obj, support, fingers=fingers), None)
        return dict(hand=pack.name, shape=shape, result=hit[2] if hit else None)
    result = synthesize_grasps(model, sem, obj,
                               hand_model_xml=xml, constraints=dict(num_candidates=3, sim_verify=True,
                                                                    use_cache=False, fingers=fingers))
    return dict(hand=pack.name, shape=shape, reason=result.get('reason'),
                checks=[c['sim_check'] for c in result['candidates']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', type=Path)
    parser.add_argument('shape', choices=['needle', 'coin', 'card'])
    parser.add_argument('--edge', action='store_true', help='try the staged table-edge pinch')
    args = parser.parse_args()
    print(json.dumps(trial(args.pack, args.shape, args.edge)))

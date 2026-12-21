"""Run a mounted part's checklist in a separate scene worker process (hidden `ars robots gripper-checklist`)."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path

from ars.app.evaluation.robots.playtest import Rig
from ars.world.robots.parts.playtest import scenarios as playtest_scenarios
from ars.base.contracts.robots.acceptance import REST_DEG, REST_M


def measured_row(check, passed, result):
    """One verification row; a failed one names the bounds it missed, with the measured values, as its reason."""
    row = dict(check=check, passed=passed, measurements=result)
    if not passed and result.get('failed'):
        row['reason'] = '; '.join(result['failed'])
    return row


def main(request):
    pack = Path(request['fixture'])
    scenario = request['scenario']
    if scenario == 'free_block':
        from ars.app.evaluation.robots.free_block import free_block
        from ars.base.project.loading import load_project
        from ars.world.robots.adapters.verified import scene_options
        cfg = request['config']
        manifest = Path(cfg['part'])/'manifest.json'
        folder = Path(request['output']).parent
        scene = dict(schema_version=1, solver='mujoco', control_hz=cfg['control_hz'], ground_height=-10,
                     contact_gap=0, bodies=[], robots=[dict(name='arm', pack=str(manifest),
                                                          source_root=cfg['source'], position=[0,0,0])])
        scene.update(scene_options(request['options'], cfg['control_hz']))
        path = folder/'scene.json'
        path.write_text(json.dumps(scene))
        result = free_block(load_project(path)[0], folder/'cache', None, 'cpu', options=request['options'])
        Path(request['output']).write_text(json.dumps([measured_row(request['check'], result['status'] == 'PASS', result)]))
        return
    run = getattr(playtest_scenarios, scenario)
    rows = []
    def rig_type(manifest, config, out, device, **kwargs):
        rig = Rig(manifest, config, out, device, physics_options=request['options'], **kwargs)
        if scenario == 'hold' and 'ground_height' in config:
            links = [i for i in rig.robot_bodies if config['prefix'] in rig.names[i]]
            def mounted_pose():
                data = rig.data()
                rot = Rotation.from_quat(data.xquat[links][:, [1, 2, 3, 0]])
                return rot[0].inv().apply(data.xpos[links] - data.xpos[links[0]]), rot[0].inv() * rot
            xyz, rotation = mounted_pose()
            rig.settle(.5)  # Load the suspension on the floor before the world-frame hold.
            final, orientation = mounted_pose()
            shift = float(np.linalg.norm(final - xyz, axis=1).max())
            angle = float(np.degrees((rotation.inv() * orientation).magnitude()).max())
            rows.append(dict(check=request['check'] + '.support_settle', passed=shift < REST_M and angle < REST_DEG,
                             displacement_m=shift, rotation_deg=angle))
        return rig
    result = run(pack / 'manifest.json', request['config'], Path(request['output']).parent / scenario,
                 'cpu', rig_type=rig_type, render=False)
    rows.append(measured_row(request['check'], result['passed'], result))
    Path(request['output']).write_text(json.dumps(rows, allow_nan=False))

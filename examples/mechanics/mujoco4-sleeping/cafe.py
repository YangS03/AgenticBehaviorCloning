"""Settle a crowded café and sweep the front sponge with the CR5A."""
import json
from pathlib import Path

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[3]
CAFE = ROOT / 'examples/cleaning/cafe-bar'
ARM = ROOT / 'content/robots/assemblies/dobot-cr5a-dh-ag95'
HIGH = np.array([-.076947, -.165155, -.988271, -.417359, 1.570796, -1.647743])
LOW = np.array([-.076947, -.105455, -1.292721, -.172609, 1.570796, -1.647743])


def scene(path):
    data = json.loads((CAFE / 'scene.json').read_text())
    del data['contaminated_surfaces']
    data['lighting']['environment']['hdr'] = str(ROOT / 'content/environments/lebombo_2k.hdr')
    data['solver_options'] = dict(sleep=True, deterministic='run_to_run')
    robot = data['robots'][0]
    manifest = ARM / 'manifest.json'
    robot.update(pack=str(manifest), source_root=str(ARM),
                 position=[-.56, 0., .43], initial_joints={f'joint{i+1}': q for i, q in enumerate(HIGH)})
    room, sponge, bottle = data['objects']
    for obj in (room, sponge, bottle):
        obj.update(pack=str(CAFE / obj['pack']), source_root=str(CAFE))
    data['objects'] = [room, dict(sponge, position=[-.06, -.11, .765])]
    for i in range(40):
        data['objects'].append(dict(bottle if i % 2 else sponge, name=f'prop{i}',
                                    position=[-.27 + .083*(i % 10), .035 + .076*(i//10), .84 if i % 2 else .77],
                                    quaternion=[0, 0, 0, 1]))
    path.write_text(json.dumps(data))
    return load_project(path)[0]


def sweep(e):
    pad = next(i for i, label in enumerate(e.model.body_label) if label.startswith('sponge/'))
    for i in range(180):
        q = HIGH + (LOW-HIGH)*np.clip(min(i-40, 170-i)/40, 0, 1)
        q[0] += .24*np.clip((i-85)/45, 0, 1)
        ctrl = {f'joint{k+1}_position': float(v) for k, v in enumerate(q)}
        ctrl['gripper__gripper_finger1_joint_position'] = .58
        e.robots.set_actuator_controls('arm', ctrl)
        e.step()
        if i % 2:yield e.state_0.body_q.numpy()[pad, :3].copy()


if __name__ == '__main__':
    from ars.base.records.artifacts import RunContext
    ctx = RunContext.create(task_id='sleep-cafe', candidate_commit='0'*40, repository=ROOT)
    e = compile_scene(scene(ctx.path/'scene.json'), device='cuda:0', use_cuda_graph=True, cache=ctx.cache)
    poses = list(sweep(e))
    print('Sponge travel (m)', np.linalg.norm(poses[-1]-poses[0]))
    e.close()

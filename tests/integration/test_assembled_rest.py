"""An assembled neutral arm inherits gravity compensation at rest and after motion."""
import json
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import newton
import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.world.robots.parts.compose import assemble
from ars.world.robots.library.authoring import import_urdf, publish
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]

ARM = """<mujoco model="neutral_arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <geom name="base_geom" type="cylinder" size="0.05 0.05" mass="2"/>
      <body name="link1" gravcomp="1" pos="0 0 0.1">
        <joint actuatorgravcomp="true" actuatorfrcrange="-100 100" name="j1" type="hinge" axis="0 0 1" range="-3 3" damping="2" armature="0.01"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0 0 0.3" size="0.03" mass="1"/>
        <body name="link2" gravcomp="1" pos="0 0 0.3">
          <joint actuatorgravcomp="true" actuatorfrcrange="-100 100" name="j2" type="hinge" axis="0 1 0" range="-2 2" damping="2" armature="0.01"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.025" mass="0.5"/>
          <body name="link3" gravcomp="1" pos="0.3 0 0">
            <joint actuatorgravcomp="true" actuatorfrcrange="-100 100" name="j3" type="hinge" axis="0 1 0" range="-2 2" damping="2" armature="0.01"/>
            <geom name="link3_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
            <site name="tool" pos="0.2 0 0" size="0.005"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="200" ctrlrange="-3 3"/>
    <position name="a2" joint="j2" kp="200" ctrlrange="-2 2"/>
    <position name="a3" joint="j3" kp="200" ctrlrange="-2 2"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0.4 0.6" ctrl="0 0.4 0.6"/>
  </keyframe>
</mujoco>"""

URDF = """<robot name="tiny">
<link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
<link name="tip"><inertial><mass value="1.123456789012345"/><inertia ixx="0.01" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.02 0.02 0.1"/></geometry></visual><collision><geometry><box size="0.02 0.02 0.1"/></geometry></collision></link>
<joint name="axis" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="2" velocity="1"/></joint>
</robot>"""


class AssembledRest(unittest.TestCase):
    def test_initial_and_moved_hold(self):
        ctx = RunContext.create(task_id='assembled-rest-r1', candidate_commit='0'*40, repository=ROOT)
        arm = publish(ctx.temporary/'arm', 'neutral-arm', ET.fromstring(ARM),
                      {'home': 'home',
                       'joint_groups': {'arm': ['j1', 'j2', 'j3']}, 'tcp': {'site': 'tool'},
                       'channels': {'arm': {'actuators': ['a1', 'a2', 'a3'], 'meaning': 'joint position servo'}}},
                      {'schema':'ars.robot-provenance.v1'})
        source = ctx.temporary/'gripper-source'
        source.mkdir()
        (source/'tiny.urdf').write_text(URDF)
        gripper = import_urdf(source, ctx.temporary/'gripper', name='gripper')
        manifest = json.loads(Path(gripper['manifest']).read_text())
        model = ET.parse(ctx.temporary/'gripper'/manifest['entry']).getroot()
        actuator = model.find('actuator/motor')
        actuator.tag = 'position'
        actuator.set('kp', '200'); actuator.set('kv', '20')
        semantics = json.loads((ctx.temporary/'gripper/semantics.json').read_text())
        gripper = publish(ctx.temporary/'servo-gripper', 'gripper', model, semantics,
                          {'schema':'ars.robot-provenance.v1'})
        mount = ctx.temporary/'mount.json'
        # The flange is the end of link3 (where the TCP site "tool" sits), cited as a designed body offset: a TCP site
        # given as the flange is replaced by the face derived along the last joint axis, which for this pitch joint is
        # the side of the capsule.
        mount.write_text(json.dumps({k:dict(value=v, source='neutral fixture dimensions', level='designed') for k,v in {
            'flange':{'body':'link3', 'position':[.2,0,0]}, 'position':[.15,0,0], 'quaternion':[0,0,0,1],
            'tcp_body':'tip', 'tcp_position':[0,0,.05]}.items()}))
        folder = ctx.temporary/'assembled'
        pack = Path(assemble(arm['manifest'], gripper['manifest'], mount, folder,
                             name='neutral-assembly', source_root=ctx.temporary, cache_root=ctx.cache)['manifest'])
        limits = json.loads((ROOT/'src/ars/agent_workflows_verified/rubric/thresholds.json').read_text())['PHY-02']
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        robot = dict(name='arm', pack=str(pack), pack_sha256=digest(pack), source_root=str(folder),
                     position=[0,0,1], quaternion=[0,0,0,1])
        config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100,
                                            substeps=2, solver_iterations=50, contact_gap=0, model_robots=[robot]))
        e = compile_scene(config, device=device, use_cuda_graph=device!='cpu', cache=ctx.cache)
        self.addCleanup(e.close)
        initial = e.state_0.body_q.numpy().copy()
        window = 2 * config.control_hz  # two-second actuator hold
        e.step(window)
        def measure(reference):
            final = e.state_0.body_q.numpy()
            drift = float(np.linalg.norm(final[:,:3]-reference[:,:3],axis=1).max())
            dots = np.abs(np.sum(reference[:,3:]*final[:,3:],axis=1))
            rotation = float(np.degrees(2*np.arccos(np.minimum(1.,dots))).max())
            self.assertLess(drift, limits['displacement_max_m'])
            self.assertLess(rotation, limits['rotation_max_deg'])
            return dict(displacement_mm=drift*1000, rotation_deg=rotation)
        results = {'initial':measure(initial)}
        targets = dict(a1=.3, a2=.2, a3=.3)
        e.robots.set_actuator_controls('arm', targets)
        e.step(1000)
        q = e.model.joint_q.numpy().copy()
        binding = e.model_bindings[0]
        for joint, actuator in zip(('j1','j2','j3'), targets):
            q[binding.coordinates[joint]] = targets[actuator]
        reference = e.model.state()
        newton.eval_fk(e.model, wp.array(q,dtype=float,device=e.model.device), e.model.joint_qd, reference)
        results['moved_pose'] = measure(reference.body_q.numpy())
        reached = e.state_0.body_q.numpy().copy()
        e.step(window)
        results['moved_hold'] = measure(reached)
        print('ASSEMBLED_REST', device, json.dumps(results), flush=True)


if __name__ == '__main__':
    unittest.main()

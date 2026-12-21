import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene


class RollerGraphTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'CUDA lane')
    def test_captured_roller_axes_follow_each_world(self):
        pack = Path(__file__).resolve().parents[2]/'content/robots/mobile_bases/clearpath-ridgeback/manifest.json'
        scene = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=[], control_hz=1000,
            substeps=2, model_robots=[dict(name='base', pack=str(pack), pack_sha256=digest(pack),
                                          source_root=str(pack.parent), base='physics')]))
        with tempfile.TemporaryDirectory() as tmp:
            e = compile_scene(scene, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=True,
                              num_worlds=2, cache=Path(tmp))
            self.addCleanup(e.close)
            for world, speed in enumerate((3., -3.)):
                drive = e.base_drives[world, 'base']
                e.robots.set_actuator_controls('base', dict.fromkeys(drive.motor, speed), world_id=world)
            e.step(24)
            self.assertGreater(e.steps_replayed, 0, e.capture_error)
            rollers = effect(e, 'roller_axes')
            addr, zero, worlds, joints, along, transverse, normal = rollers.values
            # state_1 holds the input to the final substep of the captured pair.
            phase = (e.state_1.joint_q.numpy()[addr] - zero)[:, None]
            expected = along + np.cos(phase)*transverse - np.sin(phase)*normal
            actual = rollers.rigid.mjw_model.jnt_axis.numpy()[worlds,joints]
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            self.assertGreater(np.max(np.abs(actual[worlds==0] - actual[worlds==1])), 1e-4)

"""Debug set_state base writes (app/runtime/control/set_state.py) on dynamic_planar, wheeled and legged bases: the
chassis lands on the requested pose, stays parked there, the wheel odometry follows the same planar move, and the
published state carries the set_state mark until a reset."""
import math
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

# Parked drift after the write, over one second (brake / zero-twist hold on flat ground); a legged base stands on its
# policy (test_legged_drive STAND_DRIFT_M / STAND_YAW_DEG).
HOLD_M, HOLD_DEG = .005, .5
LEGGED = dict(substeps=6, solver_iterations=20, mujoco_integrator='euler')


def wrap_deg(a):
    return (a + 180.) % 360. - 180.


class SetStateBaseTests(unittest.TestCase):
    def test_base_pose_write_parks_and_shifts_odometry(self):
        from ars.app.runtime.control import set_state
        repo = Path(__file__).resolve().parents[2]
        for name, mode, options, hold in [('stanford-tidybot-plus-plus', 'dynamic_planar', {}, (HOLD_M, HOLD_DEG)),
                                          ('agilex-bunker-mini-2', 'dynamic_planar', {}, (HOLD_M, HOLD_DEG)),
                                          ('agilex-tracer-v1', 'physics', {}, (HOLD_M, HOLD_DEG)),
                                          ('unitree-go1-loco', 'physics', LEGGED, (.02, 3.))]:
            with self.subTest(pack=name), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
                root = Path(tmp)
                pack = next((repo/'content/robots').glob(f'*/{name}/manifest.json'))
                ctx = RunContext.create(task_id='set_state_base', candidate_commit='0'*40, root=root/'data', cache=root/'cache')
                config = SceneConfig.from_dict(dict(dict(schema_version=1, bodies=[], solver='mujoco', control_hz=50, substeps=40,
                    model_robots=[dict(name='pilot', pack=str(pack), source_root=str(pack.parent),
                                       pack_sha256=digest(pack), base=mode)]), **options))
                execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache)
                service = CommandService(execution, ctx)
                binding = next(b for b in execution.model_bindings if b.instance == 'pilot')
                try:
                    service.advance_steps(25)
                    odometry = execution._odometry.get((0, 'pilot'))
                    if odometry is not None:
                        execution.robots.wheel_state((0, 'pilot'))
                        error0 = set_state.compose(set_state.inverse(odometry.copy()), set_state.base_pose(execution, binding))
                    target = dict(x=.6, y=-.4, yaw_deg=35.)
                    receipt = service.execute(dict(schema='ars.command.v1', request_id=uuid4().hex, generation=execution.generation,
                                                   name='set_state', payload=dict(instance='pilot', base=target)))
                    self.assertEqual(receipt['status'], 'APPLIED', receipt)
                    got = receipt['data']['base']
                    self.assertLess(math.hypot(got['x'] - target['x'], got['y'] - target['y']), 1e-4, got)
                    self.assertLess(abs(wrap_deg(got['yaw_deg'] - target['yaw_deg'])), .01, got)
                    self.assertEqual(service.explore.dirty['by'], 'set_state')
                    self.assertEqual([m['instance'] for m in service.publish_state()['set_state']], ['pilot'])
                    service.advance_steps(50)
                    x, y, yaw = set_state.base_pose(execution, binding)
                    self.assertLess(math.hypot(x - target['x'], y - target['y']), hold[0], (x, y))
                    self.assertLess(abs(wrap_deg(math.degrees(yaw) - target['yaw_deg'])), hold[1], yaw)
                    if odometry is not None:
                        # The encoder pose moved with the chassis: its offset from the true pose is what it was before.
                        execution.robots.wheel_state((0, 'pilot'))
                        error1 = set_state.compose(set_state.inverse(odometry.copy()), set_state.base_pose(execution, binding))
                        self.assertLess(math.hypot(*(error1[:2] - error0[:2])), HOLD_M, (error0, error1))
                        self.assertLess(abs(error1[2] - error0[2]), math.radians(HOLD_DEG), (error0, error1))
                    service.execute(dict(schema='ars.command.v1', request_id=uuid4().hex, generation=execution.generation,
                                         name='reset', payload={}))
                    self.assertNotIn('set_state', service.publish_state())
                finally:
                    service.close()
                    execution.close()


if __name__ == '__main__':
    unittest.main()

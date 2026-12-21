"""A bounded chassis contribution to IK is applied through simulated waypoints."""
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.world.robots.parts.compose import compose_tree
from ars.world.robots.tcp import TcpSolver
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene


class MobileIKTests(unittest.TestCase):
    def test_bounded_ik_and_executed_waypoint(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            work = Path(folder)
            ctx = RunContext.create(task_id='base_ik', candidate_commit='0'*40, root=work/'data', cache=work/'cache')
            root = dict(instance='chassis', part=dict(pack='content/robots/mobile_bases/agilex-bunker-pro-2'))
            edge = dict(parent='chassis', port='top_plate', child_port='base',
                        child=dict(instance='arm', part=dict(pack='content/robots/arms/kinova-gen3')))
            spec = dict(schema='ars.robot-composition.v1', name='mobile-gen3', root=root, edges=[edge])
            compose_tree(spec, work/'mobile-gen3', repo=repo, source_root=repo/'third_party/mujoco_menagerie',
                         cache_root=ctx.cache, control_hz=50)
            pack = work/'mobile-gen3/manifest.json'
            config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', control_hz=50,
                model_robots=[dict(name='pilot', pack=str(pack), source_root=str(pack.parent),
                                               pack_sha256=digest(pack), base='dynamic_planar')]))
            execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache)
            self.addCleanup(execution.close)
            service = CommandService(execution, ctx)
            self.addCleanup(service.close)
            def execute(name, **arguments):
                receipt = service.execute(dict(schema='ars.command.v1', request_id=uuid4().hex,
                    generation=execution.generation, name=name, payload=dict(instance='pilot', tcp='arm', **arguments)))
                self.assertEqual(receipt['status'], 'APPLIED', receipt)
                return receipt['data']
            def step(count, before_step, after_step):
                for i in (itertools.count() if count is None else range(count)):
                    reason = before_step(i)
                    if reason:return reason
                    service.advance_steps(1)
                    reason = after_step(i)
                    if reason:return reason
            service.motion_runner = step
            home = list(TcpSolver(execution,'pilot','arm').local.problem.home)
            base = dict(x=.2,y=0.,yaw_deg=0.)
            target = execute('robot_fk', q=home, base=base)['pose']
            options = dict(include_base=True, base_bounds={k:[v,v] for k,v in base.items()}, base_weight=2.)
            ik = execute('robot_ik', seed=home, target_pose_in_base=target, **options)
            self.assertEqual(ik['base'], base)
            self.assertTrue(ik['within_tolerance'], ik)
            self.assertEqual(execution.step_count, 0)
            moved = execute('robot_motion', waypoint=dict(pose=target, scene_avoidance=False), settle=True, **options)
            self.assertTrue(moved['waypoint']['reached'], moved)
            self.assertGreater(execution.step_count, 0)
            pose = execution.snapshot()['model_robots'][0]['base_pose']
            self.assertAlmostEqual(pose['x'], .2, delta=.01)

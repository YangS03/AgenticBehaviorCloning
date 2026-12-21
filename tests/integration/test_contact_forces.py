"""Neutral opposed surfaces: real solver forces, independent native reference and read-only lifecycle."""
import hashlib
import json
import subprocess
import os
import unittest
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.probes.contact_forces import contact_pairs, read_contact_forces
from ars.app.runtime.session.commands import CommandService

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class ContactForces(unittest.TestCase):
    def fixture(self, cone='elliptic', dim=3, *, contact=True, graph=False, checkpoints=False):
        ctx = RunContext.create(task_id='contact-forces', candidate_commit='0'*40, repository=Path(__file__).resolve().parents[2])
        source = ctx.temporary / 'source'
        source.mkdir()
        (source / 'neutral').mkdir()
        xml = source / 'neutral' / 'neutral.xml'
        xml.write_text(f'''<mujoco model="neutral"><option gravity="0 0 0"/>
          <default><geom friction=".8 .05 .02" condim="{dim}"/></default><worldbody>
          <geom name="left" type="box" pos="-.075 0 .5" size=".025 .2 .2"/>
          <geom name="right" type="box" pos=".075 0 .5" size=".025 .2 .2"/>
          <geom name="filtered" type="sphere" pos="0 0 .5" size=".06" contype="0" conaffinity="0"/>
          <body name="moving" pos="0 0 {'.5' if contact else '2'}"><freejoint name="root"/>
          <geom name="ball" type="sphere" size=".051" mass="1"/></body>
          </worldbody></mujoco>''')
        from ars.base.contracts.scene.repo import git_command
        git = git_command(source)
        subprocess.run([*git, 'init', '-q'], check=True)
        subprocess.run([*git, 'add', 'neutral/neutral.xml'], check=True)
        subprocess.run([*git, '-c', 'user.name=ars-test', '-c', 'user.email=test@invalid',
                        'commit', '-q', '-m', 'neutral fixture'], check=True)
        pack = ctx.temporary / 'pack'
        pack.mkdir()
        semantics = pack / 'semantics.json'
        semantics.write_text('{}\n')
        manifest = pack / 'manifest.json'
        manifest.write_text(json.dumps(dict(schema_version=2, id='neutral-contact', source='contact-test',
                            entry='neutral/neutral.xml', semantics='semantics.json',
                            semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest())))
        scene = ctx.temporary / 'scene.json'
        scene.write_text(json.dumps(dict(schema_version=1, bodies=[], solver='mujoco',
                         control_hz=100, substeps=2, solver_iterations=50, contact_gap=0.,
                         solver_options=dict(cone=cone), objects=[dict(name='neutral', pack=str(manifest),
                         pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), source_root=str(source),
                         position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])])))
        e = compile_scene(load_project(scene)[0], device=DEVICE, use_cuda_graph=graph, cache=ctx.cache, checkpoints=checkpoints)
        self.addCleanup(e.close)
        return e, ctx

    def read(self, e, limit=256):
        with e.read_state() as state:
            return read_contact_forces(e, state, max_contacts=limit)

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA Graph requires CUDA')
    def test_cuda_graph_read_is_current_and_read_only(self):
        e, _ = self.fixture(graph=True)
        self.assertTrue(e.captured, e.capture_error)
        self.assertFalse(self.read(e)['sample_valid'])
        e.step(1)
        self.assertGreater(e.steps_replayed, 0)
        before = (e.step_count, e.generation, e.steps_replayed, e.solver.mjw_data.ctrl.numpy().copy(),
                  e.state_0.joint_q.numpy().copy(), e.solver.mjw_data.efc.force.numpy().copy())
        result = self.read(e)
        self.assertTrue(result['sample_valid'], result)
        self.assertEqual(result['sample']['control_step'], 1)
        self.assertAlmostEqual(result['sample']['time_s'], .005)
        self.assertEqual(result['contact_count'], 2)
        import mujoco_warp
        reference = mujoco.MjData(e.solver.mj_model)
        mujoco_warp.get_data_into(reference, e.solver.mj_model, e.solver.mjw_data, 0)
        for row in result['contacts']:
            pair = [p['geom_index'] for p in row['shapes']]
            index, = [i for i, c in enumerate(reference.contact) if list(c.geom) == pair]
            force = np.zeros(6)
            mujoco.mj_contactForce(e.solver.mj_model, reference, index, force)
            frame = reference.contact[index].frame.reshape(3, 3)
            np.testing.assert_allclose(row['force_world_N'], force[:3] @ frame, rtol=2e-5, atol=1e-5)
        self.assertEqual((e.step_count, e.generation, e.steps_replayed), before[:3])
        np.testing.assert_array_equal(e.solver.mjw_data.ctrl.numpy(), before[3])
        np.testing.assert_array_equal(e.state_0.joint_q.numpy(), before[4])
        np.testing.assert_array_equal(e.solver.mjw_data.efc.force.numpy(), before[5])

    def test_native_reference_all_cones_and_dimensions(self):
        for cone in ('elliptic', 'pyramidal'):
            for dim in (1, 3, 4, 6):
                with self.subTest(cone=cone, dim=dim):
                    e, _ = self.fixture(cone, dim)
                    self.assertFalse(self.read(e)['sample_valid'])
                    e.step(1)
                    solver_ctrl = e.solver.mj_data.ctrl.copy() if e.solver.use_mujoco_cpu else e.solver.mjw_data.ctrl.numpy().copy()
                    before = (e.step_count, e.generation, e.state_0.joint_q.numpy().copy(), e.control.joint_f.numpy().copy())
                    data = self.read(e)
                    self.assertTrue(data['sample_valid'], data)
                    self.assertEqual(data['contact_count'], 2, data)
                    self.assertEqual(data['units']['force'], 'N')
                    self.assertAlmostEqual(data['sample']['time_s'], .005)
                    self.assertEqual(data['sample']['control_step'], 1)
                    self.assertEqual(data['sample']['substep'], 2)
                    s = e.solver
                    if s.use_mujoco_cpu:
                        reference = s.mj_data
                    else:
                        import mujoco_warp
                        reference = mujoco.MjData(s.mj_model)
                        mujoco_warp.get_data_into(reference, s.mj_model, s.mjw_data, 0)
                    normals = []
                    for row in data['contacts']:
                        self.assertGreater(row['force_normal_N'], 0.)
                        self.assertEqual(row['condim'], dim)
                        self.assertTrue(row['constraint_active'])
                        labels = [p['shape'] for p in row['shapes']]
                        self.assertFalse(any('filtered' in x for x in labels))
                        pair = [p['geom_index'] for p in row['shapes']]
                        refs = [i for i, c in enumerate(reference.contact) if list(c.geom) == pair]
                        self.assertEqual(len(refs), 1)
                        native = np.zeros(6)
                        mujoco.mj_contactForce(s.mj_model, reference, refs[0], native)
                        frame = reference.contact[refs[0]].frame.reshape(3, 3)
                        np.testing.assert_allclose(row['force_world_N'], native[:3] @ frame, rtol=2e-5, atol=1e-5)
                        np.testing.assert_allclose(row['torque_world_Nm'], native[3:] @ frame, rtol=2e-5, atol=1e-5)
                        np.testing.assert_allclose(row['point_world_m'], reference.contact[refs[0]].pos, atol=1e-6)
                        normals.append(row['normal_world'])
                        tangent = np.array(row['force_tangent_world_N'])
                        self.assertAlmostEqual(float(tangent @ np.array(row['normal_world'])), 0., delta=1e-5)
                        if dim > 1:
                            self.assertGreater(np.linalg.norm(tangent), 0.)
                    self.assertLess(np.dot(*normals), -.99)
                    limited = self.read(e, 1)
                    self.assertTrue(limited['truncated'])
                    self.assertFalse(limited['complete'])
                    self.assertEqual((limited['contact_count'], limited['returned_count']), (2, 1))
                    self.assertEqual((e.step_count, e.generation), before[:2])
                    np.testing.assert_array_equal(e.state_0.joint_q.numpy(), before[2])
                    np.testing.assert_array_equal(e.control.joint_f.numpy(), before[3])
                    np.testing.assert_array_equal(e.solver.mj_data.ctrl if e.solver.use_mujoco_cpu else e.solver.mjw_data.ctrl.numpy(), solver_ctrl)
                    e.reset()
                    reset = self.read(e)
                    self.assertFalse(reset['sample_valid'])
                    self.assertIsNone(reset['contact_count'])
                    self.assertEqual(reset['contacts'], [])

    def test_contact_time_waits_for_solved_samples_after_restore(self):
        e, _ = self.fixture(checkpoints='boundaries')
        e.restore_checkpoint(e.capture_checkpoint())
        goal = GoalEvaluator(Goal.parse(dict(kind='contact_time', subject='neutral/moving', lower=.005)))

        def evaluate():
            return goal(dict(time_s=e.sim_time, contact_pairs=contact_pairs(e)))

        self.assertEqual(e.step_count, 0)
        self.assertFalse(self.read(e)['sample_valid'])
        pending = evaluate()
        self.assertFalse(pending.success)
        self.assertNotIn('goal.value', pending.metrics)
        e.step(1)
        self.assertEqual(evaluate().metrics['goal.value'], 0.)
        e.step(1)
        self.assertTrue(evaluate().success)

    def test_no_contact_and_unrecorded_command(self):
        e, ctx = self.fixture(contact=False)
        e.step(1)
        service = CommandService(e, ctx)
        version = service.history.version
        result = service.execute(dict(schema='ars.command.v1', request_id='contacts', generation=e.generation,
                                      name='contact_forces', payload=dict(max_contacts=256)))
        self.assertEqual(result['status'], 'APPLIED', result)
        self.assertEqual(result['recording'], 'NOT_RECORDED')
        self.assertIsNone(result['sequence'])
        self.assertEqual(service.history.version, version)
        self.assertTrue(result['data']['sample_valid'])
        self.assertTrue(result['data']['complete'])
        self.assertEqual(result['data']['contact_count'], 0)


if __name__ == '__main__':
    unittest.main()

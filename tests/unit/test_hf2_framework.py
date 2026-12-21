"""Cited timesteps, import loss, UTF-8 provenance and soft-limit recovery."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco


class HF2Framework(unittest.TestCase):
    def test_declared_step_reaches_playtest_and_compiler(self):
        from ars.app.evaluation.robots.playtest import Rig
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene
        declaration = dict(substeps=10, reason='measured stability limit', source='fixture experiment')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'manifest.json'
            manifest.write_text('{"source":"local_robot"}', encoding='utf-8')
            captured = []
            def compile_probe(config, **kwargs):
                captured.append(config)
                raise InterruptedError('scene captured')
            with patch('ars.app.evaluation.robots.playtest.load_project', side_effect=lambda p: (json.loads(p.read_text(encoding='utf-8')), {})), patch('ars.app.evaluation.robots.playtest.compile_scene', side_effect=compile_probe):
                with self.assertRaisesRegex(InterruptedError, 'scene captured'):
                    Rig(manifest, {'physics_step': declaration}, root / 'rig', 'cpu', render=False)
            self.assertEqual(captured[0]['physics_step'], declaration)
            scene = dict(schema_version=1, bodies=[dict(name='probe', position=[0, 0, 1], half_extents=[.02]*3)],
                         solver='mujoco', control_hz=100, substeps=2)
            for declared, expected in (({}, 2), ({'physics_step': declaration}, 10)):
                config = SceneConfig.from_dict({**scene, **declared})
                self.assertEqual(config.substeps, expected)
                self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256, config.sha256)
                e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=root / 'cache')
                try:
                    with patch.object(e.solver, 'step', wraps=e.solver.step) as step:
                        e.step(1)
                    self.assertEqual(step.call_count, expected)
                    self.assertAlmostEqual(e.solver.mj_model.opt.timestep, .01 / expected)
                finally:
                    e.close()
            for reason in (None, ''):
                invalid = {**declaration, 'reason': reason}
                if reason is None:del invalid['reason']
                with self.assertRaisesRegex(ValueError, 'reason'):
                    SceneConfig.from_dict({**scene, 'physics_step': invalid})
            from ars.base.contracts.robots.playtest_config import read_config
            manifest.write_text(json.dumps({'physics_step': {'substeps': 10, 'source': 'fixture'}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'reason'):
                read_config(manifest)

    def test_tendon_equality_imports(self):  # Newton 1.9 imports tendon equalities (EqType.TENDON); 1.7 dropped them
        import newton
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.adapters.newton import add_model
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.xml'
            path.write_text('''<mujoco model="fixture"><worldbody><body name="link"><joint name="j" type="slide"/>
<geom type="sphere" size=".02"/></body></worldbody><tendon><fixed name="t"><joint joint="j" coef="1"/></fixed></tendon>
<equality><tendon tendon1="t"/></equality></mujoco>''', encoding='utf-8')
            prepared = NS(xml=path, ir=parse(path, {}, {}))
            builder = newton.ModelBuilder()
            add_model(builder, NS(name='arm', position=(0, 0, 0), quaternion=(0, 0, 0, 1)), prepared, 'mujoco')
            self.assertEqual(list(builder.custom_attributes['mujoco:equality_constraint_type'].values), [3])

    def test_non_ascii_provenance_under_legacy_encoding(self):
        import io
        from ars.world.robots.adapters.newton import _payload_gravcomp
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'provenance.json').write_text('{"source":"机器人 🤖"}', encoding='utf-8')
            native_open = io.open
            def legacy_open(file, mode='r', buffering=-1, encoding=None, *args, **kwargs):
                return native_open(file, mode, buffering, encoding or 'gbk', *args, **kwargs)
            with patch('pathlib.io.open', side_effect=legacy_open):
                _payload_gravcomp(NS(), NS(pack=root / 'manifest.json'), NS(ir=NS(source={'source': 'local_robot'})))

    def test_motion_from_gravity_loaded_soft_limit(self):
        from ars.app.runtime.control.robot_motion import run_motion
        model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><option timestep=".002"/>
<worldbody><body name="link"><joint name="j" axis="0 -1 0" range="0 1" damping="1" solreflimit=".02 1"/>
<geom type="sphere" pos=".1 0 0" size=".02" mass="1"/></body></worldbody></mujoco>''')
        data = mujoco.MjData(model)
        for _ in range(1000):mujoco.mj_step(model, data)
        measured = float(data.qpos[0])
        self.assertLess(measured, 0.)
        self.assertGreater(measured, -.005)
        writes = []
        def control(instance, values, **kwargs):
            self.assertGreaterEqual(values['a'], 0.)
            self.assertLessEqual(values['a'], 1.)
            writes.append(values['a'])
        e = NS(generation=0, step_count=0, fault=None, robots=NS(set_actuator_controls=control))
        def runner(count, before_step, after_step):
            for i in range(count):
                reason = before_step(i)
                if reason:return reason
                e.step_count += 1
                reason = after_step(i)
                if reason:return reason
        local = NS(problem=NS(joints=['j'], actuators=['a'], lower=[0.], upper=[1.]),
                   measured_joints=lambda: {'j': measured}, backend=NS(kin=NS(model=model)))
        service = NS(execution=e, running=False, checkpoints=False, motion_runner=runner,
                     _robot_read_solvers={('arm', 'default'): NS(local=local)}, _tcp_goals={},
                     interrupt_history=lambda _: None, history=NS(boundary=lambda _: None), pause=lambda _: None)
        command = NS(generation=0, payload=dict(instance='arm', tcp='default', targets={'j': .01}, steps=10, max_step_delta={'j': .005}))
        result = run_motion(service, command)
        self.assertTrue(result['completed'], result)
        self.assertEqual(result['initial_q']['j'], measured)
        self.assertEqual(writes[-1], .01)
        self.assertTrue(all(abs(b-a) <= .005 for a,b in zip([measured]+writes, writes)))
        self.assertEqual(float(data.qpos[0]), measured)


if __name__ == '__main__':unittest.main()

"""Normal impact of a translating plate on a single layer of sand."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.base.records.checkpoint.store import read_checkpoint, write_checkpoint
from ars.world.scene.compiler import compile_scene
from test_particles_two_way import pack


def tool_scene(folder, dynamic, hz):
    joint = '<joint name="slide" type="slide" axis="0 0 1" armature=".001"/>' if dynamic else ''
    xml = f'''<mujoco model="tool"><compiler fusestatic="false"/><worldbody><body name="plate" pos="0 0 .1">
      {joint}<geom name="face" type="box" size=".03 .03 .002" mass=".004"/>
      </body></worldbody><keyframe><key name="home"/></keyframe></mujoco>'''
    particles = [dict(name='bed', material='sand', spacing_m=.005,
                      fill=dict(region=[[-.02,-.02,.104],[.02,.02,.109]], volume_ml=8.))]
    path = folder / 'scene.json'
    path.write_text(json.dumps(dict(schema_version=1, solver='mujoco', gravity=0., control_hz=hz, bodies=[], substeps=2,
                         robots=[pack(folder, 'tool', xml)], particles=particles,
                         particle_options=dict(coupling='two_way', min_rtf=.01))))
    return path


def impact(folder, dynamic, hz):
    scene, _ = load_project(tool_scene(folder, dynamic, hz))
    e = compile_scene(scene, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
    try:
        mass = e.model.particle_mass.numpy()
        speed = .15
        # A fixed plate in its translating frame represents prescribed motion exactly at zero gravity.
        initial_bed_speed = 0. if dynamic else -speed
        velocity = e.state_0.particle_qd.numpy()
        velocity[:, 2] = initial_bed_speed
        e.state_0.particle_qd.assign(velocity)
        if dynamic:
            e.state_0.joint_qd.assign([speed])
        b = next(i for i, label in enumerate(e.model.body_label) if label.endswith('/plate'))
        impulse = 0.

        def record(state, dt):
            nonlocal impulse
            impulse += e.solver.feed.array.numpy()[b, 2] * dt

        e._after_substep_hooks += (record,)
        e.step(round(.1 * hz))
        impulse += e.solver.feed.impulse.numpy()[b, 2]
        grains = np.dot(mass, e.state_0.particle_qd.numpy()[:, 2] - initial_bed_speed)
        # Inelastic normal impulse = closing speed times reduced mass, including the slider armature.
        tool_mass = .004 + .001
        analytic = speed / (1 / mass.sum() + (1 / tool_mass if dynamic else 0.))
        rigid_impulse = tool_mass * (speed - e.state_0.body_qd.numpy()[b, 2]) if dynamic else -impulse
        return float(analytic), float(grains), float(-impulse), float(rigid_impulse)
    finally:
        e.close()


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda'), 'CUDA MPM')
class LinkImpact(unittest.TestCase):
    def test_granular_bed_impulse(self):
        for dynamic in (False, True):
            for hz in (120, 240):
                with self.subTest(dynamic=dynamic, hz=hz), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
                    expected, grains, reaction, rigid = impact(Path(tmp), dynamic, hz)
                    print(f'dynamic={dynamic} hz={hz} analytic={expected:g} grains={grains:g} tool={reaction:g} rigid={rigid:g}')
                    np.testing.assert_allclose([grains, reaction, rigid], expected, rtol=.05)


class LinkCheckpoint(unittest.TestCase):
    def test_loaded_slider_replays_with_detent(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            path = tool_scene(Path(tmp), True, 120)
            raw = json.loads(path.read_text())
            raw['passive_forces'] = dict(detents=[dict(joint='rig/slide', pitch=.01, peak=.01)])
            path.write_text(json.dumps(raw))
            config, _ = load_project(path)
            def build():
                ex = compile_scene(config, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                                   use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']),
                                   checkpoints='boundaries')
                self.addCleanup(ex.close)
                return ex

            e = build()
            e.state_0.joint_qd.assign([.15])
            e.step(2)
            ctx = RunContext.create(task_id='slider-replay', candidate_commit='0'*40, root=Path(tmp)/'runs')
            receipt = write_checkpoint(ctx, e.capture_checkpoint(), transaction_id='impact', branch='main', parent=None)
            e.step(2)
            cold = build()
            saved, _ = read_checkpoint(receipt['path'])
            cold.restore_checkpoint(saved)
            cold.step(2)
            np.testing.assert_array_equal(cold.state_0.particle_q.numpy(), e.state_0.particle_q.numpy())
            np.testing.assert_array_equal(cold.state_0.joint_qd.numpy(), e.state_0.joint_qd.numpy())

    def test_isolated_impact_conserves_frame_momentum(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            scene, _ = load_project(tool_scene(Path(tmp), True, 120))
            e = compile_scene(scene, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                              use_cuda_graph=False, cache=Path(os.environ['ARS_CACHE_ROOT']))
            self.addCleanup(e.close)
            e.state_0.joint_qd.assign([.15])
            # 4 g slider and 1 g joint armature, gravity off and no actuator.
            initial = .005 * .15
            mass = e.model.particle_mass.numpy()
            for _ in range(6):
                e.step()
                slider = .005 * float(e.state_0.joint_qd.numpy()[0])
                bed = float(mass @ e.state_0.particle_qd.numpy()[:, 2])
                self.assertAlmostEqual(slider + bed, initial, delta=.01 * initial)

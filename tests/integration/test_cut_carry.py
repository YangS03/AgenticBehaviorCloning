"""Control-boundary cuts with a draping towel and with two-way water."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.base.contracts.physics.effects import effect
from ars.world.scene.compiler import compile_scene

BASE = Path(__file__).resolve().parents[2] / 'examples/articulated/special-objects/radish-cut'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class CutCarry(unittest.TestCase):
    def build(self, *, height=.034, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        scene = json.loads((BASE / 'scene.json').read_text())
        scene['cuttables'][0]['surface']['root'] = str(BASE)
        scene['bodies'][0]['position'][1] = .18
        scene['cuttables'][0]['position'][2] = height
        scene.update(settings)
        path = Path(tmp.name) / 'scene.json'
        path.write_text(json.dumps(scene))
        ex = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False,
                           cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)))
        self.addCleanup(ex.close)
        return ex

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'libuipc requires CUDA')
    def test_cut_clear_of_towel(self):
        e = self.build(cloth_uipc=dict(auto_colliders=False, colliders=[dict(body='knife')],
                                       cloths=[dict(name='towel', position=[.4, 0., .05],
                                                    size=[.08, .08], cells=[4, 4])]))
        e.step(2)
        e._rebuild(e.geometry.divide('radish', [1., 0., 0.], .06))
        cloth = effect(e, 'cloth_uipc')
        pieces = [e.ids[name] for name in e.geometry.parts]
        self.assertEqual(len(pieces), 2)
        self.assertFalse(any(p.body in pieces for p in cloth.proxies))
        for _ in range(30):
            e.step()
            velocity = e.state_0.body_qd.numpy()[pieces]
            self.assertTrue(np.isfinite(velocity).all())
            self.assertLess(np.linalg.norm(velocity[:, :3], axis=1).max(), .5)
            np.testing.assert_array_equal(cloth.wrench[pieces], 0.)

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'libuipc requires CUDA')
    def test_towel_contacts_both_fragments(self):
        e = self.build(cloth_uipc=dict(cloths=[dict(name='towel', position=[-.058,-.018,.085],
                                                    size=[.085,.036], cells=[10,4])],
                                       auto_colliders=False, colliders=[dict(body='radish')]))
        e.step(2)
        old = effect(e, 'cloth_uipc')
        x, v = old.positions.copy(), old.velocities.copy()
        import uipc.builtin as builtin
        native_v = old.cloth_slots[0].geometry().vertices().find(builtin.velocity).view().copy()
        self.assertLess(v[:, 2].max(), 0)
        e._rebuild(e.geometry.divide('radish', [1.,0.,0.], .06))
        cloth = effect(e, 'cloth_uipc')
        np.testing.assert_array_equal(cloth.positions, x)
        np.testing.assert_array_equal(cloth.velocities, v)
        np.testing.assert_array_equal(cloth._read_cloth(), x)
        np.testing.assert_array_equal(cloth.cloth_slots[0].geometry().vertices().find(builtin.velocity).view(), native_v)
        e.scene_snapshots()
        checkpoint = e.capture_checkpoint()
        loads = []
        for _ in range(10):
            e.step()
            loads.append(cloth.wrench[[e.ids[n] for n in e.geometry.parts], 2].copy())
        self.assertTrue((np.min(loads, axis=0) < -.0001).all(), loads)
        self.assertGreater(cloth.positions[:, 2].mean(), .035)
        e.reset()
        e.restore_checkpoint(checkpoint)
        restored = effect(e, 'cloth_uipc')
        np.testing.assert_array_equal(restored.positions, x)
        np.testing.assert_array_equal(restored.velocities, v)
        e.step()
        self.assertLess(restored.positions[:, 2].mean(), x[:, 2].mean())

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'surface fluid runs on CUDA')
    def test_surface_layer_and_emitted_span_survive_split(self):
        latte = BASE.parents[2] / 'fluids-granular/latte-art'
        rig = dict(name='rig', pack=str(latte/'manifest.json'), source_root=str(latte),
                   position=[.4,0,0])
        layer = dict(name='crema', container='rig/cup', initial_ml=60, vel_n=32, dye_n=64)
        e = self.build(robots=[rig], particles=[
            dict(name='water', material='water', spacing_m=.004,
                 fill=dict(volume_ml=4, region=[[.388,-.012,.05],[.412,.012,.069]])),
            dict(name='jet', material='milk', spacing_m=.004,
                 fill=dict(volume_ml=3, emitter=dict(pos=[.4,0,.068], radius_m=.006, flow_ml_s=8)))],
            particle_options=dict(coupling='two_way', surface_fluids=[layer], min_rtf=.001))
        e.step(12)
        system = e.solver.surface_fluids
        spans = list(e.particle_spans)
        arrays = {k: a.numpy().copy() for k, a in system.checkpoint_arrays().items()}
        snap = system.snapshot()
        self.assertGreater(snap['crema']['absorbed_ml'], 0.)
        flags = e.model.particle_flags.numpy()
        e._rebuild(e.geometry.divide('radish', [1.,0.,0.], .06))
        self.assertEqual(list(e.particle_spans), spans)
        self.assertEqual(e.solver.surface_fluids.snapshot(), snap)
        np.testing.assert_array_equal(e.model.particle_flags.numpy(), flags)
        for k, a in e.solver.surface_fluids.checkpoint_arrays().items():
            np.testing.assert_array_equal(a.numpy(), arrays[k])
        e.step()

    def test_deposited_liquid_survives_split(self):
        e = self.build(particles=[dict(name='milk', material='milk', spacing_m=.004,
                      fill=dict(volume_ml=4, region=[[.08,-.012,.021],[.104,.012,.043]]))],
                      particle_options=dict(coupling='two_way', min_rtf=.001),
                      contaminated_surfaces=[dict(name='stain', shape='board', mask=0., tools=[],
                          liquids=[dict(particle='milk', mode='deposit')])])
        e.step(12)

        def arrays():
            field = next(iter(effect(e, 'wiping').fields.values()))
            return {**e.solver.lifecycle.checkpoint_arrays(), 'texel_volume': field.absorbed_vol,
                    'mask': field.wipe_atlas.mask, 'color': field.color_array}

        before = {k: v.numpy().copy() for k, v in arrays().items()}
        self.assertGreater(before['texel_volume'].sum(), 0.)
        e._rebuild(e.geometry.divide('radish', [1.,0.,0.], .06))
        for name, value in arrays().items():
            np.testing.assert_array_equal(value.numpy(), before[name], err_msg=name)

    def test_water_split_and_checkpoint(self):
        walls = [dict(name='floor', kind='box', position=[0,0,.006], half_extents=[.105,.049,.006])]
        for axis, radius, half in ((0,.1,[.005,.049,.04]), (1,.044,[.105,.005,.04])):
            for sign in (-1,1):
                pos = [0,0,.04]
                pos[axis] = radius * sign
                walls.append(dict(name=f'wall_{axis}_{len(walls)}', kind='box', position=pos, half_extents=half))
        e = self.build(height=.11, statics=walls, particles=[dict(name='water', material='water', spacing_m=.006, fill=dict(
            volume_ml=260, region=[[-.088,-.033,.018],[.088,.033,.048]]))],
            particle_options=dict(coupling='two_way', min_rtf=.001))
        e.scene_snapshots()
        e.step()
        x, v = e.state_0.particle_q.numpy(), e.state_0.particle_qd.numpy()
        masses = e.model.particle_mass.numpy()
        e._rebuild(e.geometry.divide('radish', [1.,0.,0.], .06))
        np.testing.assert_array_equal(e.state_0.particle_q.numpy(), x)
        np.testing.assert_array_equal(e.state_0.particle_qd.numpy(), v)
        np.testing.assert_array_equal(e.model.particle_mass.numpy(), masses)
        e.scene_snapshots()
        point = e.capture_checkpoint()
        upward = {n: 0. for n in e.geometry.parts}
        for _ in range(12):
            e.step()
            for name, load in e.solver.particle_forces().items():
                if name in upward:
                    upward[name] = max(upward[name], load[2])
        final_water = e.state_0.particle_q.numpy().copy()
        final_velocity = e.state_0.particle_qd.numpy().copy()
        self.assertGreater(min(upward.values()), 0., upward)
        for name in upward:
            self.assertLess(e.state_0.body_q.numpy()[e.ids[name], 2], .05)
        e.reset()
        e.restore_checkpoint(point)
        self.assertEqual(len(e.geometry.parts), 2)
        np.testing.assert_array_equal(e.state_0.particle_q.numpy(), x)
        np.testing.assert_array_equal(e.state_0.particle_qd.numpy(), v)
        e.step(12)
        np.testing.assert_array_equal(e.state_0.particle_q.numpy(), final_water)
        np.testing.assert_array_equal(e.state_0.particle_qd.numpy(), final_velocity)

    def test_split_preserves_plume_and_heater(self):
        e = self.build(gas=dict(position=[0., 0., .2], rate_hz=100., lifetime_s=1.,
                                rise_m_s=.1, diffusion_m2_s=0.),
                       thermal=dict(nodes=[dict(name='knife', initial_k=300.,
                                                capacity_j_k=1., power_w=10.)]))
        e.step(5)
        before = e.snapshot()
        self.assertGreater(before['gas']['emitted'], 0)
        self.assertGreater(before['temperature_k']['knife'], 300.)
        e._rebuild(e.geometry.divide('radish', [1., 0., 0.], .06))
        after = e.snapshot()
        self.assertEqual((after['gas']['emitted'], after['temperature_k']['knife']),
                         (before['gas']['emitted'], before['temperature_k']['knife']))

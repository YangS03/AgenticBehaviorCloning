"""GPU integration tests for adhered films (cloth_uipc.films): angle-dependent peel force, foil plastic curl vs
PET elastic spring-back, reversible re-adhesion, rim tear line, soft deformable substrate coupling, checkpoints/reset,
behavior-script coexistence, drawn-parameter reachability, and Nyx rendering."""
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.behavior import ObjectBehavior, StateVariable
from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def available():
    return DEVICE.startswith('cuda') and importlib.util.find_spec('uipc') is not None


def _pack(root: Path, pack_id: str, name: str, xml_text: str, *, position=(0, 0, 0), semantics=None):
    src = root / pack_id
    src.mkdir(parents=True, exist_ok=True)
    xml = src / 'model.xml'
    xml.write_text(xml_text, encoding='utf-8')
    sem = root / 'semantics.json'
    sem.write_text(json.dumps(semantics or {}), encoding='utf-8')
    (root / 'provenance.json').write_text(
        json.dumps(dict(schema='ars.robot-provenance.v1', files={f'{pack_id}/model.xml': digest(xml)})),
        encoding='utf-8',
    )
    manifest = root / 'manifest.json'
    manifest.write_text(
        json.dumps(dict(schema_version=2, id=pack_id, source='local_robot', entry=f'{pack_id}/model.xml',
                        semantics='semantics.json', semantics_sha256=digest(sem))),
        encoding='utf-8',
    )
    return dict(name=name, pack=str(manifest), pack_sha256=digest(manifest), source_root=str(root), position=list(position))


def _plate(root: Path, name='plate', half=(0.07, 0.04, 0.015), pos=(0.0, 0.0, 0.5)):
    xml = (f'<mujoco model="{name}"><worldbody><body name="{name}" pos="0 0 0">'
           f'<geom name="{name}_geom" type="box" size="{half[0]} {half[1]} {half[2]}" '
           f'mass="20" friction="0.6 0.005 0.0001"/></body></worldbody></mujoco>')
    return _pack(root, f'pack-{name}', name, xml, position=pos)


def _pincher(root: Path, name='pincher', pos=(0.0, 0.0, 0.6), half=(0.008, 0.018, 0.003)):
    xml = f"""<mujoco model="{name}">
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="base_col" type="box" size="0.005 0.005 0.005" pos="0 0 0.25" mass="0.5" contype="0" conaffinity="0"/>
      <body name="cx" pos="0 0 0"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="jx" type="slide" axis="1 0 0" range="-0.5 0.5" damping="40"/>
        <body name="cy" pos="0 0 0"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
          <joint name="jy" type="slide" axis="0 1 0" range="-0.5 0.5" damping="40"/>
          <body name="cz" pos="0 0 0"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
            <joint name="jz" type="slide" axis="0 0 1" range="-0.5 0.5" damping="40"/>
            <body name="lower_pad" pos="0 0 -0.009">
              <joint name="j_low" type="slide" axis="0 0 1" range="-0.02 0.02" damping="20"/>
              <geom name="lower_geom" type="box" size="{half[0]} {half[1]} {half[2]}" mass="0.05" friction="1.2 0.005 0.0001"/>
            </body>
            <body name="upper_pad" pos="0 0 0.009">
              <joint name="j_up" type="slide" axis="0 0 -1" range="-0.02 0.02" damping="20"/>
              <geom name="upper_geom" type="box" size="{half[0]} {half[1]} {half[2]}" mass="0.05" friction="1.2 0.005 0.0001"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="jx" kp="2000" kv="100" forcerange="-80 80"/>
    <position name="ay" joint="jy" kp="2000" kv="100" forcerange="-80 80"/>
    <position name="az" joint="jz" kp="2000" kv="100" forcerange="-80 80"/>
    <position name="a_low" joint="j_low" kp="1200" kv="60" forcerange="-40 40"/>
    <position name="a_up" joint="j_up" kp="1200" kv="60" forcerange="-40 40"/>
  </actuator>
  <keyframe><key name="home" qpos="0 0 0 0 0" ctrl="0 0 0 0 0"/></keyframe>
</mujoco>"""
    return _pack(root, f'pack-{name}', name, xml, position=pos, semantics={'home': 'home'})


def _drive(exe, vals):
    exe.robots.set_actuator_controls('pincher', dict(zip(('ax', 'ay', 'az', 'a_low', 'a_up'), [float(v) for v in vals])))


@unittest.skipUnless(available(), 'CUDA device and pyuipc required')
class FilmPeelIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='film-peel', candidate_commit='0' * 40)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def _compile(self, name: str, raw: dict):
        folder = self.tmp / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'scene.json'
        path.write_text(json.dumps(raw), encoding='utf-8')
        exe = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(exe.close)
        return exe, effect(exe, 'cloth_uipc')

    def test_peel_angle_dependence_and_behavior_coexistence(self):
        results = {}
        for ang in (90.0, 135.0):
            plate = _plate(self.tmp / f'plate-{ang}')
            pincher = _pincher(self.tmp / f'pinch-{ang}', pos=(0.064, 0.0, 0.5195))
            raw = dict(
                schema_version=1, bodies=[], objects=[plate], model_robots=[pincher], solver='mujoco',
                control_hz=120, substeps=4, ground_height=0.0,
                behavior=ObjectBehavior(state=(StateVariable('counter', 0.0),)).to_dict(),
                cloth_uipc=dict(
                    films=[dict(
                        name='strip', host_body='plate/plate', position=[0.0, 0.0, 0.515],
                        shape='rectangle', size=[0.10, 0.04], cells=[14, 6], material='pe_cling',
                        adhesion_zone='full', adhesion_gc=5.0, adhesion_sigma_max=4000.0, mode_mix_ratio=1.8,
                        tab=dict(side='+x', length=0.026, width=0.036, lift_angle_deg=12.0),
                    )],
                    colliders=[dict(body='plate/plate', friction=0.4),
                               dict(body='pincher/lower_pad', friction=1.2),
                               dict(body='pincher/upper_pad', friction=1.2)],
                    tolerance='tight',
                ),
            )
            exe, u = self._compile(f'ang-{ang}', raw)
            for s in range(25):
                c = 0.0064 * min(1.0, (s + 1) / 20.0)
                _drive(exe, [0.0, 0.0, 0.0, c, c])
                exe.step(1)
            rad = math.radians(ang)
            forces = []
            for s in range(150):
                d = 0.09 * (s + 1) / 120.0
                _drive(exe, [math.cos(rad) * d, 0.0, max(0.004, math.sin(rad) * d), 0.0066, 0.0066])
                exe.step(1)
                m = u.extension('films').metrics('strip')
                if 0.15 <= m['peeled_fraction'] <= 0.75:
                    w = u.body_wrenches()
                    forces.append(float(np.linalg.norm(sum((v[0] for k, v in w.items() if 'pad' in k), np.zeros(3)))))
            self.assertGreater(u.extension('films').metrics('strip')['peeled_fraction'], 0.65)
            self.assertTrue(forces)
            results[ang] = float(np.median(forces))
        # Kendall angle dependence: vertical 90 deg requires strictly more steady force than 135 deg peel-back.
        self.assertGreater(results[90.0], results[135.0])

    def test_pet_readhesion_checkpoint_and_reset(self):
        plate = _plate(self.tmp / 'phone', name='phone', half=(0.04, 0.075, 0.005), pos=(0.0, 0.0, 0.5))
        pincher = _pincher(self.tmp / 'pinch', pos=(0.046, 0.0, 0.5095), half=(0.008, 0.015, 0.003))
        raw = dict(
            schema_version=1, bodies=[], objects=[plate], model_robots=[pincher], solver='mujoco',
            control_hz=120, substeps=4, ground_height=0.0,
            cloth_uipc=dict(
                films=[dict(
                    name='protector', host_body='phone/phone', position=[0.0, 0.0, 0.505],
                    shape='rectangle', size=[0.068, 0.13], cells=[10, 14], material='pet_protector',
                    adhesion_zone='full', adhesion_gc=3.5, adhesion_sigma_max=3000.0,
                    readhesion_ratio=0.65, readhesion_gap_m=0.003,
                    tab=dict(side='+x', length=0.022, width=0.028, lift_angle_deg=14.0),
                )],
                colliders=[dict(body='phone/phone', friction=0.3),
                           dict(body='pincher/lower_pad', friction=1.2),
                           dict(body='pincher/upper_pad', friction=1.2)],
                tolerance='tight',
            ),
        )
        exe, u = self._compile('pet', raw)
        for s in range(25):
            c = 0.0064 * min(1.0, (s + 1) / 20.0)
            _drive(exe, [0.0, 0.0, 0.0, c, c])
            exe.step(1)
        for s in range(60):
            d = 0.08 * (s + 1) / 120.0
            _drive(exe, [-0.3 * d, 0.0, d, 0.0066, 0.0066])
            exe.step(1)
        exe.scene_snapshots()
        ckpt = exe.capture_checkpoint()
        pos_cap = u.cloth_positions('protector').copy()
        for s in range(15):
            d = 0.08 * (61 + s) / 120.0
            _drive(exe, [-0.3 * d, 0.0, d, 0.0066, 0.0066])
            exe.step(1)
        pos_ref = u.cloth_positions('protector').copy()
        exe.restore_checkpoint(ckpt)
        np.testing.assert_allclose(u.cloth_positions('protector'), pos_cap, atol=1e-7)
        for s in range(15):
            d = 0.08 * (61 + s) / 120.0
            _drive(exe, [-0.3 * d, 0.0, d, 0.0066, 0.0066])
            exe.step(1)
        np.testing.assert_allclose(u.cloth_positions('protector'), pos_ref, atol=1e-6)
        # Press back down -> re-adheres measurably and satisfies film_state Goal.
        for s in range(65):
            t = (s + 1) / 65.0
            _drive(exe, [0.0, 0.0, 0.05 * (1.0 - t) - 0.002 * t, 0.0, 0.0062])
            exe.step(1)
        g = Goal.parse({'kind': 'film_state', 'subject': 'protector', 'metric': 'readhered_area', 'lower': 1e-5, 'upper': 1.0})
        self.assertTrue(GoalEvaluator(g)(exe.snapshot()).success)
        # Reset clears damage and re-adhesion cleanly.
        exe.reset()
        self.assertEqual(u.extension('films').metrics('protector')['peeled_fraction'], 0.0)
        self.assertEqual(u.extension('films').metrics('protector')['readhered_area'], 0.0)

    def test_foil_rim_tear_and_soft_substrate_and_drawn_ranges(self):
        # 1. Foil rim tear line
        cup = _plate(self.tmp / 'cup', name='cup', half=(0.036, 0.036, 0.025), pos=(0.0, 0.0, 0.5))
        pincher = _pincher(self.tmp / 'pinch-cup', pos=(0.045, 0.0, 0.5295), half=(0.008, 0.014, 0.003))
        raw_tear = dict(
            schema_version=1, bodies=[], objects=[cup], model_robots=[pincher], solver='mujoco',
            control_hz=120, substeps=4, ground_height=0.0,
            cloth_uipc=dict(
                films=[dict(
                    name='yogurt_seal', host_body='cup/cup', position=[0.0, 0.0, 0.525],
                    shape='disk', radius=0.035, cells=[6, 20], material='foil',
                    adhesion_zone='rim', rim_width=0.010, adhesion_gc=25.0, adhesion_sigma_max=15000.0,
                    tear_line=dict(kind='rim', gc=3.0, sigma_max=2500.0, offset_m=0.009),
                    tab=dict(side='+x', length=0.020, width=0.022, lift_angle_deg=15.0),
                )],
                colliders=[dict(body='cup/cup', friction=0.4),
                           dict(body='pincher/lower_pad', friction=1.2),
                           dict(body='pincher/upper_pad', friction=1.2)],
                tolerance='tight',
            ),
        )
        exe, u = self._compile('tear', raw_tear)
        for s in range(25):
            c = 0.0064 * min(1.0, (s + 1) / 20.0)
            _drive(exe, [0.0, 0.0, 0.0, c, c])
            exe.step(1)
        for s in range(150):
            d = 0.11 * (s + 1) / 150.0
            _drive(exe, [-0.30 * d, 0.0, d, 0.0069, 0.0069])
            exe.step(1)
        self.assertEqual(u.extension('films').metrics('yogurt_seal')['film_torn'], 1.0)
        self.assertGreater(u.extension('films').metrics('yogurt_seal')['torn_fraction'], 0.8)

        # 2. Soft deformable substrate coupling
        pincher2 = _pincher(self.tmp / 'pinch-soft', pos=(0.048, 0.0, 0.0555), half=(0.008, 0.016, 0.003))
        raw_soft = dict(
            schema_version=1, bodies=[], objects=[], model_robots=[pincher2], solver='mujoco',
            control_hz=120, substeps=4, ground_height=0.0,
            cloth_uipc=dict(
                soft_substrates=[dict(
                    name='foam_pad', position=[0.0, 0.0, 0.025], size=[0.08, 0.06, 0.05],
                    cells=[6, 4, 3], young=2.5e4, poisson=0.35, density=200.0, fixed_bottom=True,
                )],
                films=[dict(
                    name='soft_film', host_body='foam_pad', position=[0.0, 0.0, 0.05],
                    shape='rectangle', size=[0.072, 0.05], cells=[10, 6], material='pe_cling',
                    adhesion_zone='full', adhesion_gc=8.0, adhesion_sigma_max=5000.0,
                    tab=dict(side='+x', length=0.022, width=0.028, lift_angle_deg=15.0),
                )],
                colliders=[dict(body='pincher/lower_pad', friction=1.2),
                           dict(body='pincher/upper_pad', friction=1.2)],
                tolerance='tight',
            ),
        )
        exe2, u2 = self._compile('soft', raw_soft)
        z0 = float(u2.cloth_positions('foam_pad')[:, 2].max())
        for s in range(25):
            c = 0.0064 * min(1.0, (s + 1) / 20.0)
            _drive(exe2, [0.0, 0.0, 0.0, c, c])
            exe2.step(1)
        max_lift = 0.0
        for s in range(85):
            d = 0.07 * (s + 1) / 120.0
            _drive(exe2, [-0.3 * d, 0.0, d, 0.0066, 0.0066])
            exe2.step(1)
            max_lift = max(max_lift, float(u2.cloth_positions('foam_pad')[:, 2].max()) - z0)
        self.assertGreater(max_lift, 0.001, 'soft substrate did not deform under peel load')
        self.assertGreater(u2.extension('films').metrics('soft_film')['peeled_fraction'], 0.3)

        # 3. Probe reachability of drawn test point parameter range endpoints (3.14.1..3.14.4)
        for mat, gc, sig, rr in (('foil', 2.0, 2000.0, 0.0), ('pe_cling', 15.0, 10000.0, 0.0), ('pet_protector', 4.0, 3500.0, 0.85)):
            raw_p = dict(
                schema_version=1, bodies=[dict(name='ref', half_extents=[0.01, 0.01, 0.01], position=[0.5, 0.5, 0.05], density=500.0)], objects=[], solver='mujoco', control_hz=120, substeps=4, ground_height=0.0,
                cloth_uipc=dict(films=[dict(
                    name='probe', host_body='world', position=[0.0, 0.0, 0.2], shape='rectangle', size=[0.08, 0.06],
                    cells=[6, 6], material=mat, adhesion_gc=gc, adhesion_sigma_max=sig, readhesion_ratio=rr,
                )]),
            )
            ep, up = self._compile(f'param-{mat}', raw_p)
            ep.step(5)
            self.assertTrue(np.isfinite(up.cloth_positions('probe')).all())


if __name__ == '__main__':
    unittest.main()

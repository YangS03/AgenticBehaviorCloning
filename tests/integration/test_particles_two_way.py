"""Two-way particle coupling (particle_options.coupling 'two_way') and particle checkpoints on CUDA.

Rigs (MJCF robot packs written per test): a scale pan on a stiff vertical slide receives water poured from a hinged
cup; a heavy free box is dropped on a sand bed in a tank; a lift carriage holds a cup of water in a fixed grip (the
cup is welded between the pads, so the test isolates the particle load from grasp friction).
Each two-way rig is compared with the same scene one-way (the particles then never load a body)."""
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.coupling import PARTICLES_MUJOCO, wrench_pairings
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
CUDA = DEVICE.startswith('cuda')
G = 9.81
# Scale pan servo target (m): holds the pan clear of the ground so the servo alone carries it.
LIFT = .005

CUP = '''<geom name="{p}_floor" pos="0 0 -0.0025" size="0.028 0.028 0.0025"/>
      <geom name="{p}_left" pos="-0.0255 0 0.0425" size="0.0025 0.028 0.0425"/>
      <geom name="{p}_right" pos="0.0255 0 0.0425" size="0.0025 0.028 0.0425"/>
      <geom name="{p}_back" pos="0 0.0255 0.0425" size="0.023 0.0025 0.0425"/>
      <geom name="{p}_front" pos="0 -0.0255 0.0425" size="0.023 0.0025 0.0425"/>'''

SCALE = f'''<mujoco model="scale">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="cup" pos="-.025 0 .055">
      <joint name="pivot" type="hinge" pos=".025 0 .085" axis="0 1 0" damping=".02"/>
      {CUP.format(p='cup')}
    </body>
    <body name="pan" pos=".06 0 .005">
      <joint name="scale" type="slide" axis="0 0 1"/>
      <geom name="pan_floor" pos="0 0 -0.0025" size="0.055 0.055 0.0025"/>
      <geom name="pan_left" pos="-0.0525 0 0.03" size="0.0025 0.055 0.03"/>
      <geom name="pan_right" pos="0.0525 0 0.03" size="0.0025 0.055 0.03"/>
      <geom name="pan_back" pos="0 0.0525 0.03" size="0.05 0.0025 0.03"/>
      <geom name="pan_front" pos="0 -0.0525 0.03" size="0.05 0.0025 0.03"/>
    </body>
  </worldbody>
  <actuator>
    <position name="tilt" joint="pivot" kp="5" kv=".07" ctrlrange="0 1.95"/>
    <position name="scale" joint="scale" kp="2000" kv="40" ctrlrange="-.01 .01"/>
  </actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>'''

TANK = '''<mujoco model="tank">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="tank" pos="0 0 .005">
      <geom name="tank_floor" pos="0 0 -0.0025" size="0.06 0.06 0.0025"/>
      <geom name="tank_left" pos="-0.0575 0 0.04" size="0.0025 0.06 0.04"/>
      <geom name="tank_right" pos="0.0575 0 0.04" size="0.0025 0.06 0.04"/>
      <geom name="tank_back" pos="0 0.0575 0.04" size="0.055 0.0025 0.04"/>
      <geom name="tank_front" pos="0 -0.0575 0.04" size="0.055 0.0025 0.04"/>
    </body>
  </worldbody>
  <keyframe><key name="home"/></keyframe>
</mujoco>'''

HOLD = f'''<mujoco model="hold">
  <compiler angle="radian" fusestatic="false"/>
  <default><geom type="box" density="950"/></default>
  <worldbody>
    <body name="carriage" pos="0 0 .2">
      <joint name="lift" type="slide" axis="0 0 1"/>
      <geom name="palm" pos="0 0 .005" size=".05 .02 .005"/>
      <geom name="left_pad" pos="-.0335 0 -.03" size=".005 .015 .03"/>
      <geom name="right_pad" pos=".0335 0 -.03" size=".005 .015 .03"/>
      <body name="cup" pos="0 0 -.0675">
        {CUP.format(p='cup')}
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="lift" kp="3000" kv="120" ctrlrange="-.05 .1"/>
  </actuator>
  <keyframe><key name="home"/></keyframe>
</mujoco>'''


def pack(root, name, xml):
    """A robot pack directory for `xml`; returns the scene's robots entry."""
    folder = Path(root) / name
    (folder / 'rig').mkdir(parents=True)
    (folder / 'rig/model.xml').write_text(xml)
    (folder / 'semantics.json').write_text('{"home": "home"}\n')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = folder / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2, id=name, source='agent', entry='rig/model.xml',
                                        semantics='semantics.json', semantics_sha256=digest(folder / 'semantics.json'),
                                        overrides=[])))
    return dict(name='rig', pack=str(manifest), source_root=str(folder))


def actuator_force(e, joint, kp, kv, target):
    """Force (N) of the position actuator on slide `joint`: kp (target - q) - kv qd, MuJoCo's position servo."""
    j = next(i for i, label in enumerate(e.model.joint_label) if label.split('/')[-1] == joint)
    q = float(e.state_0.joint_q.numpy()[e.model.joint_q_start.numpy()[j]])
    qd = float(e.state_0.joint_qd.numpy()[e.model.joint_qd_start.numpy()[j]])
    return kp*(target-q)-kv*qd


def body_index(e, link):
    return next(i for i, label in enumerate(e.model.body_label) if label.split('/')[-1] == link)


@unittest.skipUnless(CUDA, 'CUDA graph rigs')
class TwoWay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(os.environ.get('ARS_CACHE_ROOT', self.tmp.name))

    def build(self, name, xml, coupling, particles, bodies=(), checkpoints=False, **options):
        path = Path(self.tmp.name) / f'{name}-{coupling}.json'
        path.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=list(bodies), control_hz=60, substeps=2,
                                        contact_gap=0., robots=[pack(self.tmp.name, f'{name}-{coupling}', xml)],
                                        particles=particles, particle_options=dict(coupling=coupling, **options))))
        scene, _ = load_project(path)
        e = compile_scene(scene, device=DEVICE, use_cuda_graph=True, cache=self.cache,
                          checkpoints='boundaries' if checkpoints else False)
        self.addCleanup(e.close)
        self.assertTrue(e.captured, e.capture_error)
        # The coupler returns the particle loads through the neutral wrench feed of the scene's one pairing.
        pairings = wrench_pairings(e.config)
        if coupling == 'two_way':
            self.assertEqual(pairings, [PARTICLES_MUJOCO])
            self.assertIs(e.solver.feed.pairing, PARTICLES_MUJOCO)
        else:
            self.assertEqual((pairings, e.solver.feed), ([], None))
        return e

    def scale(self, coupling):
        """Pour 120 mL into the pan, hold to 5 s; the pan's weight change against the water it holds."""
        e = self.build('scale', SCALE, coupling, [dict(name='water', material='water', fill=dict(container='rig/cup', volume_ml=120))],
                       containers=['rig/pan'])
        mass = float(e.model.particle_mass.numpy().sum())
        tare, loads, weights = None, [], []
        for i in range(300):
            e.robots.set_actuator_controls('rig', {'tilt': 1.95*min(1., max(0., (i/60-.5)/2)), 'scale': LIFT})
            e.step()
            if i == 20:
                tare = actuator_force(e, 'scale', 2000., 40., LIFT)
            if i >= 270:
                snap = e.snapshot()
                fraction = snap['particle_regions']['water']['fractions']['rig/pan']
                weights.append(mass*fraction*G)
                loads.append(-snap['particle_loads'].get(e.model.body_label[body_index(e, 'pan')], [0., 0., 0.])[2])
                loads[-1] = (loads[-1], actuator_force(e, 'scale', 2000., 40., LIFT)-tare)
        water = float(np.mean(weights))
        reaction, measured = (float(np.mean(v)) for v in zip(*loads))
        row = dict(coupling=coupling, water_in_pan_N=water, particle_load_N=reaction, scale_reading_N=measured)
        print(json.dumps(row))
        return row

    def test_scale_weighs_the_poured_water(self):
        two, one = self.scale('two_way'), self.scale('one_way')
        self.assertGreater(two['water_in_pan_N'], .5)
        self.assertLess(abs(two['scale_reading_N']-two['water_in_pan_N']), .1*two['water_in_pan_N'])
        self.assertLess(abs(two['particle_load_N']-two['water_in_pan_N']), .1*two['water_in_pan_N'])
        self.assertLess(abs(one['scale_reading_N']), .02)

    def sand(self, coupling):
        """A 0.5 kg box dropped on a 4 cm sand bed; force balance and sinking after 2 s."""
        box = dict(name='box', position=[0., 0., .075], half_extents=[.025, .025, .025], density=4000.)
        e = self.build('sand', TANK, coupling, [dict(name='sand', material='sand', spacing_m=.005, fill=dict(container='rig/tank', volume_ml=480))],
                       bodies=[box], min_rtf=.2)
        b = body_index(e, 'box')
        top = float(np.percentile(e.state_0.particle_q.numpy()[:, 2], 99))
        weight = float(e.model.body_mass.numpy()[b])*G
        loads = []
        for i in range(150):
            e.step()
            if i >= 120:
                loads.append(e.solver.particle_forces().get(e.model.body_label[b], [0., 0., 0.])[2])  # upward support
        bottom = float(e.state_0.body_q.numpy()[b, 2])-.025
        row = dict(coupling=coupling, weight_N=weight, support_N=float(np.mean(loads)),
                   balance=float(np.mean(loads))/weight, sand_top_m=top, box_bottom_m=bottom, sink_m=top-bottom)
        print(json.dumps(row))
        return row

    def test_box_rests_on_sand(self):
        two, one = self.sand('two_way'), self.sand('one_way')
        self.assertLess(abs(two['balance']-1.), .05)
        self.assertLess(two['sink_m'], .01)
        self.assertLess(one['box_bottom_m'], .01)  # one-way: the box falls through the sand to the tank floor

    def hold(self, coupling):
        """A held cup of 120 mL; the carriage lifts 3 cm. Lift force against the one-way run."""
        e = self.build('hold', HOLD, coupling, [dict(name='water', material='water', fill=dict(container='rig/cup', volume_ml=120))])
        cup = body_index(e, 'cup')
        start = float(e.state_0.body_q.numpy()[cup, 2])
        forces = []
        for i in range(240):
            lift = .03*min(1., max(0., (i-90)/60))
            e.robots.set_actuator_controls('rig', {'lift': lift})
            e.step()
            if i >= 210:
                forces.append(actuator_force(e, 'lift', 3000., 120., lift))
        rise = float(e.state_0.body_q.numpy()[cup, 2])-start
        row = dict(coupling=coupling, lift_force_N=float(np.mean(forces)), cup_rise_m=rise,
                   water_N=float(e.model.particle_mass.numpy().sum())*G)
        print(json.dumps(row))
        return row

    def test_gripper_feels_the_water(self):
        two, one = self.hold('two_way'), self.hold('one_way')
        self.assertGreater(two['cup_rise_m'], .025)
        self.assertGreater(one['cup_rise_m'], .025)
        self.assertLess(abs((two['lift_force_N']-one['lift_force_N'])-two['water_N']), .1*two['water_N'])

    def test_checkpoint_restore_continues_bit_for_bit(self):
        """Two-way pour: capture at 1 s, run 0.5 s, restore, rerun; reset reruns from the start."""
        e = self.build('scale', SCALE, 'two_way', [dict(name='water', material='water', fill=dict(container='rig/cup', volume_ml=120))],
                       checkpoints=True, containers=['rig/pan'])
        def step(i):
            e.robots.set_actuator_controls('rig', {'tilt': 1.95*min(1., max(0., (i/60-.5)/2)), 'scale': LIFT})
            e.step()
            return hashlib.sha256(e.state_0.particle_q.numpy().tobytes()+e.state_0.body_q.numpy().tobytes()
                                  + e.solver.feed.impulse.numpy().tobytes()).hexdigest()
        first = [step(i) for i in range(90)]
        checkpoint = e.capture_checkpoint()
        a = [step(i) for i in range(90, 120)]
        e.restore_checkpoint(checkpoint)
        b = [step(i) for i in range(90, 120)]
        e.reset()
        c = [step(i) for i in range(120)]
        self.assertEqual(a, b)
        self.assertEqual(first+a, c)
        print(json.dumps(dict(checkpoint_bytes=checkpoint.nbytes)))

    def test_composite_two_way_and_checkpoint_bit_for_bit(self):
        """Composite PBF (water in cup) + MPM (sand in pan): shared two-way wrench feed and bit-for-bit checkpoints."""
        from ars.world.physics.core.particles.coupling import CompositeParticleSolver
        e = self.build(
            'composite', SCALE, 'two_way',
            [dict(name='water', material='water', fill=dict(container='rig/cup', volume_ml=60)),
             dict(name='sand', material='sand', spacing_m=.005, fill=dict(container='rig/pan', volume_ml=80))],
            checkpoints=True, min_rtf=.05,
        )
        self.assertIsInstance(e.solver.pbf, CompositeParticleSolver)
        def step(i):
            e.robots.set_actuator_controls('rig', {'tilt': 0.0, 'scale': LIFT})
            e.step()
            return hashlib.sha256(e.state_0.particle_q.numpy().tobytes()+e.state_0.body_q.numpy().tobytes()
                                  + e.solver.feed.impulse.numpy().tobytes()).hexdigest()
        first = [step(i) for i in range(40)]
        forces = e.solver.particle_forces()
        pan_lbl = e.model.body_label[body_index(e, 'pan')]
        cup_lbl = e.model.body_label[body_index(e, 'cup')]
        # Both MPM sand (on pan) and PBF water (on cup) load their bodies through the shared wrench feed.
        self.assertLess(forces.get(pan_lbl, [0., 0., 0.])[2], -0.2)
        self.assertLess(forces.get(cup_lbl, [0., 0., 0.])[2], -0.2)
        checkpoint = e.capture_checkpoint()
        a = [step(i) for i in range(40, 65)]
        e.restore_checkpoint(checkpoint)
        b = [step(i) for i in range(40, 65)]
        e.reset()
        c = [step(i) for i in range(65)]
        self.assertEqual(a, b)
        self.assertEqual(first+a, c)
        print(json.dumps(dict(composite_pan_N=-forces[pan_lbl][2], composite_cup_N=-forces[cup_lbl][2],
                              composite_checkpoint_bytes=checkpoint.nbytes)))


if __name__ == '__main__':
    unittest.main()

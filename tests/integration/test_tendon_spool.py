"""MuJoCo 4.1 tendon spools and pull-only cables through ARS robot packs.

Spool (cpu): the playground winch's drum winds its cable by the hinge angle. ARS compiles the same spool as MuJoCo
from the pack (wrap type and parameter, cable length and moment over drum angles), the load rises by the drum radius per
radian while held at its weight, and the paid-out slack cable applies no force. cuda refuses spools (MuJoCo-Warp 4.1
has none).

Cable: the winch pack with the cable from the fairlead straight to the hook; the load starts above the cable's rest
length, falls while the cable is slack and hangs at the stretch where the cable tension equals its weight. Damped cable
(cpu): the slack cable applies no force, so the load falls freely (a pre-4.1 damper would drag it); cuda refuses damped
cables (MuJoCo-Warp 4.1.0 still damps slack cables). Undamped cable, joint damping settling the load: cpu and cuda:0
agree."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import mujoco
import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.base.contracts.physics.seam import UnsupportedPhysics
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'examples/mechanics/mujoco4-tendon-spool'
SPEC = importlib.util.spec_from_file_location('spool_example', PACK / 'run.py')
EXAMPLE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXAMPLE)
CABLE_REST, STIFFNESS, START = .7, 20000., .4   # cable pack: rest length (m), N/m, initial lift (m)


class TendonSpool(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def compile(self, pack, device):
        config, _ = load_project(EXAMPLE.scene(self.tmp, camera=False) if pack == PACK else self.scene(pack))
        return compile_scene(config, device=device, use_cuda_graph=False, cache=self.tmp / 'cache')

    def scene(self, pack):
        path = EXAMPLE.scene(self.tmp, camera=False)
        document = json.loads(path.read_text())
        manifest = pack / 'manifest.json'
        document['robots'][0].update(pack=str(manifest), source_root=str(pack))
        path.write_text(json.dumps(document))
        return path

    def test_spool_matches_mujoco(self):
        native = mujoco.MjModel.from_xml_path(str(PACK / 'rig/model.xml'))
        execution = self.compile(PACK, 'cpu')
        try:
            model = execution.solver.mj_model
            np.testing.assert_array_equal(model.wrap_type, native.wrap_type)
            self.assertIn(mujoco.mjtWrap.mjWRAP_SPOOL, list(model.wrap_type))
            np.testing.assert_allclose(model.wrap_prm, native.wrap_prm, rtol=1e-7)   # Newton holds geometry in float32
            data, reference = mujoco.MjData(model), mujoco.MjData(native)
            lengths = []
            drum = [j for j in range(model.njnt) if model.joint(j).name.endswith('drum')][0]
            for angle in (-25., -3., 0., 4., 40.):   # beyond the 3 authored turns either way
                data.qpos[model.jnt_qposadr[drum]] = reference.qpos[native.joint('drum').qposadr[0]] = angle
                mujoco.mj_forward(model, data)
                mujoco.mj_forward(native, reference)
                self.assertAlmostEqual(data.ten_length[0], reference.ten_length[0], places=6)
                lengths.append(data.ten_length[0])
            self.assertAlmostEqual(lengths[3] - lengths[2], 4 * EXAMPLE.RADIUS, places=6)   # wound per radian: the radius
        finally:
            execution.close()

    def test_winch(self):
        report = EXAMPLE.run(self.tmp / 'run')
        self.assertAlmostEqual(report['lift_per_rad_m'], EXAMPLE.RADIUS, delta=1e-4)
        self.assertAlmostEqual(report['hold_tension_N'], report['load_weight_N'], delta=.02)
        self.assertGreater(report['slack_samples'], 50)
        self.assertEqual(report['slack_max_abs_force_N'], 0.)
        self.assertGreater(report['final_slack_m'], .05)

    def test_spool_worlds(self):
        """Spools under multi-world MuJoCo C (cpu_worlds over the spool solver): each world of a 2-world winch winds
        to its own target and matches a single-world run bit for bit."""
        config, _ = load_project(EXAMPLE.scene(self.tmp, camera=False))
        scale, steps = (1., .5), 300

        def run(worlds):
            execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=self.tmp / 'cache',
                                      num_worlds=worlds)
            try:
                for step in range(steps):
                    goal = EXAMPLE.target(step / EXAMPLE.CONTROL_HZ)
                    if worlds == 1:
                        execution.robots.set_actuator_controls('rig', {'winch': goal})
                    else:
                        execution.set_controls(wp.array([[goal * s] for s in scale], dtype=wp.float32, device='cpu'))
                    execution.step()
                return execution.solver, execution.state_0.joint_q.numpy().reshape(worlds, -1)
            finally:
                execution.close()

        _, single = run(1)
        solver, batched = run(2)
        self.assertEqual(type(solver).__name__, 'CpuWorldsSpoolsSolverMuJoCo')
        np.testing.assert_array_equal(batched[0], single[0])
        self.assertGreater(abs(batched[0] - batched[1]).max(), .1)   # half the drum angle: the worlds differ

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda_refusals(self):
        for pack, feature in ((PACK, 'tendon_spool_cuda'), (self.cable_pack(100., 0.), 'damped_cable_cuda')):
            with self.subTest(feature=feature), self.assertRaises(UnsupportedPhysics) as refused:
                self.compile(pack, 'cuda:0')
            self.assertEqual(refused.exception.features, (feature,))

    def cable_pack(self, damping, joint_damping):
        """The winch pack with the cable from the fairlead straight to the hook (no spool)."""
        pack = self.tmp / f'cable-{damping:g}-{joint_damping:g}'
        if pack.is_dir():
            return pack
        shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns('run.py', 'README.md', '__pycache__'))
        xml = (pack / 'rig/model.xml').read_text()
        start, end = xml.index('<site site="anchor"/>'), xml.index('<site site="fairlead"/>')
        xml = (xml[:start] + xml[end:]).replace('springlength="0 1.808"', f'springlength="0 {CABLE_REST}"')
        xml = xml.replace('damping="100"', f'damping="{damping:g}"').replace(
            '<joint name="lift" type="slide" axis="0 0 1"/>', f'<joint name="lift" type="slide" axis="0 0 1" damping="{joint_damping:g}"/>')
        (pack / 'rig/model.xml').write_text(xml)
        return pack

    def cable(self, device, damping, joint_damping):
        """Rows (t, lift, cable length, cable force on the load) of the load released START above the floor."""
        execution = self.compile(self.cable_pack(damping, joint_damping), device)
        try:
            rigid = execution.solver
            model = rigid.mj_model
            lift = [j for j in range(model.njnt) if model.joint(j).name.endswith('lift')][0]
            q = execution.state_0.joint_q.numpy()
            q[model.jnt_qposadr[lift]] = START
            execution.state_0.joint_q.assign(q)
            rows = []
            for step in range(300):
                execution.robots.set_actuator_controls('rig', {'winch': 0.})
                execution.step()
                # The cable's force on the lift joint: all passive force without joint damping, else the spring part.
                fields = ('qpos', 'ten_length', 'qfrc_passive' if joint_damping == 0 else 'qfrc_spring')
                qpos, length, force = ((getattr(rigid.mj_data, f) for f in fields) if rigid.use_mujoco_cpu else
                                       (getattr(rigid.mjw_data, f).numpy()[0] for f in fields))
                rows.append(((step + 1) / EXAMPLE.CONTROL_HZ, float(qpos[model.jnt_qposadr[lift]]), float(length[0]),
                             float(force[model.jnt_dofadr[lift]])))
            return np.array(rows)
        finally:
            execution.close()

    def check_hanging(self, rows):
        t, lift, length, force = rows.T
        slack = length < CABLE_REST
        self.assertGreater(slack.sum(), 19)                            # falls free for 0.2 s
        self.assertEqual(np.abs(force[slack]).max(), 0.)               # slack cable: no force
        self.assertGreaterEqual(force.min(), 0.)                       # never pushes
        weight = 2. * 9.81
        self.assertAlmostEqual(force[-1], weight, delta=.01)           # hangs at its weight
        self.assertAlmostEqual(length[-1] - CABLE_REST, weight / STIFFNESS, delta=1e-4)

    def test_damped_cable_cpu(self):
        """MuJoCo 4.1 pull-only cable: the damper does not drag the falling load while the cable is slack."""
        rows = self.cable('cpu', 100., 0.)
        self.check_hanging(rows)
        t, lift = rows[:20, 0], rows[:20, 1]
        substeps = np.rint(t * EXAMPLE.CONTROL_HZ * EXAMPLE.SUBSTEPS)
        h = 1 / (EXAMPLE.CONTROL_HZ * EXAMPLE.SUBSTEPS)
        np.testing.assert_allclose(lift, START - 9.81 * h * h * substeps * (substeps + 1) / 2, atol=1e-6)   # semi-implicit Euler free fall

    def test_undamped_cable(self):
        """Undamped cable (joint damping settles the load): the same on MuJoCo C and MuJoCo-Warp."""
        devices = ['cpu'] + (['cuda:0'] if wp.get_cuda_device_count() else [])
        final = {}
        for device in devices:
            with self.subTest(device=device):
                rows = self.cable(device, 0., 30.)
                self.check_hanging(rows)
                final[device] = rows[-1]
        if len(final) == 2:
            np.testing.assert_allclose(final['cpu'][1:3], final['cuda:0'][1:3], atol=1e-5)


if __name__ == '__main__':
    unittest.main()

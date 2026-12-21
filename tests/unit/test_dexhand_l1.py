"""Unit and integration tests for dexterous hand Layer 1:
- Ramped closing/opening + scalar & per-finger effort caps on `hand` channels
- Per-finger & multi-group joint/actuator motion (direct + tendon)
- Multi-fingertip (+ optional wrist) IK on direct, fixed-tendon, spatial-tendon, and mimic-equality hands
- Per-finger contact feedback (touching links, points, net normal force along closing direction, slip)
- Trial diagnostics hand_evidence (active DoF used + fingers in contact)
- Humanoid hand metadata (kind: "hand" + hand_tips sites)
"""
import json
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np

from ars.app.runtime.control.gripper import run_gripper
from ars.app.runtime.control.robot_motion import run_motion
from ars.app.runtime.session.commands import CommandService
from ars.base.contracts.protocol.commands import Command
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.physics.probes.hand_contacts import summarize_hand_contacts
from ars.world.robots.ik.multi_tip import MultiTipSolver, _relevant_actuators
from ars.world.scene.compiler import compile_scene
from ars.agent_workflows_verified.driver import diagnostics as diag

ROOT = Path(__file__).resolve().parents[2]


def _make_hand_execution(pack_rel='content/robots/hands/leap-hand-right', with_cylinder=True):
    from ars.world.assets.sources import digest
    pack_dir = ROOT / pack_rel
    manifest = pack_dir / 'manifest.json'
    ctx = RunContext.create(task_id='dexhand-l1-test', candidate_commit='0' * 40, repository=ROOT)
    scene = {
        'schema_version': 1,
        'solver': 'mujoco',
        'control_hz': 100.0,
        'substeps': 4,
        'solver_iterations': 50,
        'contact_gap': 0.0,
        'gravity': -9.81,
        'model_robots': [
            {
                'name': 'hand',
                'pack': str(manifest.resolve()),
                'pack_sha256': digest(manifest),
                'source_root': str(pack_dir.resolve()),
                'position': [0.0, 0.0, 0.25],
                'quaternion': [0.0, 0.0, 0.0, 1.0],
            }
        ],
        'bodies': [],
        'statics': [],
    }
    if with_cylinder:
        scene['statics'].append({
            'name': 'cyl',
            'kind': 'cylinder',
            'radius': 0.022,
            'half_height': 0.048,
            'position': [0.06, -0.02, 0.25],
            'quaternion': [0.0, 0.0, 0.0, 1.0],
        })
    cfg = SceneConfig.from_dict(scene)
    ex = compile_scene(cfg, device='cpu', use_cuda_graph=False, cache=ctx.cache)
    svc = CommandService(ex, ctx, realtime=True, recording_policy='operations')
    return ex, svc


class MultiTipIkTests(unittest.TestCase):
    """Multi-fingertip IK across direct, fixed-tendon, spatial-tendon, and equality-coupled hands."""

    def _roundtrip(self, rel, tip_sites, wrist_site=None, with_normal=False, max_err_m=1e-3):
        pdir = ROOT / rel
        man = json.loads((pdir / 'manifest.json').read_text(encoding='utf-8'))
        sem = json.loads((pdir / 'semantics.json').read_text(encoding='utf-8'))
        m = mujoco.MjModel.from_xml_path(str(pdir / man['entry']))
        d = mujoco.MjData(m)
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        solver = MultiTipSolver(m, semantics=sem)
        sids = [solver._resolve_site(s)[1] for s in tip_sites]
        if wrist_site:
            sids.append(solver._resolve_site(wrist_site)[1])
        aids = _relevant_actuators(m, sids)
        cmap = solver._get_coupling(aids, d.qpos.copy())
        rng = np.random.default_rng(7)
        u_true = cmap.u_lo + rng.uniform(0.3, 0.7, size=cmap.nu) * (cmap.u_hi - cmap.u_lo)
        q_true, _ = cmap.evaluate(u_true)
        d.qpos[:] = q_true
        mujoco.mj_kinematics(m, d)

        targets = {}
        for s in tip_sites:
            _, sid = solver._resolve_site(s)
            pos = d.site_xpos[sid].tolist()
            if with_normal:
                R = d.site_xmat[sid].reshape(3, 3)
                targets[s] = {'position': pos, 'normal': (R @ np.array([0.0, 0.0, 1.0])).tolist()}
            else:
                targets[s] = pos
        wrist_t = None
        if wrist_site:
            _, wsid = solver._resolve_site(wrist_site)
            qw = np.empty(4)
            mujoco.mju_mat2Quat(qw, d.site_xmat[wsid])
            wrist_t = {'site': wrist_site, 'position': d.site_xpos[wsid].tolist(),
                       'quaternion': [float(qw[1]), float(qw[2]), float(qw[3]), float(qw[0])]}

        base_q = m.key_qpos[0].copy() if m.nkey > 0 else m.qpos0.copy()
        res = solver.solve(targets, wrist=wrist_t, base_qpos=base_q)
        self.assertLessEqual(res['max_position_error_m'], max_err_m, res)
        self.assertEqual(set(res['per_tip']), set(tip_sites))
        self.assertTrue(res['actuators'])
        self.assertTrue(res['joints'])
        return res

    def test_leap_4tip_ik(self):
        res = self._roundtrip('content/robots/hands/leap-hand-right',
                              ['thumb_tip', 'index_tip', 'middle_tip', 'ring_tip'])
        self.assertEqual(len(res['actuators']), 16)
        self.assertEqual(len(res['joints']), 16)

    def test_allegro_4tip_with_normals(self):
        res = self._roundtrip('content/robots/hands/wonik-allegro-right',
                              ['thumb_tip', 'index_tip', 'middle_tip', 'ring_tip'], with_normal=True)
        for tip in res['per_tip'].values():
            self.assertLess(tip['normal_error_rad'], 0.05)

    def test_shadow_e_tendon_5tip_and_wrist(self):
        res = self._roundtrip('content/robots/hands/shadow-hand-e-right',
                              ['thumb_tip', 'index_tip', 'middle_tip', 'ring_tip', 'little_tip'],
                              wrist_site='palm')
        self.assertEqual(len(res['actuators']), 20)
        self.assertEqual(len(res['joints']), 24)
        self.assertLess(res['wrist']['position_error_m'], 1e-3)

    def test_aero_spatial_tendon_ik(self):
        res = self._roundtrip('content/robots/hands/tetheria-aero-hand-open-right',
                              ['thumb_tip', 'index_tip', 'middle_tip'])
        self.assertLess(len(res['actuators']), len(res['joints']))

    def test_humanoid_g1_inspire_mimic_equalities_and_wrist(self):
        res = self._roundtrip('content/robots/humanoids/unitree-g1-inspire-ftp',
                              ['right_thumb_tip', 'right_index_tip', 'right_middle_tip'],
                              wrist_site='right_palm_tcp')
        self.assertTrue(res['coupled_joints'])
        self.assertLess(res['wrist']['position_error_m'], 1e-3)


class HandControlAndContactTests(unittest.TestCase):
    """End-to-end execution tests on CPU MuJoCo: ramp + per-finger force caps, multi-group motion, hand contacts."""

    def test_hand_ramp_per_finger_force_cap_and_motion(self):
        ex, svc = _make_hand_execution('content/robots/hands/leap-hand-right', with_cylinder=False)
        self.addCleanup(ex.close)
        self.addCleanup(svc.close)

        def runner(steps, before_step=None, after_step=None):
            for i in range(steps):
                if before_step is not None:
                    r = before_step(i)
                    if r is not None:
                        return r
                ex.step(1)
                if after_step is not None:
                    r = after_step(i)
                    if r is not None:
                        return r
            return None
        svc.motion_runner = runner

        # 1. Ramped closing with per-finger target_force on a `hand` channel
        cmd = Command.from_dict({
            'schema': 'ars.command.v1', 'request_id': 'req-hand-1', 'generation': ex.generation,
            'name': 'actuators',
            'payload': {
                'instance': 'hand',
                'values': {
                    'thumb': {'th_cmc_act': 0.8, 'th_mcp_act': 0.4},
                    'index': {'if_mcp_act': 0.6, 'if_pip_act': 0.5},
                },
                'target_force': {'thumb': 0.5, 'index': 0.35},
                'ramp_steps': 15,
            },
        })
        res = run_gripper(svc, cmd)
        self.assertTrue(res['completed'])
        self.assertEqual(res['steps_advanced'], 15)
        self.assertEqual(tuple(res['effort_limits']['th_cmc_act']), (-0.5, 0.5))
        self.assertEqual(tuple(res['effort_limits']['if_mcp_act']), (-0.35, 0.35))

        # 2. Release ramp with release_steps
        rel_cmd = Command.from_dict({
            'schema': 'ars.command.v1', 'request_id': 'req-hand-2', 'generation': ex.generation,
            'name': 'actuators',
            'payload': {
                'instance': 'hand',
                'values': {'th_cmc_act': 0.0, 'if_mcp_act': 0.0},
                'release_steps': 10,
            },
        })
        rel_res = run_gripper(svc, rel_cmd)
        self.assertTrue(rel_res['completed'])
        self.assertEqual(rel_res['steps_advanced'], 10)

        # 3. Multi-group per-finger robot_motion with scalar max_step_delta & target_force
        m_cmd = Command.from_dict({
            'schema': 'ars.command.v1', 'request_id': 'req-hand-3', 'generation': ex.generation,
            'name': 'robot_motion',
            'payload': {
                'instance': 'hand',
                'targets': {
                    'thumb': {'th_cmc': 0.7, 'th_mcp': 0.5},
                    'middle': {'mf_mcp': 0.6, 'mf_pip': 0.4},
                },
                'steps': 20,
                'max_step_delta': 0.1,
                'target_force': {'thumb': 0.45, 'middle': 0.4},
            },
        })
        m_res = run_motion(svc, m_cmd)
        self.assertTrue(m_res['completed'], m_res)
        self.assertEqual(m_res['steps_advanced'], 20)
        self.assertIn('th_cmc', m_res['final_q'])
        self.assertIn('mf_mcp', m_res['final_q'])
        self.assertEqual(tuple(m_res['effort_limits']['th_cmc_act']), (-0.45, 0.45))
        self.assertEqual(tuple(m_res['effort_limits']['mf_mcp_act']), (-0.4, 0.4))

        # 4. End-to-end CommandService.execute for hand_ik
        ik_res = svc.execute({
            'schema': 'ars.command.v1', 'request_id': 'req-hik-1', 'generation': ex.generation,
            'name': 'hand_ik',
            'payload': {
                'instance': 'hand',
                'targets': {'thumb_tip': [0.04, 0.04, 0.04], 'index_tip': [0.06, 0.01, 0.05]},
                'frame': 'base',
            },
        })
        self.assertEqual(ik_res['status'], 'APPLIED', ik_res)
        self.assertIn('per_tip', ik_res['data'])
        self.assertIn('actuators', ik_res['data'])

    def test_hand_contacts_feedback(self):
        ex, svc = _make_hand_execution('content/robots/hands/leap-hand-right', with_cylinder=True)
        self.addCleanup(ex.close)
        self.addCleanup(svc.close)
        ex.robots.set_actuator_controls('hand', {
            'if_mcp_act': 1.2, 'if_pip_act': 1.0, 'if_dip_act': 0.6,
            'mf_mcp_act': 1.2, 'mf_pip_act': 1.0, 'mf_dip_act': 0.6,
            'th_cmc_act': 1.1, 'th_axl_act': 0.5, 'th_mcp_act': 0.8,
        })
        ex.step(40)
        with ex.read_state() as state:
            hc = summarize_hand_contacts(ex, state, instance='hand', target_object='cyl')
        self.assertTrue(hc['supported'])
        self.assertTrue(hc['sample_valid'])
        rep = hc['robots']['hand']
        self.assertIn('per_finger', rep)
        self.assertIn('thumb', rep['per_finger'])
        self.assertIn('index', rep['per_finger'])
        # The closed fingers miss this cylinder; tests/integration/test_hand_contacts_live.py pinches real objects.
        self.assertEqual(rep['fingers_in_contact'], [])
        for row in rep['per_finger'].values():
            for key in ('in_contact', 'links', 'objects', 'contact_points',
                        'normal_force_N', 'tangential_force_N', 'slip_speed_m_s', 'slipping'):
                self.assertIn(key, row)
        # Also via CommandService contact_forces with robot filter
        cf_res = svc.execute({
            'schema': 'ars.command.v1', 'request_id': 'req-cf-1', 'generation': ex.generation,
            'name': 'contact_forces',
            'payload': {'max_contacts': 256, 'robot': 'hand', 'object': 'cyl'},
        })
        self.assertEqual(cf_res['status'], 'APPLIED', cf_res)
        self.assertIn('hand_contacts', cf_res['data'])
        self.assertIn('hand', cf_res['data']['hand_contacts'])


class HandMetadataAndEvidenceTests(unittest.TestCase):
    def test_humanoid_packs_have_hand_kind_and_tips(self):
        for pack in ('unitree-g1-brainco', 'unitree-g1-dex3', 'unitree-g1-inspire-ftp', 'unitree-h1-inspire'):
            sem = json.loads((ROOT / 'content/robots/humanoids' / pack / 'semantics.json').read_text(encoding='utf-8'))
            self.assertEqual(sem['channels']['left_hand'].get('kind'), 'hand', pack)
            self.assertEqual(sem['channels']['right_hand'].get('kind'), 'hand', pack)
            self.assertIn('hand_tips', sem, pack)
            self.assertGreaterEqual(len(sem['hand_tips']['left_hand']), 3, pack)
            self.assertGreaterEqual(len(sem['hand_tips']['right_hand']), 3, pack)

    def test_diagnostics_hand_evidence_reports_active_dof_and_fingers(self):
        self.assertIn('hand_evidence', diag.FIELD_TAGS)
        samples = [
            {'t_s': 0.0, 'state': {
                'joint_names': ['hand/th_cmc', 'hand/th_mcp', 'hand/if_mcp', 'hand/if_pip'],
                'joint_q': [0.0, 0.0, 0.0, 0.0],
                'body_names': ['hand/palm', 'hand/th_ds', 'hand/if_ds', 'cyl'],
                'body_q': [[0, 0, 0, 0, 0, 0, 1]] * 4,
                'model_robots': [{'instance': 'hand', 'inputs': {'th_cmc_act': 0.0, 'if_mcp_act': 0.0}}],
            }},
            {'t_s': 0.5, 'state': {
                'joint_names': ['hand/th_cmc', 'hand/th_mcp', 'hand/if_mcp', 'hand/if_pip'],
                'joint_q': [0.8, 0.01, 0.6, 0.4],
                'body_names': ['hand/palm', 'hand/th_ds', 'hand/if_ds', 'cyl'],
                'body_q': [[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0.1, 0, 0, 0, 1]],
                'model_robots': [{'instance': 'hand', 'inputs': {'th_cmc_act': 0.8, 'if_mcp_act': 0.6}}],
            }},
        ]
        records = [
            {'complete': True, 'pairs': []},
            {'complete': True, 'pairs': [['cyl', 'hand/if_ds', 1, 3.2], ['cyl', 'hand/th_ds', 1, 4.1]]},
        ]
        robots = [{
            'scene': {'name': 'hand'},
            'channels': {'hand': {'kind': 'hand', 'actuators': ['th_cmc_act', 'th_mcp_act', 'if_mcp_act', 'if_pip_act']}},
            'joint_groups': {'thumb': ['th_cmc', 'th_mcp'], 'index': ['if_mcp', 'if_pip']},
        }]
        ev = diag.hand_evidence(samples, records, robots, {'hand'})
        self.assertIn('hand', ev)
        row = ev['hand']
        self.assertEqual(row['active_dof'], 3)  # th_cmc (0.8), if_mcp (0.6), if_pip (0.4); th_mcp (0.01 <= 0.05)
        self.assertEqual(row['total_hand_dof'], 4)
        self.assertEqual(row['fingers_in_contact'], ['index', 'thumb'])
        self.assertEqual(row['peak_simultaneous_fingers'], 2)


if __name__ == '__main__':
    unittest.main()


"""Mobile chassis composition physics, second half of test_mobile_composition_physics.py (split to keep each module
within the integration budget): bimanual whole-robot stretch and centred mount, scoped space checks."""
import json
from pathlib import Path
import tempfile
import unittest

from test_mobile_composition_physics import assert_stretched_edges, mobile_report


class ChassisCompositionBimanualSpaceTests(unittest.TestCase):
    def test_bimanual_whole_robot_stretch_and_centred_mount(self):
        import mujoco
        import numpy as np
        from ars.world.robots.parts.checks import _model
        from ars.world.robots.parts.faces import _frame
        report, out = mobile_report(self, 'adept-powerbot', 'aloha')
        assert_stretched_edges(self, report)
        provenance = json.loads((out / 'provenance.json').read_bytes())
        manifest = out / ('manifest.json' if (out / 'manifest.json').exists() else 'manifest.refused.json')
        model, data = _model(manifest)
        mujoco.mj_kinematics(model, data)
        _, origin, rotation = _frame(model, data, provenance['edges'][0]['ports']['parent_frame']['frame'])
        def depth(body):
            return 0 if body == 0 else 1 + depth(model.body_parentid[body])
        joints = [int(model.joint(name).bodyid[0]) for name in json.loads((out / 'semantics.json').read_bytes())['joint_groups']['arm']]
        shallow = min(map(depth, joints))
        bases = sorted({int(model.body_parentid[b]) for b in joints if depth(b) == shallow})
        self.assertEqual(len(bases), 2, [model.body(b).name for b in bases])
        local = [(data.xpos[b] - origin) @ rotation for b in bases]
        self.assertLess(np.linalg.norm(local[0][:2] + local[1][:2]), 1e-3, local)

    def test_scoped_space_retains_checked_siblings(self):
        from ars.world.robots.parts.space import build_space
        repo = Path(__file__).resolve().parents[2]
        root = 'content/robots/mobile_bases/robotnik-rb-fiqus'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def build(arm):
                return build_space(repo,repo/'third_party/mujoco_menagerie',folder/'cache',folder/'space.json',
                                   root=root,arm=arm)
            built = build('content/robots/arms/ur10e')
            self.assertEqual(built['refused'],[])
            self.assertEqual(built['nodes'],9)
            first = json.loads((folder/'space.json').read_bytes())
            ports = {port: choice for key in first['roots']['mobile_manipulator']
                     for port, choice in first['nodes'][key]['ports'].items()}
            port = ports['top_plate']
            arm, = first['nodes'][port]['alternatives']
            checks = first['nodes'][arm]['checks']
            self.assertEqual(sum(r['check'].startswith('tipping.edge_') for r in checks),4)
            self.assertTrue(all(r['margin']>=0 for r in checks))
            build('content/robots/absent')
            self.assertEqual(json.loads((folder/'space.json').read_bytes()),first)

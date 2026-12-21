"""Collision advice in the unscoped PHY-04 report."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import trimesh

from ars.agent_workflows_verified.checks.interactivity import check_reachable_static
from ars.agent_workflows_verified.scene_tools.scorecard import short
from r2s_support import seal_session
from test_scene_interactivity import _write_robot_pack


class CollisionAdvice(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.agent = seal_session('video-human-multi')
        self.entry = self.root / 'cup.xml'
        trimesh.creation.annulus(r_min=.03, r_max=.05, height=.04).export(self.root / 'ring.obj')

    def reports(self, bodies, mobile=False):
        robot = _write_robot_pack(self.root, 'bot', mobile=mobile)
        self.entry.write_text(f'<mujoco><asset><mesh name="ring" file="ring.obj"/></asset>'
                              f'<worldbody><body name="rim"><freejoint/>{bodies}</body></worldbody></mujoco>')
        obj = SimpleNamespace(name='cup', entry=self.entry, position=[.4, 0, .4], quaternion=[0, 0, 0, 1],
                              sidecar={'asset_source': {'library_id': 'stored', 'format': 'mjcf'}})
        thresholds = self.agent.for_checks().thresholds()
        ctx = SimpleNamespace(scene={'robots': [robot]}, objects=[obj], ws=SimpleNamespace(root=self.root),
                              th=lambda item, key: thresholds[item][key])
        return check_reachable_static(ctx)

    def test_shared_mesh_uses_hull_even_for_free_library_object(self):
        ring = '<geom type="mesh" mesh="ring"/>'
        rows = self.reports(ring + f'<body name="far" pos="3 0 0">{ring}</body>')
        self.assertEqual(rows[0]['verdict'], 'pass')
        self.assertNotIn('cup/far', rows[0]['report'])
        self.assertEqual(self.agent.warning_cards(rows, ran=[]), [])
        card = dict(profile='video-human',
                    cells=[dict(rows[0], parts=rows, level='hint')])
        self.assertRegex(short(card), r'REPORT PHY-04 .*cup/rim: .* [12]\d\.\d+ mm')

    def test_mobile_reaches_stored_proxy_and_small_offsets_are_quiet(self):
        def link(name, x, gap):
            return (f'<body name="{name}" pos="{x} 0 0">'
                    '<geom type="box" size=".03 .03 .03" group="1" contype="0" conaffinity="0"/>'
                    f'<geom type="box" size=".03 .03 .03" group="3" pos="{gap} 0 0"/></body>')
        body = '<geom type="sphere" size=".01"/>' + link('near', .1, .004) + link('limit', .2, .005) + link('far', 2, .006)
        self.assertNotIn('report', self.reports(body)[0])
        report = self.reports(body, mobile=True)[0]['report']
        self.assertIn('cup/far: convex collision deviates 6.00 mm', report)
        self.assertNotIn('cup/near', report)
        self.assertNotIn('cup/limit', report)


class SealAdvice(unittest.IsolatedAsyncioTestCase):
    async def test_advice_reaches_existing_repair_turn_without_triggering_another(self):
        from unittest.mock import AsyncMock, Mock, patch
        from ars.agent_workflows_verified.driver import seal

        advice = 'Advice only: cup/rim: convex collision deviates 12.00 mm from visual'
        gate = dict(rows=[], cards=[], card='card', collision_advice=[advice])
        run = Mock(profile={'trial': 'none'})
        run.agent.event.return_value = 'Repair the blocking issue.'
        editor = Mock(turn=AsyncMock())
        with tempfile.TemporaryDirectory() as root, patch.object(seal, 'seal_gate', side_effect=[
                dict(gate, reasons=['other issue']), dict(gate, reasons=[])]) as check:
            await seal.until_sealable(run, Mock(), editor, 'finisher', Path(root), Path(root), None, None,
                                      None, None, {}, retrial=None)
        editor.turn.assert_awaited_once_with('finisher', 'Repair the blocking issue.\n' + advice)
        self.assertEqual(check.await_count, 2)

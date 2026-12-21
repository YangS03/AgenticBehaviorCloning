"""Robot choice by draw: part search forms, candidate rules, the seeded draw and redraw, set-robots and ROB-07."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.tools.core import ArsTools
from ars.world.robots.parts import draw
from ars.world.robots.parts.index import build, query

ROOT = Path(__file__).resolve().parents[2]
PANDA = 'content/robots/arms/franka-panda/manifest.json'  # ready arm with its own gripper
PAIR = 'content/robots/assemblies/franka-panda-robotiq-2f85/manifest.json'  # library pair: panda + Robotiq 2F-85
NOHAND = 'content/robots/arms/franka-panda-nohand'
GRIPPER = 'content/robots/grippers/robotiq-2f85'
PASSED = [dict(check='reach.tcp', passed=True), dict(check='torque.joint1', passed=True)]  # ars_robot_check rows


def hands(index):
    return sorted(p for p in index['parts'] if 'arm' not in index['parts'][p]['roles']
                  and any('hand' in row['classes'] for row in draw.identity(index, [p])['ee']))


def dexterous_hand(index):
    return next(p for p in hands(index) if any('hand.dexterous' in row['classes'] for row in draw.identity(index, [p])['ee']))


class DrawRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build(ROOT)

    def test_class_search_and_bare_pack_mounts_on(self):
        rows = query(self.index, {'class': 'gripper', 'fields': ['pack'], 'limit': 25})
        self.assertGreater(rows['total'], 0)
        self.assertTrue(all(set(r) == {'pack'} for r in rows['parts']))
        bare = query(self.index, {'mounts_on': NOHAND})
        self.assertGreater(bare['total'], 0)
        self.assertEqual(bare['total'], query(self.index, {'mounts_on': 'pack:' + NOHAND})['total'])
        self.assertIn(GRIPPER, {p['pack'] for p in bare['parts']})

    def test_identity_and_hand_requirement(self):
        composed = draw.identity(self.index, [NOHAND, GRIPPER])
        self.assertEqual(composed['pair'], [['franka.panda'], ['robotiq.2f.2f-85']])
        self.assertEqual(draw.identity(self.index, [str(Path(PAIR).parent)])['pair'], composed['pair'])  # same robot
        self.assertNotEqual(draw.identity(self.index, [str(Path(PANDA).parent)])['pair'], composed['pair'])
        hand = draw.requirements(self.index, {'ee': {'class': 'hand'}})
        self.assertEqual(hand, {'schema': 'ars.robot-requirements.v1', 'ee': {'class': ['hand']}})
        self.assertEqual(draw.unmet(composed, hand), ['ee class hand'])
        found = hands(self.index)
        self.assertTrue(found)  # whichever hand packs the catalogue holds
        self.assertEqual(draw.unmet(draw.identity(self.index, [NOHAND, found[0]]), hand), [])
        self.assertGreaterEqual(draw.options(self.index, hand), 1)
        self.assertGreaterEqual(draw.options(self.index, {}), draw.options(self.index, hand))
        self.assertEqual(draw.unmet(composed, draw.requirements(self.index, {'arms': 2})), ['at least 2 arms'])
        for bad in ({'colour': 'red'}, {'ee': {'size': 1}}, {'arms': 0}):
            with self.subTest(bad), self.assertRaises(ValueError):
                draw.requirements(self.index, bad)

    def test_hand_alone_meets_a_requirement_without_arms(self):
        hand = draw.identity(self.index, [dexterous_hand(self.index)])
        self.assertEqual(hand['arm_count'], 0)
        self.assertEqual(draw.unmet(hand, draw.requirements(self.index, {'ee': {'class': 'hand.dexterous'}})), [])
        self.assertEqual(draw.unmet(hand, draw.requirements(self.index, {'arms': 1})), ['at least 1 arms'])

    def test_candidate_count_and_seeded_pick(self):
        self.assertEqual([draw.needed(n) for n in (0, 1, 3, 5, 40)], [1, 1, 3, 5, 5])
        candidates = [dict(manifest=f'm{i}', pair=[[f'arm{i}'], ['ee']]) for i in range(5)]
        first = draw.pick(7, candidates)
        self.assertEqual(first, draw.pick(7, list(reversed(candidates))))  # the agent's order does not matter
        self.assertEqual([draw.pick(s, candidates)['manifest'] for s in range(20)],
                         [draw.pick(s, candidates)['manifest'] for s in range(20)])
        self.assertGreater(len({draw.pick(s, candidates)['manifest'] for s in range(20)}), 1)
        self.assertNotEqual(draw.pick(7, candidates, [first['manifest']])['manifest'], first['manifest'])

    def test_mobile_half_humanoids_sampler_counts_arms(self):
        packs = (
            'tianji-gento-skye-v4', 'sharpa-d01-w', 'galbot-one-golf',
            'rainbow-rby1a', 'rainbow-rby1m', 'agibot-g2',
            'robotis-ffw-sg2-whole', 'galaxea-r1-pro-whole', 'airbot-mmk2', 'astribot-s1',
        )
        req_mobile_bimanual = draw.requirements(self.index, {'support': {'class': 'support.mobile_base'}, 'arms': 2})
        req_bimanual = draw.requirements(self.index, {'arm': {'class': 'arm.bimanual'}, 'arms': 2})
        candidates = []
        for slug in packs:
            whole = f'content/robots/mobile_manipulators/{slug}'
            bare = f'content/robots/mobile_manipulators/{slug}-nohand'
            wi = draw.identity(self.index, [whole])
            bi = draw.identity(self.index, [bare])
            with self.subTest(pack=slug):
                self.assertEqual(wi['arm_count'], 2)
                self.assertEqual(len(wi['arm']), 1)
                self.assertEqual(len(wi['support']), 1)
                self.assertEqual([e['product'] for e in wi['ee']], ['builtin:' + whole])
                self.assertEqual(draw.unmet(wi, req_mobile_bimanual), [])
                self.assertEqual(draw.unmet(wi, req_bimanual), [])
                self.assertEqual(bi['arm_count'], 2)
                self.assertEqual(len(bi['arm']), 1)
                self.assertEqual(len(bi['support']), 1)
                self.assertEqual(bi['ee'], [])
                self.assertEqual(draw.unmet(bi, req_mobile_bimanual), [])
                paired = draw.identity(self.index, [bare, GRIPPER])
                self.assertEqual(paired['arm_count'], 2)
                self.assertTrue(draw.has_end_effector(dict(pair=paired['pair'], identity=paired)))
            candidates.append(dict(manifest=whole + '/manifest.json', pair=wi['pair'], identity=wi))
        picked = draw.pick(7, candidates)
        self.assertIn(picked['manifest'], {c['manifest'] for c in candidates})
        self.assertGreaterEqual(draw.options(self.index, req_bimanual), len(packs))


class DrawToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        startup = SimpleNamespace(interpreter=sys.executable, context=SimpleNamespace(cache=self.root / 'cache'),
                                  catalogue=ROOT, device='cpu')
        self.tools = ArsTools(SimpleNamespace(startup=startup), None)
        scene = SimpleNamespace(root=self.root, scene=lambda: {}, prepare_agent_dir=lambda: self.root / '.agent')
        self.tools._repo = lambda: scene
        self.commits = []

        async def write(tool, title, detail, prepare, apply, subject):
            apply(scene, await prepare(scene))
            self.commits.append(subject)
            return dict(status='OK')
        self.tools._scene_write = write

    def record(self, requirements=None):
        (self.root / 'evidence').mkdir(exist_ok=True)
        record = dict(schema=draw.SCHEMA, seed=11, requirements=requirements or {}, candidates=[], draws=[])
        (self.root / draw.RECORD).write_text(json.dumps(record), encoding='utf-8')

    def saved(self):
        return json.loads((self.root / draw.RECORD).read_text(encoding='utf-8'))

    def composed(self, manifest, packs, rows=PASSED):
        import hashlib
        path = self.tools._manifest_file(manifest)
        check = draw.check_record(hashlib.sha256(path.read_bytes()).hexdigest(), rows) if rows is not None else None
        self.tools._robot_records()[path] = dict(packs=packs, **({'check': check} if check else {}))

    async def refused(self, pattern, **draw_arguments):
        with self.assertRaisesRegex(ToolError, pattern):
            await self.tools.ars_scene_set_robots(draw=draw_arguments)

    async def test_candidates_are_composed_distinct_and_meet_requirements(self):
        await self.refused('names its robots', candidates=[PANDA])
        self.record()
        await self.refused('not composed in this session', candidates=[PANDA])
        self.composed(PANDA, [str(Path(PANDA).parent)])
        self.composed(PAIR, [str(Path(PAIR).parent)])
        self.composed(NOHAND, [NOHAND, GRIPPER])
        await self.refused('same arm and end effector as', candidates=[PANDA, PAIR, NOHAND])
        await self.refused('2 candidates; the catalogue offers .* needs 5', candidates=[PANDA, PAIR])
        await self.refused('takes candidates', redraw_reason='x')
        with self.assertRaisesRegex(ToolError, 'separate calls'):
            await self.tools.ars_scene_set_robots(robots=[], draw={'candidates': [PANDA]})
        self.assertEqual(self.saved()['draws'], [])
        self.record(draw.requirements(build(ROOT), {'ee': {'class': 'hand'}}))
        await self.refused('misses the run requirements: ee class hand', candidates=[PANDA])

    async def test_hand_only_draw(self):
        hand = dexterous_hand(build(ROOT))
        self.record(draw.requirements(build(ROOT), {'ee': {'class': 'hand.dexterous'}}))
        self.composed(f'{hand}/manifest.json', [hand])
        with mock.patch.object(draw, 'options', return_value=1):
            result = await self.tools.ars_scene_set_robots(draw={'candidates': [f'{hand}/manifest.json']})
        self.assertEqual(result['draw']['manifest'], f'{hand}/manifest.json')
        self.assertEqual(self.saved()['candidates'][0]['pair'][0], [])  # no arm

    async def test_seeded_draw_set_robots_and_one_redraw(self):
        self.record()
        self.composed(PANDA, [str(Path(PANDA).parent)])
        self.composed(PAIR, [str(Path(PAIR).parent)])
        with self.assertRaisesRegex(ToolError, 'this run draws its robot'):
            self.tools._drawn_only(self.tools._repo(), [dict(name='arm', pack=PANDA)])
        with mock.patch.object(draw, 'options', return_value=2):
            result = await self.tools.ars_scene_set_robots(draw={'candidates': [PAIR, PANDA]})
        record = self.saved()
        self.assertEqual(result['draw']['candidates'], 2)
        self.assertEqual(record['draws'][0]['manifest'], draw.pick(11, record['candidates'])['manifest'])
        self.assertNotIn('unopposed', record['draws'][0])
        drawn = record['draws'][0]
        other = next(c for c in record['candidates'] if c['manifest'] != drawn['manifest'])
        pack = lambda c: str(self.tools._manifest_file(c['manifest']))  # scene robots name the pack; its bytes are read
        with self.assertRaisesRegex(ToolError, 'not the drawn robot'):
            self.tools._drawn_only(self.tools._repo(), [dict(name='arm', pack=pack(other))])
        self.tools._drawn_only(self.tools._repo(), [dict(name='arm', pack=pack(drawn))])
        await self.refused('takes only redraw_reason', candidates=[PANDA])
        await self.refused('takes only redraw_reason', redraw_reason='  ')
        result = await self.tools.ars_scene_set_robots(draw={'redraw_reason': 'reach.arm failed: the arm is 5 cm short'})
        record = self.saved()
        self.assertEqual(record['draws'][1], dict(manifest=other['manifest'], pack_sha256=other['pack_sha256'],
                                                  reason='reach.arm failed: the arm is 5 cm short'))
        await self.refused('one redraw is used', redraw_reason='again')
        self.assertEqual(len(self.commits), 2)

        from ars.agent_workflows_verified.flows.human2sim.checks.robot_draw import problems
        provisioned = dict(seed=11, requirements={})
        scene = self.root / 'scene.json'
        scene.write_text(json.dumps({'robots': [{'name': 'arm', 'pack': pack(other)}]}), encoding='utf-8')
        self.assertEqual(problems(self.root, provisioned), [])
        scene.write_text(json.dumps({'robots': [{'name': 'arm', 'pack': pack(drawn)}]}), encoding='utf-8')
        self.assertRegex(problems(self.root, provisioned)[0], r"scene robots \['arm'\] are not the drawn robot")
        self.assertRegex(problems(self.root, dict(provisioned, seed=12))[0], 'differ from the driver')
        record['draws'].reverse()
        (self.root / draw.RECORD).write_text(json.dumps(record), encoding='utf-8')
        self.assertTrue(any('is not the seeded pick' in p for p in problems(self.root, provisioned)))
        (self.root / draw.RECORD).unlink()
        self.assertRegex(problems(self.root, provisioned)[0], 'is missing')
        self.assertEqual(problems(self.root, None), [])

    async def test_check_results_do_not_gate_the_draw(self):
        """hand2arm-r1: every hand candidate was refused over ars_robot_check rows (reach per fingertip). Check results
        are recorded as information; only a candidate whose parts penetrate each other at home is refused."""
        import shutil
        self.record()
        self.composed(PANDA, [str(Path(PANDA).parent)], rows=[dict(check='reach.tcp', passed=False), dict(check='torque.joint1', passed=False)])
        self.composed(PAIR, [str(Path(PAIR).parent)], rows=None)  # never checked
        with mock.patch.object(draw, 'options', return_value=2):
            await self.tools.ars_scene_set_robots(draw={'candidates': [PANDA, PAIR]})
        checks = {c['manifest']: c.get('check') for c in self.saved()['candidates']}
        self.assertEqual(checks[PANDA]['checks'], {'reach.tcp': False, 'torque.joint1': False})
        self.assertIsNone(checks[PAIR])
        self.record()
        bad = self.root / '.agent/penetrating'
        shutil.copytree(ROOT / Path(PANDA).parent, bad)
        provenance = bad / 'provenance.json'
        rows = [dict(check='home_contact.link3|link5', value=.004, unit='m', threshold=0., passed=False)]
        provenance.write_text(json.dumps({**(json.loads(provenance.read_bytes()) if provenance.is_file() else {}),
                                          'home_contacts': rows}), encoding='utf-8')
        self.composed('.agent/penetrating/manifest.json', [str(Path(PANDA).parent)], rows=PASSED)
        await self.refused(r'penetrating/manifest.json: parts penetrate each other at home: home_contact.link3\|link5: 0.004 m',
                           candidates=['.agent/penetrating/manifest.json'])

    async def test_agent_packs_are_committed_relative_to_the_scene(self):
        self.record()
        fixture = self.root / '.agent' / 'robots' / 'abc' / 'pack'
        fixture.mkdir(parents=True)
        self.tools._record_composed(PANDA, [str(fixture), Path(PANDA).parent.as_posix()])
        with mock.patch.object(draw, 'options', return_value=1):
            await self.tools.ars_scene_set_robots(draw={'candidates': [PANDA]})
        record = self.saved()
        self.assertEqual(record['candidates'][0]['packs'], ['.agent/robots/abc/pack', 'content/robots/arms/franka-panda'])
        text = (self.root / draw.RECORD).read_text(encoding='utf-8')
        for host in {str(self.root), str(self.root.resolve())}:
            self.assertNotIn(json.dumps(host)[1:-1], text)

    async def test_single_option_is_an_unopposed_draw(self):
        self.record()
        self.composed(PANDA, [str(Path(PANDA).parent)])
        with mock.patch.object(draw, 'options', return_value=1):
            await self.tools.ars_scene_set_robots(draw={'candidates': [PANDA]})
        self.assertTrue(self.saved()['draws'][0]['unopposed'])
        await self.refused('no other candidate', redraw_reason='grasp trial: the fingers slip on the 8 cm jar')


class DrawCheckTests(unittest.IsolatedAsyncioTestCase):
    """A candidate's check record is its last ars_robot_check static rows for one pack, as information (never a draw gate)."""
    async def test_check_rows_are_recorded_for_a_candidate(self):
        DrawToolTests.setUp(self)
        path = self.tools._manifest_file(PAIR)
        self.tools._robot_records()[path] = dict(packs=[str(Path(PAIR).parent)])
        rows = [dict(check='reach.tcp', value=.2, unit='m', threshold=.01, passed=False, formula='f'),
                dict(check='torque.joint1', value=.5, unit='fraction', threshold=.8, passed=True, formula='f')]

        async def robots(*arguments):
            self.assertEqual(arguments[0], 'check')
            return dict(checks=[dict(row) for row in rows], pack_sha256='x'), {}
        self.tools._robots = robots
        with mock.patch('ars.world.robots.parts.playtest.reports.pack_coverage', return_value={}):
            checked = await self.tools.ars_robot_check(PAIR)
        self.assertEqual(checked['warnings'], ['reach.tcp: 0.2 m against threshold 0.01 m'])
        import hashlib
        self.assertEqual(self.tools._robot_records()[path]['check'],
                         dict(pack_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              checks={'reach.tcp': False, 'torque.joint1': True}))

    def test_seal_check_ignores_check_verdicts(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.robot_draw import problems
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'evidence').mkdir()
            (root / 'm.json').write_text('{}', encoding='utf-8')
            p = hashlib.sha256(b'{}').hexdigest()
            candidate = dict(manifest='m', pack_sha256=p, pair=[['a'], ['e']], identity=dict(arm=[], ee=[], support=[], arm_count=1),
                             check=draw.check_record('q', [dict(check='reach.tcp', passed=False)]))
            record = dict(schema=draw.SCHEMA, seed=3, requirements={}, candidates=[candidate], draws=[dict(manifest='m', pack_sha256=p)])
            (root / draw.RECORD).write_text(json.dumps(record), encoding='utf-8')
            robots = [{'name': name, 'pack': 'm.json'} for name in ('left', 'right')]  # any number of drawn instances
            (root / 'scene.json').write_text(json.dumps({'robots': robots}), encoding='utf-8')
            self.assertEqual(problems(root, None), [])


class DrawProvisionTests(unittest.TestCase):
    def test_no_robot_line_opens_a_draw_with_requirements(self):
        from ars.agent_workflows_verified.driver.session import robot_line
        from ars.world.robots.library.provision import resolve
        from ars.world.robots.parts.provision import draw_record, provision
        library = ROOT / 'content/robots'
        self.assertTrue(resolve('Robots: none given.', library)['open'])
        self.assertNotIn('open', resolve('Robots: Franka Panda with Robotiq 2F-85', library))
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            spec = provision('Robots: none given.\nRobot requirements: {"ee": {"class": "hand"}}\n', ROOT, run)
            self.assertEqual(spec['status'], 'agent')
            self.assertEqual(spec['draw']['requirements']['ee'], {'class': ['hand']})
            self.assertIsInstance(spec['draw']['seed'], int)
            self.assertEqual(provision('Robots: none given.', ROOT, run)['draw']['requirements'], {})
            draw_record(run / 'scene', spec['draw'])
            record = json.loads((run / 'scene' / draw.RECORD).read_text(encoding='utf-8'))
            self.assertEqual((record['seed'], record['draws']), (spec['draw']['seed'], []))
        line = robot_line(spec)
        self.assertIn('`ars_scene_set_robots` `draw`', line)
        self.assertIn('{"ee": {"class": ["hand"]}}', line)



class DrawEndEffectorDefaultsTests(unittest.IsolatedAsyncioTestCase):

    def test_mobile_mounted_ready_arm_keeps_builtin_end_effector(self):
        index = build(ROOT)
        tmr = 'content/robots/mobile_bases/franka-tmr-v02'
        for arm in ('content/robots/arms/franka-panda', 'content/robots/arms/agilex-piper', 'content/robots/arms/unitree-z1-gripper'):
            ident = draw.identity(index, [tmr, arm])
            with self.subTest(arm=arm):
                self.assertEqual([e['product'] for e in ident['ee']], ['builtin:' + arm])
                self.assertTrue(draw.has_end_effector(dict(pair=ident['pair'], identity=ident)))
                self.assertEqual(draw.unmet(ident, draw.requirements(index, {'ee': {'class': 'gripper'}})), [])
        for bare in ('content/robots/arms/ufactory-lite6', 'content/robots/arms/ufactory-xarm6'):
            ident = draw.identity(index, [tmr, bare])
            with self.subTest(bare=bare):
                self.assertEqual(ident['ee'], [])
                self.assertFalse(draw.has_end_effector(dict(pair=ident['pair'], identity=ident)))

    async def test_ab3_shared_sofa_draw_and_redraw_avoid_bare_flange_while_ee_remains(self):
        DrawToolTests.setUp(self)
        tmr = 'content/robots/mobile_bases/franka-tmr-v02'
        specs = [
            ('content/robots/arms/franka-panda/manifest.json', [tmr, 'content/robots/arms/franka-panda'], True),
            ('content/robots/arms/ufactory-xarm6/manifest.json', [tmr, 'content/robots/arms/ufactory-xarm6'], False),
            ('content/robots/arms/unitree-z1-gripper/manifest.json', [tmr, 'content/robots/arms/unitree-z1-gripper'], True),
            ('content/robots/arms/agilex-piper/manifest.json', [tmr, 'content/robots/arms/agilex-piper'], True),
            ('content/robots/arms/ufactory-lite6/manifest.json', [tmr, 'content/robots/arms/ufactory-lite6'], False),
        ]
        (self.root / 'evidence').mkdir(exist_ok=True)
        record = dict(schema=draw.SCHEMA, seed=3687824243, requirements={}, candidates=[], draws=[])
        (self.root / draw.RECORD).write_text(json.dumps(record), encoding='utf-8')
        for manifest, packs, _ in specs:
            DrawToolTests.composed(self, manifest, packs)
        first = await self.tools.ars_scene_set_robots(draw={'candidates': [m for m, _, _ in specs]})
        ee_manifests = {m for m, _, has_ee in specs if has_ee}
        bare_manifests = [m for m, _, has_ee in specs if not has_ee]
        self.assertIn(first['draw']['manifest'], ee_manifests)
        self.assertTrue(first['draw']['has_end_effector'])
        self.assertTrue(first['draw']['end_effectors'])
        self.assertEqual(first['draw']['bare_candidates'], bare_manifests)
        second = await self.tools.ars_scene_set_robots(draw={'redraw_reason': 'measured clearance failure'})
        self.assertIn(second['draw']['manifest'], ee_manifests - {first['draw']['manifest']})
        self.assertTrue(second['draw']['has_end_effector'])

    async def test_bare_arm_only_pool_is_not_rejected_and_passes_rob07(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.robot_draw import problems
        DrawToolTests.setUp(self)
        bare_arms = [
            'content/robots/arms/ufactory-lite6/manifest.json',
            'content/robots/arms/ufactory-xarm6/manifest.json',
            'content/robots/arms/ur5e/manifest.json',
            'content/robots/arms/ur7e/manifest.json',
            'content/robots/arms/ur10e/manifest.json',
        ]
        DrawToolTests.record(self)
        for m in bare_arms:
            DrawToolTests.composed(self, m, [str(Path(m).parent)])
        drawn = await self.tools.ars_scene_set_robots(draw={'candidates': bare_arms})
        self.assertIn(drawn['draw']['manifest'], bare_arms)
        self.assertFalse(drawn['draw']['has_end_effector'])
        self.assertEqual(drawn['draw']['end_effectors'], [])
        (self.root / 'scene.json').write_text(json.dumps({'robots': [{'name': 'r', 'pack': str(self.tools._manifest_file(drawn['draw']['manifest']))}]}),
                                              encoding='utf-8')
        self.assertEqual(problems(self.root, None), [])

    def test_mixed_pool_falls_back_to_bare_arm_after_ee_exhausted(self):
        ee = dict(manifest='ee.json', pair=[['arm.a'], ['gripper.g']], identity=dict(ee=[{'product': 'gripper.g'}]))
        bare = dict(manifest='bare.json', pair=[['arm.b'], []], identity=dict(ee=[]))
        first = draw.pick(42, [ee, bare])
        self.assertEqual(first['manifest'], 'ee.json')
        second = draw.pick(42, [ee, bare], [first['manifest']])
        self.assertEqual(second['manifest'], 'bare.json')

    async def test_compose_check_search_and_model_report_end_effector_info_without_gating(self):
        from ars.front.agent_terminal.tools.robot import BARE_ARM_NOTE
        from ars.world.robots.description import robot_model, robot_view
        from ars.base.contracts.scene.robots import ModelRobotInstance
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.scene.compiler import compile_scene
        from ars.world.assets.sources import digest
        DrawToolTests.setUp(self)
        bare_res = await self.tools.ars_robot_compose({'schema': 'ars.robot-composition.v1', 'name': 'bare-lite6',
                                                       'root': {'part': {'pack': 'content/robots/arms/ufactory-lite6'}}, 'edges': []})
        self.assertEqual(bare_res['status'], 'OK')
        self.assertFalse(bare_res['has_end_effector'])
        self.assertEqual(bare_res['end_effectors'], [])
        self.assertIn(BARE_ARM_NOTE, bare_res['warnings'])
        ready_res = await self.tools.ars_robot_compose({'schema': 'ars.robot-composition.v1', 'name': 'ready-panda',
                                                        'root': {'part': {'pack': 'content/robots/arms/franka-panda'}}, 'edges': []})
        self.assertTrue(ready_res['has_end_effector'])
        self.assertTrue(ready_res['end_effectors'])
        self.assertNotIn(BARE_ARM_NOTE, ready_res['warnings'])

        index = build(ROOT)
        rows = {p['pack']: p for p in query(index, {'class': 'arm', 'limit': 100})['parts']}
        self.assertIn('content/robots/assemblies/universal-robots-ur10e-robotiq-2f140', rows)
        self.assertTrue(rows['content/robots/assemblies/universal-robots-ur10e-robotiq-2f140']['has_end_effector'])
        self.assertTrue(rows['content/robots/arms/franka-panda']['has_end_effector'])
        self.assertFalse(rows['content/robots/arms/ufactory-lite6']['has_end_effector'])

        pack = ROOT / 'content/robots/arms/ufactory-lite6/manifest.json'
        instance = ModelRobotInstance('lite6', str(pack), digest(pack), str(ROOT / 'third_party/mujoco_menagerie'))
        execution = compile_scene(SceneConfig(bodies=(), solver='mujoco', model_robots=(instance,)), device='cpu',
                                  use_cuda_graph=False, cache=self.root / 'cache')
        try:
            view = robot_view(robot_model(execution, 'lite6'))
        finally:
            execution.close()
        self.assertFalse(view['properties']['has_end_effector'])
        self.assertIn('gripper none (bare flange)', view['tcps']['default'])

    async def test_set_robots_refuses_non_string_base_mode(self):
        DrawToolTests.setUp(self)
        with self.assertRaisesRegex(ToolError, 'robot base must be a mode string'):
            await self.tools.ars_scene_set_robots(robots=[{
                'name': 'carrier', 'pack': PANDA,
                'base_pose': {'position': [0, 0, 0], 'quaternion': [0, 0, 0, 1]},
                'base': {'mode': 'dynamic_planar'},
            }])


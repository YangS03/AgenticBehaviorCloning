"""Unit tests for scene interactivity: settle bake on add/merge + relaxed non-task prop settle tolerance,
library MJCF `free`, PHY-04 scope, and advice-only reachable-static check (fixed + mobile BFS)."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from r2s_support import Sandbox, rubric_for, run_modules, run_rec
from ars.agent_workflows_verified.checks import MODULE_ITEMS, scope
from ars.agent_workflows_verified.checks.ars import rest_drift
from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified.scene_tools import lib, scorecard
from ars.agent_workflows_verified.scene_tools.workspace import Workspace
from ars.front.agent_terminal.tools.line_sim import apply_settle, physical_delta, settle_objects
from ars.front.agent_terminal.tools.scene_preflight import apply_mjcf_free, library_row


def _write_box_pack(root, name, half_extents, *, free=True, fixed_hinge=False, multi_cluster=False):
    (root / name).mkdir(parents=True, exist_ok=True)
    hx, hy, hz = half_extents
    if multi_cluster:
        body = (
            f'<body name="{name}">'
            f'<geom name="a" type="box" pos="-0.25 0 0" size="0.04 0.04 0.04" density="500"/>'
            f'<geom name="b" type="box" pos="0.25 0 0" size="0.04 0.04 0.04" density="500"/>'
            f'</body>'
        )
    elif fixed_hinge:
        body = (
            f'<body name="{name}">'
            f'<geom name="base" type="box" size="{hx} {hy} {hz}" density="500"/>'
            f'<body name="lid" pos="0 0 {hz}">'
            f'<joint name="hinge" type="hinge" axis="1 0 0" range="0 1.5"/>'
            f'<geom name="lid_g" type="box" pos="0 0 0.01" size="{hx} {hy} 0.01" density="500"/>'
            f'</body></body>'
        )
    else:
        fj = f'<freejoint name="{name}_free"/>' if free else ''
        body = f'<body name="{name}">{fj}<geom name="g" type="box" size="{hx} {hy} {hz}" density="500" friction="0.6 0.005 0.001"/></body>'
    xml = f'<mujoco model="{name}"><worldbody>{body}</worldbody></mujoco>\n'
    (root / name / f'{name}.xml').write_text(xml, encoding='utf-8')
    lib.write_pack(root, name, f'{name}/{name}.xml')
    return {'name': name, 'pack': f'packs/{name}/manifest.json', 'pack_sha256': '0' * 64,
            'source_root': '.', 'quaternion': [0, 0, 0, 1]}


def _write_robot_pack(root, name, *, mobile=False):
    rdir = root / 'robots' / name
    rdir.mkdir(parents=True, exist_ok=True)
    fj = f'<freejoint name="{name}_base"/>' if mobile else ''
    xml = (
        f'<mujoco model="{name}"><worldbody>'
        f'<body name="base">{fj}<geom name="base_g" type="box" size="0.15 0.15 0.15" density="500"/>'
        f'<body name="arm" pos="0.7 0 0.3"><joint name="j1" type="hinge" axis="0 0 1" range="-2 2"/>'
        f'<geom name="arm_g" type="box" size="0.05 0.05 0.05" density="500"/></body>'
        f'</body></worldbody></mujoco>\n'
    )
    (rdir / f'{name}.xml').write_text(xml, encoding='utf-8')
    manifest = {'schema': 'ars.pack.v1', 'name': name, 'entry': f'robots/{name}/{name}.xml', 'semantics': 'semantics.json'}
    (rdir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    sem = {'base': {'kind': 'physics', 'modes': ['physics']}} if mobile else {}
    (rdir / 'semantics.json').write_text(json.dumps(sem), encoding='utf-8')
    return {'name': name, 'pack': f'robots/{name}/manifest.json',
            'source_root': '.', 'position': [0.0, 0.0, 0.0], 'quaternion': [0, 0, 0, 1]}


class SettleBakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _make_scene(self, objects):
        scene = {'schema': 'ars.scene.v1', 'ground_height': 0.0, 'objects': objects, 'robots': []}
        path = self.tmp / 'scene.json'
        path.write_text(json.dumps(scene, indent=2), encoding='utf-8')
        return path

    def test_settle_bakes_small_gap_and_tilt_and_aborts_drop_or_tip(self):
        angle = math.radians(6.0)
        q_tilt = [math.sin(angle / 2), 0.0, 0.0, math.cos(angle / 2)]
        cup = {**_write_box_pack(self.tmp, 'cup', (0.04, 0.04, 0.05), free=True),
               'position': [0.0, 0.0, 0.065], 'quaternion': q_tilt}
        floater = {**_write_box_pack(self.tmp, 'floater', (0.04, 0.04, 0.04), free=True),
                   'position': [0.5, 0.0, 0.64]}
        a45 = math.radians(45.0)
        tipper = {**_write_box_pack(self.tmp, 'tipper', (0.015, 0.015, 0.10), free=True),
                  'position': [-0.5, 0.0, 0.08], 'quaternion': [math.sin(a45 / 2), 0.0, 0.0, math.cos(a45 / 2)]}
        scene_path = self._make_scene([cup, floater, tipper])

        report = apply_settle(scene_path, ['cup', 'floater', 'tipper'])
        self.assertIn('cup', report['settled'])
        self.assertAlmostEqual(report['settled']['cup']['position'][2], 0.05, delta=0.002)
        self.assertIn('floater', report['settled'])
        self.assertIn('tipper', report['aborted'])
        self.assertEqual(report['aborted']['tipper']['reason'], 'tipped')

        updated = json.loads(scene_path.read_text(encoding='utf-8'))
        by_name = {o['name']: o for o in updated['objects']}
        self.assertAlmostEqual(by_name['cup']['position'][2], 0.05, delta=0.002)
        self.assertAlmostEqual(by_name['floater']['position'][2], .04, delta=.002)
        self.assertEqual(by_name['tipper']['position'], [-0.5, 0.0, 0.08])

        second = settle_objects(scene_path, ['cup'])
        self.assertEqual(second['settled'], {})

    def test_relaxed_settle_tolerance_for_non_task_free_props(self):
        drift = {
            'task_cup/task_cup': {'displacement_m': 0.002, 'rotation_deg': 0.2, 'finite': True},
            'bg_mug/bg_mug': {'displacement_m': 0.002, 'rotation_deg': 1.5, 'finite': True},
            'bg_tumbler/bg_tumbler': {'displacement_m': 0.005, 'rotation_deg': 1.0, 'finite': True, 'speed_mps': 0.0002, 'ang_speed_rps': 0.001},
            'bg_sliding/bg_sliding': {'displacement_m': 0.005, 'rotation_deg': 3.5, 'finite': True, 'speed_mps': 0.05, 'ang_speed_rps': 0.2},
        }
        bad, _ = rest_drift(
            drift, prefixes=(), dmax=0.001, rmax=0.5,
            prop_entities={'bg_mug', 'bg_tumbler', 'bg_sliding'},
            prop_dmax=0.003, prop_rmax=2.0, prop_vmax=0.001,
        )
        self.assertIn('task_cup/task_cup', bad)
        self.assertNotIn('bg_mug/bg_mug', bad)
        self.assertNotIn('bg_tumbler/bg_tumbler', bad)
        self.assertIn('bg_sliding/bg_sliding', bad)

    def test_physical_delta_allows_bakeable_free_prop_settle(self):
        from ars.base.project.scene_repo import SceneRepo
        repo_dir = self.tmp / 'repo'
        repo_dir.mkdir()
        subprocess.run(['git', 'init', '-q'], cwd=repo_dir, check=True)
        subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=repo_dir, check=True)
        subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=repo_dir, check=True)
        table = {**_write_box_pack(repo_dir, 'table', (0.3, 0.3, 0.2), free=False), 'position': [0.0, 0.0, 0.2]}
        (repo_dir / 'scene.json').write_text(json.dumps({'schema': 'ars.scene.v1', 'ground_height': 0.0, 'objects': [table], 'robots': []}), encoding='utf-8')
        subprocess.run(['git', 'add', '.'], cwd=repo_dir, check=True)
        subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=repo_dir, check=True)
        base_branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=repo_dir, text=True).strip()
        subprocess.run(['git', 'checkout', '-q', '-b', 'worker'], cwd=repo_dir, check=True)
        mug = {**_write_box_pack(repo_dir, 'mug', (0.04, 0.04, 0.05), free=True), 'position': [0.0, 0.0, 0.452]}
        (repo_dir / 'scene.json').write_text(json.dumps({'schema': 'ars.scene.v1', 'ground_height': 0.0, 'objects': [table, mug], 'robots': []}), encoding='utf-8')
        subprocess.run(['git', 'add', '.'], cwd=repo_dir, check=True)
        subprocess.run(['git', 'commit', '-q', '-m', 'add mug'], cwd=repo_dir, check=True)
        subprocess.run(['git', 'checkout', '-q', base_branch], cwd=repo_dir, check=True)
        tree_sha = subprocess.check_output(['git', 'rev-parse', 'worker^{tree}'], cwd=repo_dir, text=True).strip()
        repo = SceneRepo(repo_dir)
        delta = physical_delta(repo, tree_sha)
        self.assertTrue(delta['ok'], delta)
        self.assertEqual(delta['new_settle_drift'], [])


class LibraryMjcfFreeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_apply_mjcf_free_adds_and_removes_freejoint(self):
        xml = self.tmp / 'jar.xml'
        xml.write_text('<mujoco model="jar"><worldbody><body name="jar"><geom name="g" type="box" size="0.05 0.05 0.05"/></body></worldbody></mujoco>\n', encoding='utf-8')
        apply_mjcf_free(xml, 'my_jar', True)
        text = xml.read_text(encoding='utf-8')
        self.assertIn('freejoint', text)
        self.assertIn('my_jar_free', text)

        apply_mjcf_free(xml, 'my_jar', True)
        self.assertEqual(xml.read_text(encoding='utf-8').count('freejoint'), 1)

        apply_mjcf_free(xml, 'my_jar', False)
        self.assertNotIn('freejoint', xml.read_text(encoding='utf-8'))

    def test_library_row_mjcf_accepts_free_and_rejects_scale_or_density(self):
        from test_asset_library import JAR_ID, fixture_library, write_setting
        from ars.front.agent_terminal.session.common import ToolError
        assets = fixture_library(self.tmp / 'lib')
        setting = write_setting(self.tmp, assets)
        prev = os.environ.get('ARS_ASSET_LIBRARY')
        os.environ['ARS_ASSET_LIBRARY'] = str(setting)
        try:
            self.assertEqual(library_row({'kind': 'library', 'id': JAR_ID, 'free': True})['asset_id'], JAR_ID)
            self.assertEqual(library_row({'kind': 'library', 'id': JAR_ID, 'free': False})['asset_id'], JAR_ID)
            with self.assertRaises(ToolError):
                library_row({'kind': 'library', 'id': JAR_ID, 'scale': 2})
            with self.assertRaises(ToolError):
                library_row({'kind': 'library', 'id': JAR_ID, 'density': 500})
            with self.assertRaises(ToolError):
                library_row({'kind': 'library', 'id': JAR_ID, 'free': 'true'})
        finally:
            if prev is None:
                os.environ.pop('ARS_ASSET_LIBRARY', None)
            else:
                os.environ['ARS_ASSET_LIBRARY'] = prev


class LibraryMjcfAndAddSettleAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_ars_scene_add_object_settles_free_prop_and_toggles_library_mjcf_free(self):
        from test_asset_library import JAR_ID, LibraryAddObjectTests, fixture_library, write_setting
        from test_agent_scene_tools import git
        helper = LibraryAddObjectTests('test_glb_record_is_copied_with_provenance')
        helper.setUp()
        self.addCleanup(helper.tearDown)
        # 1. Primitive free box placed 1.5 cm above ground settles to z=0.05 automatically.
        res, failed = await helper.call('ars_scene_add_object', {
            'name': 'cup',
            'spec': {'kind': 'primitives', 'free': True, 'density': 500,
                     'geoms': [{'type': 'box', 'size': [0.04, 0.04, 0.05], 'pos': [0, 0, 0], 'rgba': [0.5, 0.5, 0.5, 1]}]},
            'position': [1.0, 0.0, 0.065],
        })
        self.assertFalse(failed, res)
        self.assertIn('settled', res)
        self.assertAlmostEqual(res['settled']['cup']['position'][2], 0.05, delta=0.002)

        # 2. spec.settle=False opts out of settle bake.
        res_no, failed = await helper.call('ars_scene_add_object', {
            'name': 'cup_nosettle',
            'spec': {'kind': 'primitives', 'free': True, 'settle': False, 'density': 500,
                     'geoms': [{'type': 'box', 'size': [0.04, 0.04, 0.05], 'pos': [0, 0, 0], 'rgba': [0.5, 0.5, 0.5, 1]}]},
            'position': [1.4, 0.0, 0.065],
        })
        self.assertFalse(failed, res_no)
        self.assertNotIn('settled', res_no)
        objs = {o['name']: o for o in json.loads((helper.root / 'scene.json').read_text())['objects']}
        self.assertAlmostEqual(objs['cup_nosettle']['position'][2], 0.065, delta=1e-6)

        # 3. Library MJCF with free=False strips freejoint; free=True adds <freejoint name="..._free"/>.
        res_f, failed = await helper.call('ars_scene_add_object', {
            'name': 'jar_fixed', 'spec': {'kind': 'library', 'id': JAR_ID, 'free': False}, 'position': [0.6, 0.0, 0.0],
        })
        self.assertFalse(failed, res_f)
        self.assertNotIn('freejoint', git(helper.root, 'show', 'HEAD:jar_fixed/jar.xml'))

        # Strip freejoint from source fixture jar.xml to prove free=True injects it cleanly.
        src_jar = helper.assets / 'src/jar/asset/jar.xml'
        apply_mjcf_free(src_jar, 'jar', False)
        self.assertNotIn('freejoint', src_jar.read_text(encoding='utf-8'))
        res_t, failed = await helper.call('ars_scene_add_object', {
            'name': 'jar_free', 'spec': {'kind': 'library', 'id': JAR_ID, 'free': True}, 'position': [-0.6, 0.0, 0.0],
        })
        self.assertFalse(failed, res_t)
        xml_free = git(helper.root, 'show', 'HEAD:jar_free/jar.xml')
        self.assertIn('freejoint', xml_free)
        self.assertIn('jar_free_free', xml_free)


class Phy04ScopeAndAdviceTests(unittest.TestCase):
    def test_phy04_rubric_is_unscoped_advice_only(self):
        rubric = Rubric()
        item = next(i for i in rubric.items if i['id'] == 'PHY-04')
        self.assertEqual(item['level'], 'hint')
        self.assertFalse(item['task_relevant_only'])
        self.assertEqual(item['checker'], 'checks.static:run')
        self.assertFalse(scope.scoped('PHY-04'))
        self.assertIn('PHY-04', MODULE_ITEMS['static'])

    def test_fixed_and_mobile_reach_advice_check_never_blocks(self):
        box = Sandbox()
        self.addCleanup(box.cleanup)
        task = box.root / 'task.json'
        task.write_text(json.dumps({'goal': {'kind': 'hold_for', 'seconds': 1.0, 'of': [
            {'kind': 'body_axis', 'subject': 'task_can/task_can', 'index': 2, 'lower': 0.0, 'upper': 0.5}]}}))
        box.env.write_text(json.dumps({**json.loads(box.env.read_text()), 'task': str(task)}))

        scene_dir = box.init('fixed_scene')
        robot = _write_robot_pack(scene_dir, 'arm_bot', mobile=False)
        objs = [
            {**_write_box_pack(scene_dir, 'task_can', (0.03, 0.03, 0.05), free=True), 'position': [0.5, 0.0, 0.05]},
            {**_write_box_pack(scene_dir, 'near_static', (0.05, 0.05, 0.05), free=False), 'position': [0.6, 0.1, 0.05]},
            {**_write_box_pack(scene_dir, 'near_justified', (0.05, 0.05, 0.05), free=False), 'position': [0.6, -0.1, 0.05]},
            {**_write_box_pack(scene_dir, 'near_art_fixed', (0.08, 0.08, 0.04), fixed_hinge=True), 'position': [0.5, 0.25, 0.04]},
            {**_write_box_pack(scene_dir, 'near_cluster', (0.04, 0.04, 0.04), multi_cluster=True), 'position': [0.5, -0.25, 0.04]},
            {**_write_box_pack(scene_dir, 'far_static', (0.05, 0.05, 0.05), free=False), 'position': [3.0, 0.0, 0.05]},
            {**_write_box_pack(scene_dir, 'big_table', (0.6, 0.4, 0.35), free=False), 'position': [0.5, 0.0, 0.35]},
        ]
        data = json.loads((scene_dir / 'scene.json').read_text(encoding='utf-8'))
        data['bodies'], data['objects'], data['robots'] = [], objs, [robot]
        (scene_dir / 'evidence').mkdir(exist_ok=True)
        (scene_dir / 'evidence/near_justified.json').write_text(json.dumps({
            'object': 'near_justified', 'params': {}, 'static_reason': 'bolted sensor dock', 'limitations': []
        }), encoding='utf-8')
        (scene_dir / 'scene.json').write_bytes(json.dumps(data, indent=1).encode())
        lib.refresh_scene_hashes(scene_dir / 'scene.json')
        code, _, err = run_rec('edit', '-m', 'fixed reach scene', '--scene', str(scene_dir))
        self.assertEqual(code, 0, err)

        _, verdicts = run_modules(scene_dir, 'static')
        by_target = {v['target']: v for v in verdicts if v['id'] == 'PHY-04'}
        self.assertEqual(by_target['task_can']['verdict'], 'pass')
        self.assertEqual(by_target['near_static']['verdict'], 'fail')
        self.assertEqual(by_target['near_justified']['verdict'], 'pass')
        self.assertEqual(by_target['near_art_fixed']['verdict'], 'fail')
        self.assertEqual(by_target['near_cluster']['verdict'], 'fail')
        self.assertTrue(by_target['near_cluster']['measure']['static_cluster'])
        self.assertEqual(by_target['far_static']['verdict'], 'pass')
        self.assertEqual(by_target['big_table']['verdict'], 'pass')

        card, _ = scorecard.build(Workspace(scene_dir), rubric=rubric_for(scene_dir))
        blocking_ids = {b['id'] for b in card.get('blocking') or ()}
        self.assertNotIn('PHY-04', blocking_ids)

        mob_dir = box.init('mobile_scene')
        mrobot = _write_robot_pack(mob_dir, 'mob_bot', mobile=True)
        mobjs = [
            {**_write_box_pack(mob_dir, 'walk_prop', (0.05, 0.05, 0.05), free=False), 'position': [2.5, 0.0, 0.05]},
            {**_write_box_pack(mob_dir, 'wall_e', (0.05, 1.5, 0.8), free=False), 'position': [-2.5, 0.0, 0.8]},
            {**_write_box_pack(mob_dir, 'wall_w', (0.05, 1.5, 0.8), free=False), 'position': [-5.5, 0.0, 0.8]},
            {**_write_box_pack(mob_dir, 'wall_n', (1.55, 0.05, 0.8), free=False), 'position': [-4.0, 1.5, 0.8]},
            {**_write_box_pack(mob_dir, 'wall_s', (1.55, 0.05, 0.8), free=False), 'position': [-4.0, -1.5, 0.8]},
            {**_write_box_pack(mob_dir, 'sealed_prop', (0.05, 0.05, 0.05), free=False), 'position': [-4.0, 0.0, 0.05]},
        ]
        mdata = json.loads((mob_dir / 'scene.json').read_text(encoding='utf-8'))
        mdata['bodies'], mdata['objects'], mdata['robots'] = [], mobjs, [mrobot]
        (mob_dir / 'scene.json').write_bytes(json.dumps(mdata, indent=1).encode())
        lib.refresh_scene_hashes(mob_dir / 'scene.json')
        code, _, err = run_rec('edit', '-m', 'mobile reach scene', '--scene', str(mob_dir))
        self.assertEqual(code, 0, err)

        _, mverdicts = run_modules(mob_dir, 'static')
        mby = {v['target']: v for v in mverdicts if v['id'] == 'PHY-04'}
        self.assertEqual(mby['walk_prop']['verdict'], 'fail')
        self.assertEqual(mby['walk_prop']['measure']['reach_mode'], 'mobile_bfs')
        self.assertEqual(mby['sealed_prop']['verdict'], 'pass')
        self.assertFalse(mby['sealed_prop']['measure']['reachable'])


if __name__ == '__main__':
    unittest.main()

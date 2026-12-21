"""Delegation v2 PR2 unit tests: linked worktree lines, git common-dir exclude, read-tree + Python JSON 3-way merge
(disjoint adds, same-entity conflict, delete vs edit, lighting keys, log.md union), parallel line commits, line reads
(ars_scene / ars_state), a worker replacing a skeleton proxy, headless MuJoCo compile on line writes, ars_line_sync,
advisory scope/neighbours, worker continuation on a line, and status(wait_s) returning on first unreported end."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
import json
import os
from pathlib import Path
import tempfile
import types
import unittest

from ars.base.project.scene_repo import SceneRepo, SceneRepoError
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session import delegate as delegate_module
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.session.delegate import Delegations
from ars.front.agent_terminal.session.events import EventLog
from ars.front.agent_terminal.tools.core import CALL_ACCESS, TOOLS, ArsTools
from ars.front.agent_terminal.tools.line_sim import compile_line, line_scene_snapshot, line_state_snapshot


def _temp_dir():
    base = os.environ.get('ARS_TEST_TMP')
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def _write_box_object(root: Path, name: str, *, half=(0.05, 0.05, 0.05), free=True, broken=False):
    obj_dir = root / name
    pack_dir = root / 'packs' / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    pack_dir.mkdir(parents=True, exist_ok=True)
    if broken:
        xml = '<mujoco><worldbody><body name="b"><geom type="mesh" mesh="missing_mesh"/></body></worldbody></mujoco>\n'
    else:
        joint = '<freejoint name="root"/>' if free else ''
        sx, sy, sz = half
        xml = (f'<mujoco model="{name}"><worldbody>'
               f'<body name="body">{joint}<geom name="geom" type="box" size="{sx} {sy} {sz}" mass="0.5"/></body>'
               f'</worldbody></mujoco>\n')
    (obj_dir / 'model.xml').write_text(xml, encoding='utf-8')
    (pack_dir / 'manifest.json').write_text(json.dumps({
        'schema': 'ars.asset-pack.v2', 'name': name, 'entry': f'{name}/model.xml',
    }, indent=2) + '\n', encoding='utf-8')
    return {'name': name, 'pack': f'packs/{name}/manifest.json', 'source_root': '.'}


def _init_scene_repo(root: Path, scene_doc=None):
    root.mkdir(parents=True, exist_ok=True)
    from ars.base.project.scene_repo import _run
    _run(root, 'init', '-q')
    doc = scene_doc if scene_doc is not None else {'schema': 'ars.scene.v2', 'control_hz': 20, 'objects': []}
    (root / 'scene.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    repo = SceneRepo.open(root / 'scene.json')
    repo.prepare_agent_dir()
    repo.commit('initial scene', {'ARS-Tool': 'test'})
    return repo


def _add_box(repo: SceneRepo, name: str, pos, *, half=(0.05, 0.05, 0.05), free=True, broken=False):
    entry = _write_box_object(repo.root, name, half=half, free=free, broken=broken)
    entry['position'] = list(pos)
    entry['quaternion'] = [0.0, 0.0, 0.0, 1.0]
    scene = repo.scene()
    scene.setdefault('objects', []).append(entry)
    repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    return repo.commit(f'add {name}', {'ARS-Tool': 'ars_scene_add_object'})


class SceneMergeAndLinesTests(unittest.TestCase):
    def setUp(self):
        td = _temp_dir()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / 'scene'
        self.repo = _init_scene_repo(self.root)

    def test_exclude_file_in_common_dir_and_agent_never_committed(self):
        line = self.repo.line_add('w1-ex')
        exclude = line.git_common_dir / 'info' / 'exclude'
        self.assertTrue(exclude.is_file())
        self.assertIn('/.agent/', exclude.read_text(encoding='utf-8').splitlines())
        scratch = line.root / '.agent' / 'scratch.txt'
        scratch.write_text('temp\n', encoding='utf-8')
        self.assertTrue(line.ignored('.agent/scratch.txt'))
        self.assertEqual(line.dirty(), '')
        # Main repo must also stay clean despite .agent/lines/w1-ex existing inside .agent/
        self.assertEqual(self.repo.dirty(), '')

    def test_one_sided_file_delete_from_parent_and_worker(self):
        import shutil
        _add_box(self.repo, 'old_a', [0.0, 0.0, 0.05])
        _add_box(self.repo, 'old_b', [0.3, 0.0, 0.05])
        _add_box(self.repo, 'keep', [0.6, 0.0, 0.05])

        # Branch two workers before any deletes
        w_parent_del = self.repo.line_add('w-parent-del')
        w_worker_del = self.repo.line_add('w-worker-del')
        w_conflict = self.repo.line_add('w-del-vs-edit')

        # 1. Parent deletes old_a (both scene.json entry AND its files); worker adds new_w1 untouched
        _add_box(w_parent_del, 'new_w1', [1.0, 0.0, 0.05])
        s = self.repo.scene()
        s['objects'] = [o for o in s['objects'] if o['name'] != 'old_a']
        self.repo.scene_json.write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')
        shutil.rmtree(self.repo.root / 'old_a')
        shutil.rmtree(self.repo.root / 'packs' / 'old_a')
        self.repo.commit('parent removes old_a', {'ARS-Tool': 'ars_scene_remove_object'})

        prev1 = self.repo.merge_preview(self.repo.line_branch('w-parent-del'))
        self.assertEqual(prev1['conflicts'], [])
        self.assertEqual(prev1['errors'], [])
        tree1_files = set(self.repo.git('ls-tree', '-r', '--name-only', prev1['tree']).splitlines())
        self.assertNotIn('old_a/model.xml', tree1_files)
        self.assertNotIn('packs/old_a/manifest.json', tree1_files)
        self.assertIn('new_w1/model.xml', tree1_files)
        merged1_scene = json.loads(self.repo.show(prev1['tree'], 'scene.json'))
        self.assertEqual({o['name'] for o in merged1_scene['objects']}, {'old_b', 'keep', 'new_w1'})

        # 2. Worker deletes old_b (scene.json entry AND its files) while parent added parent_new
        _add_box(self.repo, 'parent_new', [1.5, 0.0, 0.05])
        sw = w_worker_del.scene()
        sw['objects'] = [o for o in sw['objects'] if o['name'] != 'old_b']
        w_worker_del.scene_json.write_text(json.dumps(sw, indent=2) + '\n', encoding='utf-8')
        shutil.rmtree(w_worker_del.root / 'old_b')
        shutil.rmtree(w_worker_del.root / 'packs' / 'old_b')
        w_worker_del.commit('worker removes old_b', {'ARS-Tool': 'ars_scene_remove_object'})

        prev2 = self.repo.merge_preview(self.repo.line_branch('w-worker-del'))
        self.assertEqual(prev2['conflicts'], [])
        self.assertEqual(prev2['errors'], [])
        deleted_paths = {f['path'] for f in prev2['diff']['files'] if f['status'] == 'D'}
        self.assertIn('old_b/model.xml', deleted_paths)
        self.assertIn('packs/old_b/manifest.json', deleted_paths)
        merged2_scene = json.loads(self.repo.show(prev2['tree'], 'scene.json'))
        self.assertEqual({o['name'] for o in merged2_scene['objects']}, {'keep', 'parent_new'})

        # 3. True delete-vs-edit on keep/model.xml still reports delete_vs_edit conflict
        (self.repo.root / 'keep' / 'model.xml').write_text(
            (self.repo.root / 'keep' / 'model.xml').read_text(encoding='utf-8').replace('0.5', '0.9'),
            encoding='utf-8',
        )
        self.repo.commit('parent edits keep', {'ARS-Tool': 'ars_scene_set_params'})
        sc = w_conflict.scene()
        sc['objects'] = [o for o in sc['objects'] if o['name'] != 'keep']
        w_conflict.scene_json.write_text(json.dumps(sc, indent=2) + '\n', encoding='utf-8')
        shutil.rmtree(w_conflict.root / 'keep')
        shutil.rmtree(w_conflict.root / 'packs' / 'keep')
        w_conflict.commit('worker removes keep', {'ARS-Tool': 'ars_scene_remove_object'})
        prev3 = self.repo.merge_preview(self.repo.line_branch('w-del-vs-edit'))
        self.assertTrue(any(c['path'] == 'keep/model.xml' and c['kind'] == 'delete_vs_edit' for c in prev3['conflicts']))

    def test_log_md_positional_union_keeps_repeated_lines(self):
        from ars.base.project.scene_merge import merge_log_md
        base = b'# Log\n## Entry 1\n- ok\n'
        mine = b'# Log\n## Entry 1\n- ok\n## Entry 2\n- ok\n'
        theirs = b'# Log\n## Entry 1\n- ok\n## Entry 3\n- ok\n'
        merged = merge_log_md(base, mine, theirs).decode('utf-8')
        self.assertEqual(merged.splitlines(), ['# Log', '## Entry 1', '- ok', '## Entry 2', '- ok', '## Entry 3', '- ok'])

    def test_reference_errors_checked_against_candidate_tree_exact_paths(self):
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.05])
        line = self.repo.line_add('w-ref-err')
        # Delete packs/cup/manifest.json in a raw git commit while keeping cup in scene.json.
        # Notice packs/cup/manifest.json STILL exists on main's working tree!
        (line.root / 'packs' / 'cup' / 'manifest.json').unlink()
        line.git('add', '-A')
        line.git('commit', '-q', '--no-verify', '-m', 'break cup pack ref', env=line._author_env())
        prev = self.repo.merge_preview(self.repo.line_branch('w-ref-err'))
        self.assertTrue(any('packs/cup/manifest.json' in e for e in prev['errors']), prev['errors'])

        # Also ensure a substring match against an existing tree file does NOT hide a missing path
        line2 = self.repo.line_add('w-ref-sub')
        s2 = line2.scene()
        s2['objects'].append({'name': 'ghost', 'pack': 'packs/cup/manifest.json.missing', 'source_root': '.'})
        line2.scene_json.write_text(json.dumps(s2, indent=2) + '\n', encoding='utf-8')
        line2.git('add', '-A')
        line2.git('commit', '-q', '--no-verify', '-m', 'add ghost bad pack', env=line2._author_env())
        prev2 = self.repo.merge_preview(self.repo.line_branch('w-ref-sub'))
        self.assertTrue(any('packs/cup/manifest.json.missing' in e for e in prev2['errors']), prev2['errors'])

    def test_agent_size_budget_excludes_line_worktrees(self):
        from ars.front.agent_terminal.tools.scene import SceneTools
        agent_dir = self.repo.prepare_agent_dir()
        own = agent_dir / 'own.txt'
        own.write_bytes(b'x' * 123)
        line_dir = agent_dir / 'lines' / 'w-big'
        line_dir.mkdir(parents=True, exist_ok=True)
        (line_dir / 'big.bin').write_bytes(b'y' * 50_000)
        self.assertEqual(SceneTools._agent_used_bytes(agent_dir), 123)

    def test_disjoint_adds_merge_cleanly(self):
        line = self.repo.line_add('w1-cup')
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], half=(0.4, 0.3, 0.4), free=False)
        _add_box(line, 'cup', [0.1, 0.0, 0.85])
        preview = self.repo.merge_preview(self.repo.line_branch('w1-cup'), scope={'names': ['cup']})
        self.assertEqual(preview['conflicts'], [])
        self.assertEqual(preview['outside_scope'], [])
        self.assertEqual([a['name'] for a in preview['diff']['added']], ['cup'])
        made = self.repo.merge_commit(self.repo.line_branch('w1-cup'), subject='merge cup', trailers={'ARS-Tool': 'test'})
        parents = self.repo.git('rev-list', '--parents', '-n', '1', made['commit']).split()
        self.assertEqual(len(parents), 3)  # commit + 2 parents
        names = [o['name'] for o in self.repo.scene()['objects']]
        self.assertEqual(names, ['table', 'cup'])

    def test_same_entity_conflict_and_resolve(self):
        _add_box(self.repo, 'box_a', [0.0, 0.0, 0.1])
        line = self.repo.line_add('w1-box')
        # Main moves box_a
        s_main = self.repo.scene()
        s_main['objects'][0]['position'] = [1.0, 0.0, 0.1]
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main move box_a', {'ARS-Tool': 'test'})
        # Line moves box_a differently
        s_line = line.scene()
        s_line['objects'][0]['position'] = [2.0, 0.0, 0.1]
        line.scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        line.commit('line move box_a', {'ARS-Tool': 'test'})

        preview = self.repo.merge_preview(self.repo.line_branch('w1-box'))
        self.assertEqual(len(preview['conflicts']), 1)
        self.assertEqual(preview['conflicts'][0]['entity'], 'box_a')
        self.assertEqual(preview['conflicts'][0]['kind'], 'edit_conflict')
        with self.assertRaisesRegex(SceneRepoError, 'unresolved merge conflicts'):
            self.repo.merge_commit(self.repo.line_branch('w1-box'), subject='bad', trailers={})
        made = self.repo.merge_commit(self.repo.line_branch('w1-box'), subject='take theirs',
                                      trailers={}, resolve={'box_a': 'theirs'})
        self.assertEqual(self.repo.head(), made['commit'])
        self.assertEqual(self.repo.scene()['objects'][0]['position'], [2.0, 0.0, 0.1])

    def test_resolved_entity_is_taken_whole_from_one_side(self):
        """T31 grey_sack: both sides added the object with different meshes and look materials; resolve theirs must
        give the line's files only, not the union (HEAD's Bag mesh and Bag material beside canvas/braid)."""
        line = self.repo.line_add('w2-sack')

        def add_sack(repo, pos, materials):
            entry = _write_box_object(repo.root, 'sack')
            entry.update(position=pos, quaternion=[0.0, 0.0, 0.0, 1.0])
            for m in materials:
                (repo.root / 'sack' / 'meshes').mkdir(exist_ok=True)
                (repo.root / 'sack' / 'meshes' / f'sack_{m}.obj').write_text(f'# {m}\n', encoding='utf-8')
            look = {'schema': 'scene-recon.look.v2', 'object': 'sack',
                    'materials': {m: {'source': 'frame 1', 'base_color': [0.1, 0.1, 0.1]} for m in materials},
                    'assign': [{'geoms': f'sack_{m}', 'material': m} for m in materials]}
            (repo.root / 'evidence' / 'look').mkdir(parents=True, exist_ok=True)
            (repo.root / 'evidence' / 'look' / 'sack.json').write_text(json.dumps(look, indent=1) + '\n', encoding='utf-8')
            scene = repo.scene()
            scene['objects'].append(entry)
            repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
            return repo.commit('add sack', {'ARS-Tool': 'ars_scene_add_object'})

        add_sack(self.repo, [0.0, 0.0, 0.1], ['Bag'])
        add_sack(line, [0.5, 0.0, 0.1], ['canvas', 'braid'])
        branch = self.repo.line_branch('w2-sack')
        self.assertIn('sack', {c['entity'] for c in self.repo.merge_preview(branch)['conflicts']})
        made = self.repo.merge_commit(branch, subject='take theirs', trailers={}, resolve={'sack': 'theirs'})
        files = lambda rev: sorted(p for p in self.repo.git('ls-tree', '-r', '--name-only', rev).splitlines()
                                   if 'sack' in p)
        self.assertEqual(files(made['commit']), files(line.head()))
        self.assertEqual(self.repo.show(made['commit'], 'evidence/look/sack.json'), line.show('HEAD', 'evidence/look/sack.json'))
        self.assertEqual(self.repo.scene()['objects'], line.scene()['objects'])

    def test_whole_resolve_keeps_a_texture_another_look_cites(self):
        def look(repo, name, materials, textures=()):
            doc = {'schema': 'scene-recon.look.v2', 'object': name, 'assign': [{'geoms': '*', 'material': m} for m in materials],
                   'materials': {m: {'source': 'frame 1', 'base_color': [0.1, 0.1, 0.1]} for m in materials}}
            for m, tex in zip(materials, textures):
                doc['materials'][m]['base_color_texture'] = {'path': tex, 'projection': 'planar_xy', 'size': [0.5, 0.5]}
            (repo.root / 'evidence' / 'look').mkdir(parents=True, exist_ok=True)
            (repo.root / 'evidence' / 'look' / f'{name}.json').write_text(json.dumps(doc) + '\n', encoding='utf-8')

        _add_box(self.repo, 'sack', [0.0, 0.0, 0.1])
        _add_box(self.repo, 'crate', [0.5, 0.0, 0.1])
        line = self.repo.line_add('w2-sack-tex')
        tex = self.repo.root / 'evidence' / 'look' / 'tex' / 'sack' / 'shared.png'
        tex.parent.mkdir(parents=True)
        tex.write_bytes(b'png')
        look(self.repo, 'sack', ['Bag'], ['evidence/look/tex/sack/shared.png'])
        look(self.repo, 'crate', ['wood'], ['evidence/look/tex/sack/shared.png'])
        self.repo.commit('looks', {'ARS-Tool': 'ars_scene_set_look'})
        look(line, 'sack', ['canvas'])
        line.commit('line sack look', {'ARS-Tool': 'ars_scene_set_look'})
        branch = self.repo.line_branch('w2-sack-tex')
        self.assertEqual(self.repo.merge_preview(branch, resolve={'sack': 'theirs'})['whole_resolved'], {'sack': 'theirs'})
        made = self.repo.merge_commit(branch, subject='take theirs', trailers={}, resolve={'sack': 'theirs'})
        self.assertEqual(self.repo.show(made['commit'], 'evidence/look/sack.json'), line.show('HEAD', 'evidence/look/sack.json'))
        self.assertEqual(self.repo.show(made['commit'], 'evidence/look/tex/sack/shared.png'), 'png')
        self.assertIn('crate', self.repo.show(made['commit'], 'evidence/look/crate.json'))

    def test_whole_resolve_moves_an_entry_between_collections(self):
        from ars.base.project.scene_merge import _set_entity_entry
        scene = {'objects': [{'name': 'a'}, {'name': 'b'}], 'softs': [{'name': 'c'}]}
        _set_entity_entry(scene, 'a', {'softs': [{'name': 'c'}, {'name': 'a', 'young': 1}]})
        self.assertEqual(scene, {'objects': [{'name': 'b'}], 'softs': [{'name': 'c'}, {'name': 'a', 'young': 1}]})
        _set_entity_entry(scene, 'b', {'objects': [{'name': 'b', 'x': 1}]})
        self.assertEqual(scene['objects'], [{'name': 'b', 'x': 1}])
        _set_entity_entry(scene, 'c', {})
        self.assertEqual(scene['softs'], [{'name': 'a', 'young': 1}])

    def test_show_many_missing_tree_and_line_breaks(self):
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.1])
        text, missing, tree = self.repo.show_many([('HEAD', 'scene.json'), ('HEAD', 'nope.txt'), ('HEAD', 'packs')])
        self.assertEqual(json.loads(text), self.repo.scene())
        self.assertEqual((missing, tree), (None, None))
        with self.assertRaises(SceneRepoError):
            self.repo.show_many([('HEAD', 'scene.json\nHEAD:packs/cup/manifest.json')])

    def test_both_sides_edit_scene_json_merges_with_windows_text_pipes(self):
        from unittest import mock
        from ars.base.project import scene_repo as scene_repo_module
        _add_box(self.repo, 'balcony_floor', [0.0, 0.0, 0.05], half=(1.0, 1.0, 0.05), free=False)
        scene = self.repo.scene()
        scene['scene_anchor'] = 'balcony_floor'
        self.repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('anchor', {'ARS-Tool': 'test'})
        line = self.repo.line_add('w4-balcony_table')
        _add_box(line, 'balcony_table', [0.5, 0.0, 0.5], half=(0.3, 0.3, 0.4), free=False)
        s_line = line.scene()
        s_line['scene_anchor'] = 'balcony_table'
        line.scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        line.commit('line anchor', {'ARS-Tool': 'test'})
        _add_box(self.repo, 'grey_sofa', [-0.5, 0.0, 0.4], half=(0.8, 0.4, 0.4), free=False)
        s_main = self.repo.scene()
        s_main['scene_anchor'] = 'grey_sofa'
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main anchor', {'ARS-Tool': 'test'})

        real_run = scene_repo_module.subprocess.run
        stdins = []

        def windows_text_pipes(*args, input=None, text=False, **kwargs):
            if text and isinstance(input, str):
                input = input.replace('\n', '\r\n')
            stdins.append(input)
            return real_run(*args, input=input, text=text, **kwargs)

        branch = self.repo.line_branch('w4-balcony_table')
        with mock.patch.object(scene_repo_module.subprocess, 'run', windows_text_pipes):
            preview = self.repo.merge_preview(branch)
            self.assertEqual([c['entity'] for c in preview['conflicts']], ['scene_anchor'])
            made = self.repo.merge_commit(branch, subject='merge table', trailers={'ARS-Tool': 'test'},
                                          resolve={'balcony_table': 'theirs', 'scene_anchor': 'mine'})
        self.assertEqual(self.repo.head(), made['commit'])
        self.assertFalse([s for s in stdins if isinstance(s, str) or (s and b'\r' in s)])
        merged = self.repo.scene()
        self.assertEqual([o['name'] for o in merged['objects']], ['balcony_floor', 'grey_sofa', 'balcony_table'])
        self.assertEqual(merged['scene_anchor'], 'grey_sofa')

    def test_reverted_merge_applies_again_from_the_old_base(self):
        """T29: a merge whose reload failed is reverted; its line is then an ancestor of HEAD. From the old base a preview
        applies the line again, and ars_line_sync keeps the line's work instead of fast-forwarding onto the revert."""
        line = self.repo.line_add('w3-cup')
        _add_box(line, 'cup', [0.1, 0.0, 0.85])
        branch = self.repo.line_branch('w3-cup')
        base = self.repo.merge_preview(branch)['base']
        made = self.repo.merge_commit(branch, subject='merge cup', trailers={})
        self.repo.git('revert', '-m', '1', '--no-edit', made['commit'], env=self.repo._author_env())
        self.assertEqual(self.repo.scene()['objects'], [])
        self.assertTrue(self.repo.merge_preview(branch)['nothing_to_merge'])
        again = self.repo.merge_preview(branch, base=base)
        self.assertEqual(([a['name'] for a in again['diff']['added']], again['nothing_to_merge']), (['cup'], False))
        synced = line.line_sync(self.repo.head(), base=base)
        self.assertEqual(synced['status'], 'MERGED')
        self.assertEqual([o['name'] for o in line.scene()['objects']], ['cup'])
        self.repo.merge_commit(branch, subject='merge cup again', trailers={})
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['cup'])

    def test_delete_vs_edit_conflict_and_resolve(self):
        _add_box(self.repo, 'box_a', [0.0, 0.0, 0.1])
        line = self.repo.line_add('w1-del')
        # Main deletes box_a
        s_main = self.repo.scene()
        s_main['objects'] = []
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main delete box_a', {'ARS-Tool': 'test'})
        # Line edits box_a
        s_line = line.scene()
        s_line['objects'][0]['position'] = [0.5, 0.5, 0.1]
        line.scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        line.commit('line move box_a', {'ARS-Tool': 'test'})

        preview = self.repo.merge_preview(self.repo.line_branch('w1-del'))
        self.assertEqual(len(preview['conflicts']), 1)
        self.assertEqual((preview['conflicts'][0]['entity'], preview['conflicts'][0]['kind']), ('box_a', 'delete_vs_edit'))
        # Resolve mine -> deleted; preview with resolve theirs -> kept
        p_theirs = self.repo.merge_preview(self.repo.line_branch('w1-del'), resolve={'box_a': 'theirs'})
        self.assertEqual(p_theirs['conflicts'], [])
        self.assertEqual([a['name'] for a in p_theirs['diff']['added']], ['box_a'])
        self.repo.merge_commit(self.repo.line_branch('w1-del'), subject='keep delete', trailers={}, resolve={'box_a': 'mine'})
        self.assertEqual(self.repo.scene()['objects'], [])

    def test_lighting_keys_merge_cleanly_and_clash_reports_conflict(self):
        s0 = self.repo.scene()
        s0['lighting'] = {'sun': {'intensity': 1.0, 'azimuth': 30}, 'exposure': 1.0}
        self.repo.scene_json.write_text(json.dumps(s0, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('base lighting', {'ARS-Tool': 'test'})
        line = self.repo.line_add('w1-light')
        # Main edits sun.intensity
        sm = self.repo.scene()
        sm['lighting']['sun']['intensity'] = 2.0
        self.repo.scene_json.write_text(json.dumps(sm, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main sun', {'ARS-Tool': 'test'})
        # Line edits ambient + exposure (disjoint from sun.intensity)
        sl = line.scene()
        sl['lighting']['ambient'] = 0.4
        sl['lighting']['exposure'] = 1.25
        line.scene_json.write_text(json.dumps(sl, indent=2) + '\n', encoding='utf-8')
        line.commit('line ambient+exposure', {'ARS-Tool': 'test'})

        preview = self.repo.merge_preview(self.repo.line_branch('w1-light'))
        self.assertEqual(preview['conflicts'], [])
        self.repo.merge_commit(self.repo.line_branch('w1-light'), subject='merge light', trailers={})
        merged_light = self.repo.scene()['lighting']
        self.assertEqual(merged_light['sun']['intensity'], 2.0)
        self.assertEqual(merged_light['ambient'], 0.4)
        self.assertEqual(merged_light['exposure'], 1.25)

    def test_log_md_union_merge(self):
        (self.repo.root / 'log.md').write_text('# Log\n- start\n', encoding='utf-8')
        self.repo.commit('base log', {'ARS-Tool': 'test'})
        line = self.repo.line_add('w1-log')
        (self.repo.root / 'log.md').write_text('# Log\n- start\n- main note\n', encoding='utf-8')
        self.repo.commit('main log', {'ARS-Tool': 'test'})
        (line.root / 'log.md').write_text('# Log\n- start\n- line note\n', encoding='utf-8')
        line.commit('line log', {'ARS-Tool': 'test'})
        self.repo.merge_commit(self.repo.line_branch('w1-log'), subject='merge log', trailers={})
        text = (self.repo.root / 'log.md').read_text(encoding='utf-8')
        self.assertIn('- main note', text)
        self.assertIn('- line note', text)

    def test_two_lines_commit_in_parallel(self):
        line1 = self.repo.line_add('w1-par')
        line2 = self.repo.line_add('w2-par')

        def work(line_repo, prefix):
            commits = []
            for i in range(4):
                with line_repo.lock():
                    made = _add_box(line_repo, f'{prefix}_{i}', [float(i) * 0.2, 0.0 if prefix == 'a' else 1.0, 0.1])
                    commits.append(made['commit'])
            return commits

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(work, line1, 'a')
            f2 = pool.submit(work, line2, 'b')
            c1, c2 = f1.result(), f2.result()
        self.assertEqual(len(c1), 4)
        self.assertEqual(len(c2), 4)
        self.repo.merge_commit(self.repo.line_branch('w1-par'), subject='merge w1', trailers={})
        self.repo.merge_commit(self.repo.line_branch('w2-par'), subject='merge w2', trailers={})
        names = {o['name'] for o in self.repo.scene()['objects']}
        self.assertEqual(names, {f'a_{i}' for i in range(4)} | {f'b_{i}' for i in range(4)})

    def test_line_sync_ff_merge_and_conflict(self):
        line = self.repo.line_add('w1-sync')
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], free=False)
        # 1. Fast-forward when line has no commits
        r_ff = line.line_sync(self.repo.head())
        self.assertEqual(r_ff['status'], 'FAST_FORWARD')
        self.assertEqual(line.head(), self.repo.head())
        # 2. Clean 3-way merge when both sides add disjoint objects
        _add_box(self.repo, 'lamp', [0.4, 0.0, 0.8])
        _add_box(line, 'cup', [0.0, 0.0, 0.85])
        r_m = line.line_sync(self.repo.head())
        self.assertEqual(r_m['status'], 'MERGED')
        self.assertEqual({o['name'] for o in line.scene()['objects']}, {'table', 'lamp', 'cup'})
        # 3. Conflict leaves line HEAD untouched
        head_before = line.head()
        sm = self.repo.scene()
        sm['objects'][0]['position'] = [1.0, 0.0, 0.4]
        self.repo.scene_json.write_text(json.dumps(sm, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main move table', {'ARS-Tool': 'test'})
        sl = line.scene()
        sl['objects'][0]['position'] = [2.0, 0.0, 0.4]
        line.scene_json.write_text(json.dumps(sl, indent=2) + '\n', encoding='utf-8')
        line.commit('line move table', {'ARS-Tool': 'test'})
        head_line = line.head()
        r_c = line.line_sync(self.repo.head())
        self.assertEqual(r_c['status'], 'CONFLICT')
        self.assertEqual(r_c['conflicts'][0]['entity'], 'table')
        self.assertEqual(line.head(), head_line)

    def test_outside_scope_and_neighbours_changed(self):
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], half=(0.4, 0.3, 0.4), free=False)
        line = self.repo.line_add('w1-scope')
        # Main adds plate near [0.1, 0.0, 0.85]
        _add_box(self.repo, 'plate', [0.15, 0.0, 0.85])
        # Line adds cup (in scope, near plate) AND stray_mug (outside scope.names and outside region)
        _add_box(line, 'cup', [0.1, 0.0, 0.85])
        _add_box(line, 'stray_mug', [5.0, 5.0, 0.85])
        preview = self.repo.merge_preview(
            self.repo.line_branch('w1-scope'),
            scope={'names': ['cup*'], 'region': [-1, -1, 0, 1, 1, 2]},
        )
        targets = {e['target'] for e in preview['outside_scope']}
        self.assertIn('stray_mug', targets)
        self.assertNotIn('cup', targets)
        neigh = {n['neighbour']: n['near'] for n in preview['neighbours_changed']}
        self.assertIn('plate', neigh)
        self.assertEqual(neigh['plate'][0]['entity'], 'cup')


class LineReadsAndToolsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        td = _temp_dir()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / 'scene'
        self.repo = _init_scene_repo(self.root)
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], half=(0.4, 0.3, 0.4), free=False)

    async def test_ars_scene_and_ars_state_resolve_to_line_not_live_editor(self):
        line = self.repo.line_add('w1-read')
        _add_box(line, 'cup', [0.1, 0.0, 0.85])
        # Build ArsTools whose bridge.state() would FAIL if called (proving line reads never touch live editor)
        async def boom(*a, **k):
            raise AssertionError('live editor bridge must not be called for line reads')
        bridge = types.SimpleNamespace(
            startup=types.SimpleNamespace(config=self.repo.scene_json),
            state=boom, articulation=boom, manifest=boom, read=boom, control=boom,
        )
        tools = ArsTools(bridge, ask=boom)
        line_access = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2)
        tok = CALL_ACCESS.set(line_access)
        try:
            sc = await tools.ars_scene()
            self.assertIn('cup', sc['placement'])
            self.assertIn('table', sc['placement'])
            self.assertEqual(sc['time']['playback'], 'line')
            self.assertEqual(len(sc['placement']['cup']['aabb']), 2)
            st = await tools.ars_state(entity='cup')
            self.assertIn('cup', st['free_bodies'])
            self.assertAlmostEqual(st['free_bodies']['cup']['pose'][0], 0.1, places=4)
            self.assertEqual(st['playback'], 'line')
        finally:
            CALL_ACCESS.reset(tok)
        # Main scene still has only table
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table'])

    async def test_line_write_commits_and_reverts_on_headless_compile_failure(self):
        line = self.repo.line_add('w1-compile')
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)
        line_access = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2)
        tok = CALL_ACCESS.set(line_access)
        try:
            # Valid line write succeeds
            async def prep_ok(repo):
                return None
            def apply_ok(repo, ctx):
                entry = _write_box_object(repo.root, 'cup', broken=False)
                entry['position'] = [0.1, 0.0, 0.85]
                entry['quaternion'] = [0.0, 0.0, 0.0, 1.0]
                s = repo.scene(); s['objects'].append(entry)
                repo.scene_json.write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')
            res = await tools._scene_write('ars_scene_add_object', 'add', '', prep_ok, apply_ok, 'add cup')
            self.assertEqual(res['status'], 'COMMITTED')
            self.assertIn('cup', [o['name'] for o in line.scene()['objects']])

            # Broken MJCF fails headless compile and is automatically reverted on the line
            def apply_bad(repo, ctx):
                entry = _write_box_object(repo.root, 'bad_obj', broken=True)
                entry['position'] = [0.2, 0.0, 0.85]
                entry['quaternion'] = [0.0, 0.0, 0.0, 1.0]
                s = repo.scene(); s['objects'].append(entry)
                repo.scene_json.write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ToolError, 'line headless compile failed'):
                await tools._scene_write('ars_scene_add_object', 'add', '', prep_ok, apply_bad, 'add bad_obj')
            self.assertNotIn('bad_obj', [o['name'] for o in line.scene()['objects']])
        finally:
            CALL_ACCESS.reset(tok)

    async def test_overlapping_line_writes_keep_both_objects(self):
        """T31 w3: a slow add (cloth import, 92 s) prepared on HEAD, a fast add committed meanwhile, and the slow one
        then committed its stale scene.json over it (seven objects lost). A line's writes must not overlap."""
        line = self.repo.line_add('w3-race')
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)
        slow_prepared = asyncio.Event()

        def adder(name, x, delay):
            async def prepare(repo):  # like ars_scene_add_object: the scene it builds on, then a slow import
                scene = repo.scene()
                if delay:
                    slow_prepared.set()
                    await asyncio.sleep(delay)
                return scene

            def apply(repo, scene):
                entry = _write_box_object(repo.root, name)
                entry.update(position=[x, 0.0, 0.85], quaternion=[0.0, 0.0, 0.0, 1.0])
                scene['objects'].append(entry)
                repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
            return tools._scene_write('ars_scene_add_object', 'add', '', prepare, apply, f'add {name}')

        async def fast_after_slow_started():
            await slow_prepared.wait()
            return await adder('screws', 0.2, 0)

        tok = CALL_ACCESS.set(tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2))
        try:
            await asyncio.gather(adder('cloth', -0.2, 0.5), fast_after_slow_started())
        finally:
            CALL_ACCESS.reset(tok)
        self.assertEqual(sorted(o['name'] for o in line.scene()['objects']), ['cloth', 'screws', 'table'])

    async def test_line_write_refuses_a_moved_head_and_discards_a_failed_apply(self):
        """The HEAD check runs under the repository lock; a failed apply leaves the line clean (discard under the lock)."""
        line = self.repo.line_add('w3-head')
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)

        async def moving_prepare(repo):
            repo.git('commit', '--allow-empty', '-q', '-m', 'moved elsewhere', env=repo._author_env())
            return None

        def failing_apply(repo, _):
            (repo.root / 'stray.txt').write_text('x', encoding='utf-8')
            raise RuntimeError('apply failed')

        async def plain_prepare(repo):
            return None

        tok = CALL_ACCESS.set(tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2))
        try:
            with self.assertRaisesRegex(ToolError, 'HEAD moved'):
                await tools._scene_write('ars_scene_add_object', 'add', '', moving_prepare, failing_apply, 'add')
            with self.assertRaisesRegex(RuntimeError, 'apply failed'):
                await tools._scene_write('ars_scene_add_object', 'add', '', plain_prepare, failing_apply, 'add')
        finally:
            CALL_ACCESS.reset(tok)
        self.assertEqual(line.dirty(), '')
        self.assertEqual(line.git('log', '-1', '--format=%s'), 'moved elsewhere')

    async def test_set_look_on_a_line_commits_to_the_line_only(self):
        """ars_scene_set_look from a line worker goes through _scene_write's line branch (no reloader, headless compile)
        and lands in the line's evidence/look/, texture included; the main scene is untouched."""
        import io
        from PIL import Image
        line = self.repo.line_add('w1-look')
        _add_box(line, 'cup', [0.1, 0.0, 0.85])
        buf = io.BytesIO()
        Image.new('RGB', (8, 8), (120, 80, 40)).save(buf, format='PNG')
        (line.prepare_agent_dir() / 'oak.png').write_bytes(buf.getvalue())
        look = {'schema': 'scene-recon.look.v2', 'object': 'cup', 'assign': [{'geoms': '*', 'material': 'oak'}],
                'materials': {'oak': {'base_color': [0.4, 0.25, 0.15], 'roughness': 0.5, 'source': 'frame 1',
                                      'base_color_texture': {'path': 'evidence/look/tex/cup/oak.png',
                                                             'projection': 'planar_xy', 'size': [0.5, 0.5]}}}}
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)
        main_head = self.repo.head()
        tok = CALL_ACCESS.set(tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2))
        try:
            res = await tools.ars_scene_set_look('cup', look, {'evidence/look/tex/cup/oak.png': 'oak.png'})
        finally:
            CALL_ACCESS.reset(tok)
        self.assertEqual((res['status'], res['lease']), ('COMMITTED', {'policy': 'line', 'state': 'line'}))
        self.assertEqual(res['commit'], line.head())
        self.assertIn('ARS-Line: worker', line.git('log', '-1', '--format=%B'))
        self.assertEqual(json.loads(line.show('HEAD', 'evidence/look/cup.json'))['object'], 'cup')
        self.assertEqual((line.root / 'evidence/look/tex/cup/oak.png').read_bytes(), buf.getvalue())
        self.assertIn('evidence/look/tex/cup/oak.png', line.git('ls-files', 'evidence/look').splitlines())
        self.assertEqual(self.repo.head(), main_head)
        self.assertFalse((self.root / 'evidence' / 'look').exists())

    async def test_worker_replaces_a_skeleton_proxy_and_merges_without_conflict(self):
        """The coordinator commits a proxy box before delegating; the worker's line (branched from that HEAD) replaces it
        with ars_scene_add_object(replace=true) under the same name. The proxy's files leave, the coordinator's own later
        edit to a neighbour proxy survives, and the merge has no conflict. The line write never reads the live editor."""
        import sys
        _add_box(self.repo, 'sofa', [1.0, -1.5, 0.4], half=(0.7, 0.4, 0.4), free=False)
        line = self.repo.line_add('w2-sofa')
        self.assertIn('sofa/model.xml', line.git('ls-files').split())

        async def boom(*a, **k):
            raise AssertionError('a line write must not read the live editor')
        startup = types.SimpleNamespace(config=self.repo.scene_json, interpreter=sys.executable,
                                        context=types.SimpleNamespace(temporary=None))
        tools = ArsTools(types.SimpleNamespace(startup=startup, state=boom, read=boom), ask=lambda *a: True)
        spec = {'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [0.7, 0.4, 0.2], 'pos': [0, 0, 0.2]},
                                                {'type': 'box', 'size': [0.7, 0.1, 0.3], 'pos': [0, 0.3, 0.5]}]}
        tok = CALL_ACCESS.set(tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2))
        try:
            res = await tools.ars_scene_add_object(name='sofa', spec=spec, position=[1.0, -1.5, 0.0], replace=True)
        finally:
            CALL_ACCESS.reset(tok)
        self.assertEqual(res['status'], 'COMMITTED')
        self.assertNotIn('sofa/model.xml', line.git('ls-files').split())

        main = self.repo.scene()
        main['objects'][0]['position'] = [0.1, 0.0, 0.4]  # the coordinator nudges the table proxy meanwhile
        self.repo.scene_json.write_text(json.dumps(main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main moves table proxy', {'ARS-Tool': 'test'})

        branch = self.repo.line_branch('w2-sofa')
        preview = self.repo.merge_preview(branch, scope={'names': ['sofa']})
        self.assertEqual((preview['conflicts'], preview['outside_scope']), ([], []))
        self.assertEqual([c['name'] for c in preview['diff']['changed']], ['sofa'])
        self.repo.merge_commit(branch, subject='merge sofa', trailers={'ARS-Tool': 'test'})
        files = self.repo.git('ls-files').split()
        self.assertNotIn('sofa/model.xml', files)
        objects = {o['name']: o for o in self.repo.scene()['objects']}
        self.assertEqual(objects['sofa']['position'], [1.0, -1.5, 0.0])
        self.assertEqual(objects['table']['position'], [0.1, 0.0, 0.4])
        self.assertIn(objects['sofa']['pack'], files)

    def test_line_worker_tool_catalogue_and_refusals(self):
        line_access = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line='/tmp/fake-line')
        listed = {t['name'] for t in ArsTools.catalogue(line_access)}
        self.assertTrue({'ars_scene', 'ars_state', 'ars_scene_object_model', 'ars_scene_add_object',
                         'ars_scene_move_object', 'ars_scene_set_lighting', 'ars_line_sync',
                         'ars_asset_stage', 'ars_asset_check', 'ars_docs_read'} <= listed)
        # Parent-only and live-sim tools must NOT be offered on a line
        self.assertFalse({'ars_scene_set_robots', 'ars_scene_write_records',
                          'ars_delegate', 'ars_delegate_merge', 'ars_play', 'ars_step', 'ars_act',
                          'ars_tcp_target', 'ars_trial_mark', 'ars_checks'} & listed)
        # No expected_head required on a line; advisory scope never blocks object writes
        self.assertIsNone(ArsTools.refusal('ars_scene_move_object', {'name': 'anything', 'position': [0, 0, 0]}, line_access))
        # Scene-level evidence (video/task card) is refused on a line; object evidence is allowed
        self.assertIn('coordinator-only', ArsTools.refusal('ars_scene_write_evidence',
                      {'object': 'video', 'scope': 'scene', 'kind': 'cameras', 'payload': {}}, line_access))
        self.assertIsNone(ArsTools.refusal('ars_scene_write_evidence',
                          {'object': 'cup', 'scope': 'object', 'kind': 'limitations', 'payload': []}, line_access))
        self.assertIn('not available on a worker line', ArsTools.refusal('ars_scene_set_robots', {}, line_access))
        self.assertIn('not available on a worker line', ArsTools.refusal('ars_delegate', {'brief': 'x'}, line_access))

    async def test_line_render_compare_frames_reads_the_coordinators_video(self):
        """A line worktree has no .recon/: ars_recording_render compare_frames decodes the main scene's source video and
        writes the side-by-side image into the line's .agent/, returned as image content."""
        from unittest.mock import patch
        import av
        import numpy as np
        from PIL import Image
        from ars.front.agent_terminal.tools import scene as scene_tools
        from ars.front.agent_terminal.tools.core import McpContent
        inputs = self.root.parent / 'inputs'
        inputs.mkdir()
        with av.open(str(inputs / 'ego.mp4'), 'w') as container:
            stream = container.add_stream('mpeg4', rate=30)
            stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
            for i in range(3):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 60 * i, np.uint8), format='rgb24')))
            container.mux(stream.encode())
        (self.root / '.recon').mkdir(exist_ok=True)
        (self.root / '.recon' / 'workspace.json').write_text(json.dumps({'inputs': {'root': str(inputs), 'files': {'ego.mp4': ''}}}))
        line = self.repo.line_add('w1-compare')
        self.assertIsNone(line.workspace())

        async def video(tools, group, *args, cwd=None):
            out = Path(args[args.index('--out') + 1])
            still = dict(view='ego', time_s=0., path=str(out.with_name(out.stem + '-ego-0.00s.png')))
            Image.new('RGB', (32, 24), (90, 90, 90)).save(still['path'])
            return dict(schema='ars.recording-video.v1', video=None, stills=[still], status='PASS'), {}
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)
        tok = CALL_ACCESS.set(tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2))
        try:
            with patch.object(scene_tools.SceneTools, '_ars', video):
                res = await tools.ars_recording_render('cmp/a.mp4', compare_frames=[2])
        finally:
            CALL_ACCESS.reset(tok)
        self.assertIsInstance(res, McpContent)
        self.assertEqual([b['type'] for b in res], ['image', 'text'])
        (row,) = json.loads(res[-1]['text'])['compare']
        self.assertEqual((row['frame'], row['view'], row['path'], row['size']), (2, 'ego', 'cmp/a-frame2-ego.jpg', [32 + 4 + 32, 24 + 18]))
        self.assertTrue((line.root / '.agent' / 'cmp' / 'a-frame2-ego.jpg').is_file())


class DelegationLineWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        td = _temp_dir()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / 'scene'
        self.repo = _init_scene_repo(self.root)
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], half=(0.4, 0.3, 0.4), free=False)

    async def test_delegate_continue_merge_and_sync_end_to_end(self):
        class MiniBackend:
            def __init__(self):
                self.usage = {'input': 100, 'cached_input': 0, 'output': 50}
                self.turn = None
            async def interrupt(self): self.turn = None
            async def close(self): self.turn = None

        class MiniService:
            def __init__(self, repo, script):
                self.log, self.port, self.count, self.script = EventLog(), 9, 1, script
                self.repo = repo
                self.tools = types.SimpleNamespace(
                    _main_repo=lambda: repo,
                    _repo=lambda: repo,
                    _agent_dir=lambda r: r.prepare_agent_dir(),
                )
                self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation={'budget_tokens': 50_000})}
                self.step_interrupt, self.recorders = None, {}
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                self.count += 1
                self.sessions[self.count] = types.SimpleNamespace(
                    number=self.count, active=True, worker=worker, backend=MiniBackend(), cwd=cwd)
                return self.count
            async def send(self, text, session, origin, origin_session):
                self.sessions[session].backend.turn = 'U'
                asyncio.get_running_loop().create_task(self.script(self, self.sessions[session], text))
            async def cancel_tools(self, number):
                self.sessions[number].active = False

        calls = []

        async def worker_script(svc, session, text):
            line_repo = SceneRepo.open(Path(session.worker['line']) / 'scene.json')
            calls.append((session.worker['id'], text))
            if 'add cup' in text:
                _add_box(line_repo, 'cup', [0.1, 0.0, 0.85])
                (Path(session.cwd) / 'result.json').write_text(json.dumps({'status': 'done', 'entities': ['cup']}), encoding='utf-8')
            elif 'add saucer' in text:
                _add_box(line_repo, 'saucer', [0.1, 0.0, 0.80])
                (Path(session.cwd) / 'result.json').write_text(json.dumps({'status': 'done', 'entities': ['cup', 'saucer']}), encoding='utf-8')
            session.backend.turn = None
            svc.log.emit('done', session=session.number, turn='U', status='completed', usage=session.backend.usage)

        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        svc = MiniService(self.repo, worker_script)
        mgr = Delegations(svc)

        # 1. Start worker on its own line
        w = await mgr.start(parent, 'add cup', scope={'names': ['cup', 'saucer']})
        self.assertEqual(w['state'], 'running')
        self.assertEqual(w['branch'], f"line/{w['id']}")
        st = await mgr.status(parent, wait_s=5)
        self.assertEqual(st['ended'], [w['id']])

        # 2. Continue the SAME worker on its line with worker_id
        w_cont = await mgr.start(parent, 'add saucer', worker_id=w['id'])
        self.assertEqual(w_cont['id'], w['id'])
        st2 = await mgr.status(parent, wait_s=5)
        self.assertEqual(st2['ended'], [w['id']])

        # 3. Preview merge -> shows both cup and saucer added, 0 conflicts, 0 outside_scope; it is the preview prepared
        # when the continued worker ended (no merge at preview time)
        from unittest.mock import patch
        from ars.base.project import scene_merge
        self.assertIsNotNone(await mgr.workers[w['id']]['_prepared'])
        with patch.object(scene_merge, 'merge_trees', side_effect=AssertionError('merged at preview time')):
            prev = await mgr.merge(parent, w['id'], accept=False)
        self.assertFalse(prev['committed'])
        self.assertEqual(prev['conflicts'], [])
        self.assertEqual(prev['outside_scope'], [])
        self.assertEqual({a['name'] for a in prev['diff']['added']}, {'cup', 'saucer'})

        # 4. Accept merge -> commits 2-parent merge to main and removes worktree AND branch
        acc = await mgr.merge(parent, w['id'], accept=True)
        self.assertTrue(acc['committed'])
        self.assertEqual({o['name'] for o in self.repo.scene()['objects']}, {'table', 'cup', 'saucer'})
        self.assertFalse(Path(w['line']).exists())
        self.assertFalse(self.repo.line_branch_exists(w['id']))

    async def test_prepared_previews_are_taken_unless_head_moved(self):
        """A merge preview prepared when a worker ended is the coordinator's preview while HEAD and the line are its own:
        no merge at preview time. An accept moves HEAD and prepares the other workers' previews again; a coordinator
        commit after that makes the preview merge again, against the new HEAD."""
        from unittest.mock import patch
        from ars.base.project import scene_merge
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-plate', 's1-w2-x-cup')}
        _add_box(lines['s1-w1-x-plate'], 'plate', [0.2, 0.2, 0.81])
        _add_box(lines['s1-w2-x-cup'], 'cup', [-0.2, 0.0, 0.85])
        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo),
                                                sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='completed', merged=False, last_preview=None)
            mgr._prepare_preview(mgr.workers[wid])
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        plate, cup = mgr.workers['s1-w1-x-plate'], mgr.workers['s1-w2-x-cup']
        first = await plate['_prepared']
        never = patch.object(scene_merge, 'merge_trees', side_effect=AssertionError('merged at preview time'))
        with never:
            prev = await mgr.merge(parent, 's1-w1-x-plate')
        self.assertEqual((prev['mine'], [a['name'] for a in prev['diff']['added']]), (self.repo.head(), ['plate']))
        self.assertEqual(prev['physical'], first['physical'])
        old = cup['_prepared']
        made = await mgr.merge(parent, 's1-w1-x-plate', accept=True)
        self.assertTrue(made['committed'])
        self.assertIsNot(cup['_prepared'], old)  # HEAD moved: prepared again
        await cup['_prepared']
        with never:
            prev = await mgr.merge(parent, 's1-w2-x-cup')
        self.assertEqual((prev['mine'], [a['name'] for a in prev['diff']['added']]), (self.repo.head(), ['cup']))
        _add_box(self.repo, 'saucer', [-0.3, 0.3, 0.81])  # a coordinator commit: the prepared preview is old
        with never, self.assertRaises(AssertionError):
            await mgr.merge(parent, 's1-w2-x-cup')
        prev = await mgr.merge(parent, 's1-w2-x-cup')
        self.assertEqual(prev['mine'], self.repo.head())

    async def test_accept_refuses_when_head_moved_after_preview_and_requires_repreview(self):
        class MiniBackend:
            def __init__(self):
                self.usage = {'input': 10, 'cached_input': 0, 'output': 5}
                self.turn = None
            async def interrupt(self): self.turn = None
            async def close(self): self.turn = None

        class MiniService:
            def __init__(self, repo):
                self.log, self.port, self.count = EventLog(), 9, 1
                self.repo = repo
                self.tools = types.SimpleNamespace(_main_repo=lambda: repo, _repo=lambda: repo,
                                                   _agent_dir=lambda r: r.prepare_agent_dir())
                self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation={'budget_tokens': 50_000})}
                self.step_interrupt, self.recorders = None, {}
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                self.count += 1
                self.sessions[self.count] = types.SimpleNamespace(
                    number=self.count, active=True, worker=worker, backend=MiniBackend(), cwd=cwd)
                return self.count
            async def send(self, text, session, origin, origin_session):
                s = self.sessions[session]
                s.backend.turn = 'U'
                async def run():
                    line_repo = SceneRepo.open(Path(s.worker['line']) / 'scene.json')
                    name = 'cup' if 'cup' in text else 'plate'
                    x = 0.1 if name == 'cup' else -0.1
                    _add_box(line_repo, name, [x, 0.0, 0.85])
                    s.backend.turn = None
                    self.log.emit('done', session=s.number, turn='U', status='completed', usage=s.backend.usage)
                asyncio.get_running_loop().create_task(run())
            async def cancel_tools(self, number):
                self.sessions[number].active = False

        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        mgr = Delegations(MiniService(self.repo))
        w1 = await mgr.start(parent, 'add cup', scope={'names': ['cup']})
        w2 = await mgr.start(parent, 'add plate', scope={'names': ['plate']})
        await mgr.result(parent, w1['id'], wait_s=5)
        await mgr.result(parent, w2['id'], wait_s=5)

        # Accepting without any preview must be refused
        with self.assertRaisesRegex(ToolError, 're-preview'):
            await mgr.merge(parent, w1['id'], accept=True)

        # Preview w1, preview w2, accept w2, then accept w1: HEAD moved, so the accept re-previews and merges (T30)
        p1 = await mgr.merge(parent, w1['id'], accept=False)
        p2 = await mgr.merge(parent, w2['id'], accept=False)
        self.assertEqual(p1['mine'], p2['mine'])
        acc2 = await mgr.merge(parent, w2['id'], accept=True)
        self.assertTrue(acc2['committed'])

        # Direct SceneRepo.merge_commit with stale expected_parent still refuses
        with self.assertRaisesRegex(SceneRepoError, 'HEAD moved since preview.*re-preview'):
            self.repo.merge_commit(w1['branch'], subject='stale', trailers={}, expected_parent=p1['mine'])

        acc1 = await mgr.merge(parent, w1['id'], accept=True)
        self.assertTrue(acc1['committed'])
        self.assertEqual(acc1['mine'], acc2['commit'])
        self.assertRegex(acc1['note'], r'^HEAD moved since your preview \(\w{12} -> \w{12}\); re-previewed: 1 added.*; no conflicts$')
        self.assertIn('physical', acc1)
        self.assertEqual({o['name'] for o in self.repo.scene()['objects']}, {'table', 'plate', 'cup'})

    async def test_stop_children_during_starting_cleans_up_worktree_and_branch(self):
        entered_start = asyncio.Event()
        release_start = asyncio.Event()
        sends = []

        class MiniBackend:
            def __init__(self):
                self.usage = None
                self.turn = None
            async def interrupt(self): self.turn = None
            async def close(self): self.turn = None

        class SlowStartRepoService:
            def __init__(self, repo):
                self.log, self.port, self.count = EventLog(), 9, 1
                self.tools = types.SimpleNamespace(_main_repo=lambda: repo, _repo=lambda: repo,
                                                   _agent_dir=lambda r: r.prepare_agent_dir())
                self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation={'budget_tokens': 50_000})}
                self.step_interrupt, self.recorders = None, {}
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                entered_start.set()
                await release_start.wait()
                self.count += 1
                self.sessions[self.count] = types.SimpleNamespace(
                    number=self.count, active=True, worker=worker, backend=MiniBackend(), cwd=cwd)
                return self.count
            async def send(self, text, session, origin, origin_session):
                sends.append(session)
            async def cancel_tools(self, number):
                self.sessions[number].active = False

        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        svc = SlowStartRepoService(self.repo)
        mgr = Delegations(svc)
        task = asyncio.create_task(mgr.start(parent, 'add cup', scope={'names': ['cup']}))
        await asyncio.wait_for(entered_start.wait(), timeout=2)
        wid = next(iter(mgr.workers))
        line_dir = Path(mgr.workers[wid]['line'])
        self.assertEqual(mgr.workers[wid]['state'], 'starting')

        await mgr.stop_children(1, 'parent stopped')
        release_start.set()
        view = await asyncio.wait_for(task, timeout=2)

        self.assertEqual(view['state'], 'stopped')
        self.assertEqual(sends, [])
        self.assertFalse(svc.sessions[2].active)
        self.assertFalse(line_dir.exists())
        self.assertFalse(self.repo.line_branch_exists(wid))

    async def test_cleanup_on_failed_timeout_stopped_and_unique_ids_across_reruns(self):
        class MiniBackend:
            def __init__(self):
                self.usage = {'input': 10, 'cached_input': 0, 'output': 5}
                self.turn = None
            async def interrupt(self): self.turn = None
            async def close(self): self.turn = None

        class ScriptService:
            def __init__(self, repo, script, **deleg):
                self.log, self.port, self.count, self.script = EventLog(), 9, 1, script
                self.tools = types.SimpleNamespace(_main_repo=lambda: repo, _repo=lambda: repo,
                                                   _agent_dir=lambda r: r.prepare_agent_dir())
                self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation=deleg)}
                self.step_interrupt, self.recorders = None, {}
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                self.count += 1
                self.sessions[self.count] = types.SimpleNamespace(
                    number=self.count, active=True, worker=worker, backend=MiniBackend(), cwd=cwd)
                return self.count
            async def send(self, text, session, origin, origin_session):
                self.sessions[session].backend.turn = 'U'
                asyncio.get_running_loop().create_task(self.script(self, self.sessions[session], text))
            async def cancel_tools(self, number):
                self.sessions[number].active = False

        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)

        # 1. Two separate Delegations instances on the same workspace produce unique IDs & branches (no collision)
        async def noop_done(svc, s, text):
            s.backend.turn = None
            svc.log.emit('done', session=s.number, turn='U', status='completed', usage=s.backend.usage)

        mgr_a = Delegations(ScriptService(self.repo, noop_done))
        mgr_b = Delegations(ScriptService(self.repo, noop_done))
        wa = await mgr_a.start(parent, 'noop a')
        wb = await mgr_b.start(parent, 'noop b')
        self.assertNotEqual(wa['id'], wb['id'])
        self.assertNotEqual(wa['branch'], wb['branch'])
        await mgr_a.result(parent, wa['id'], wait_s=5)
        await mgr_b.result(parent, wb['id'], wait_s=5)
        # stop_children cleans up unmerged completed lines too
        await mgr_a.stop_children(1, 'session ended')
        await mgr_b.stop_children(1, 'session ended')
        self.assertFalse(Path(wa['line']).exists())
        self.assertFalse(self.repo.line_branch_exists(wa['id']))
        self.assertFalse(Path(wb['line']).exists())
        self.assertFalse(self.repo.line_branch_exists(wb['id']))

        # 2. Failed worker with 0 commits removes both worktree AND branch immediately
        async def fail_empty(svc, s, text):
            s.backend.turn = None
            svc.log.emit('done', session=s.number, turn='U', status='failed', usage=s.backend.usage)

        mgr_c = Delegations(ScriptService(self.repo, fail_empty))
        wc = await mgr_c.start(parent, 'fail empty')
        rc = await mgr_c.result(parent, wc['id'], wait_s=5)
        self.assertEqual(rc['state'], 'failed')
        self.assertFalse(Path(wc['line']).exists())
        self.assertFalse(self.repo.line_branch_exists(wc['id']))

        # 3. Timed-out worker WITH commits removes worktree immediately, keeps branch ref so parent can merge (or stop deletes it)
        orig_poll = delegate_module.POLL_S
        delegate_module.POLL_S = 0.02
        try:
            async def commit_then_hang(svc, s, text):
                line_repo = SceneRepo.open(Path(s.worker['line']) / 'scene.json')
                _add_box(line_repo, 'partial_box', [0.1, 0.0, 0.85])
                await asyncio.sleep(3600)

            mgr_d = Delegations(ScriptService(self.repo, commit_then_hang, timeout_s=0.15))
            wd = await mgr_d.start(parent, 'partial then timeout')
            rd = await mgr_d.result(parent, wd['id'], wait_s=5)
            self.assertEqual(rd['state'], 'timeout')
            self.assertFalse(Path(wd['line']).exists())
            self.assertTrue(self.repo.line_branch_exists(wd['id']))
            # Parent can still preview the kept branch, and stop_children deletes it
            prev_d = await mgr_d.merge(parent, wd['id'], accept=False)
            self.assertEqual([a['name'] for a in prev_d['diff']['added']], ['partial_box'])
            await mgr_d.stop_children(1, 'done')
            self.assertFalse(self.repo.line_branch_exists(wd['id']))
        finally:
            delegate_module.POLL_S = orig_poll

    async def test_line_sync_accepts_resolve_on_conflict(self):
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.85])
        line = self.repo.line_add('w-sync-res')

        # Both parent and worker move 'cup' to different positions -> edit_conflict
        s_main = self.repo.scene()
        for o in s_main['objects']:
            if o['name'] == 'cup':
                o['position'] = [0.2, 0.0, 0.85]
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main moves cup', {'ARS-Tool': 'ars_scene_move_object'})

        s_line = line.scene()
        for o in s_line['objects']:
            if o['name'] == 'cup':
                o['position'] = [-0.2, 0.0, 0.85]
        line.scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        line.commit('worker moves cup', {'ARS-Tool': 'ars_scene_move_object'})

        svc = types.SimpleNamespace(
            tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: line),
            sessions={},
        )
        mgr = Delegations(svc)
        worker_access = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2)

        # Without resolve: CONFLICT
        c = await mgr.sync_line(worker_access)
        self.assertEqual(c['status'], 'CONFLICT')
        self.assertEqual(tags.untagged(c, TOOLS['ars_line_sync'].fields), [])
        self.assertTrue(any(row['entity'] == 'cup' for row in c['conflicts']))

        # With resolve={'cup': 'theirs'} (theirs = parent HEAD): MERGED with parent's position
        m = await mgr.sync_line(worker_access, resolve={'cup': 'theirs'})
        self.assertEqual(m['status'], 'MERGED')
        self.assertEqual(m['conflicts'], [])
        self.assertEqual(tags.untagged(m, TOOLS['ars_line_sync'].fields), [])
        cup_pos = next(o['position'] for o in line.scene()['objects'] if o['name'] == 'cup')
        self.assertEqual(cup_pos, [0.2, 0.0, 0.85])

    async def test_line_sync_waits_for_a_line_write_in_progress(self):
        """ars_line_sync holds the line's write lock: a sync during a slow write runs after it, instead of moving the
        line HEAD under it (the write would then refuse, or without the HEAD check commit a stale scene.json)."""
        line = self.repo.line_add('w-sync-lock')
        _add_box(self.repo, 'mug', [0.3, 0.0, 0.85])
        bridge = types.SimpleNamespace(startup=types.SimpleNamespace(config=self.repo.scene_json))
        tools = ArsTools(bridge, ask=lambda *a: True)
        mgr = Delegations(types.SimpleNamespace(
            tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: line), sessions={}))
        worker_access = tags.FULL._replace(classes=tags.WORKER_CLASSES | {'line-sync'}, line=str(line.root), session=2)
        prepared = asyncio.Event()

        async def prepare(repo):
            scene = repo.scene()
            prepared.set()
            await asyncio.sleep(0.5)
            return scene

        def apply(repo, scene):
            entry = _write_box_object(repo.root, 'cloth')
            entry.update(position=[-0.2, 0.0, 0.85], quaternion=[0.0, 0.0, 0.0, 1.0])
            scene['objects'].append(entry)
            repo.scene_json.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')

        async def sync_after_prepare():
            await prepared.wait()
            return await mgr.sync_line(worker_access)

        tok = CALL_ACCESS.set(worker_access)
        try:
            wrote, synced = await asyncio.gather(
                tools._scene_write('ars_scene_add_object', 'add', '', prepare, apply, 'add cloth'), sync_after_prepare())
        finally:
            CALL_ACCESS.reset(tok)
        self.assertEqual((wrote['status'], synced['status']), ('COMMITTED', 'MERGED'))
        self.assertEqual(synced['whole_resolved'], {})
        self.assertEqual(sorted(o['name'] for o in line.scene()['objects']), ['cloth', 'mug', 'table'])

    async def test_failed_merge_names_next_step_and_blocks_no_other_worker(self):
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.85])
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-cup', 's1-w2-x-plate')}
        s_main = self.repo.scene()
        s_main['objects'][1]['position'] = [0.2, 0.0, 0.85]
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main moves cup', {'ARS-Tool': 'test'})
        s_line = lines['s1-w1-x-cup'].scene()
        s_line['objects'][1]['position'] = [-0.2, 0.0, 0.85]
        lines['s1-w1-x-cup'].scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        lines['s1-w1-x-cup'].commit('worker moves cup', {'ARS-Tool': 'test'})
        _add_box(lines['s1-w2-x-plate'], 'plate', [0.2, 0.2, 0.81])

        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo),
                                               sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        await mgr.merge(parent, 's1-w1-x-cup')
        with self.assertRaisesRegex(ToolError, r'unresolved merge conflicts \(1\): cup\. .*line is kept; other workers '
                                               r'can still be merged\. Next: ars_delegate_merge again with resolve=.*ars_line_sync'):
            await mgr.merge(parent, 's1-w1-x-cup', accept=True)
        await mgr.merge(parent, 's1-w2-x-plate')
        made = await mgr.merge(parent, 's1-w2-x-plate', accept=True)
        self.assertTrue(made['committed'])
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'cup', 'plate'])
        self.assertTrue(self.repo.line_branch_exists('s1-w1-x-cup'))

    async def test_accept_after_head_moved_merges_unless_the_re_preview_conflicts(self):
        """T30: the coordinator commits its own edits between preview and accept. An unrelated commit: the accept
        re-previews and merges. A commit on the same object: the accept refuses with the re-preview's conflicts."""
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.85])
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-plate', 's1-w2-x-cup')}
        _add_box(lines['s1-w1-x-plate'], 'plate', [0.2, 0.2, 0.81])
        s_line = lines['s1-w2-x-cup'].scene()
        s_line['objects'][1]['position'] = [-0.2, 0.0, 0.85]
        lines['s1-w2-x-cup'].scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        lines['s1-w2-x-cup'].commit('worker moves cup', {'ARS-Tool': 'test'})
        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo),
                                                sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        await mgr.merge(parent, 's1-w1-x-plate')
        await mgr.merge(parent, 's1-w2-x-cup')

        _add_box(self.repo, 'saucer', [-0.3, 0.3, 0.81])  # unrelated coordinator commit
        made = await mgr.merge(parent, 's1-w1-x-plate', accept=True)
        self.assertTrue(made['committed'])
        self.assertIn('HEAD moved since your preview', made['note'])
        self.assertEqual([a['name'] for a in made['diff']['added']], ['plate'])
        self.assertEqual(tags.untagged(made, TOOLS['ars_delegate_merge'].fields), [])
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'cup', 'saucer', 'plate'])

        s_main = self.repo.scene()
        s_main['objects'][1]['position'] = [0.3, 0.0, 0.85]  # the coordinator moves the cup the worker also moved
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main moves cup', {'ARS-Tool': 'test'})
        head = self.repo.head()
        with self.assertRaisesRegex(ToolError, r'HEAD moved since your preview .*re-previewed: unresolved merge conflicts \(1\): cup'):
            await mgr.merge(parent, 's1-w2-x-cup', accept=True)
        self.assertEqual(self.repo.head(), head)
        self.assertTrue(self.repo.line_branch_exists('s1-w2-x-cup'))

    async def test_accept_refusals_and_reuse_need_no_second_merge(self):
        """T31: accepts were refused after 69-72 s of merging again. Another resolve than the preview's and a known
        conflict are refused before any merge; an accept on the preview's HEAD, line and resolve commits that preview."""
        from unittest.mock import patch
        from ars.base.project import scene_merge
        _add_box(self.repo, 'cup', [0.0, 0.0, 0.85])
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-cup', 's1-w2-x-plate')}
        s_main = self.repo.scene()
        s_main['objects'][1]['position'] = [0.2, 0.0, 0.85]
        self.repo.scene_json.write_text(json.dumps(s_main, indent=2) + '\n', encoding='utf-8')
        self.repo.commit('main moves cup', {'ARS-Tool': 'test'})
        s_line = lines['s1-w1-x-cup'].scene()
        s_line['objects'][1]['position'] = [-0.2, 0.0, 0.85]
        lines['s1-w1-x-cup'].scene_json.write_text(json.dumps(s_line, indent=2) + '\n', encoding='utf-8')
        lines['s1-w1-x-cup'].commit('worker moves cup', {'ARS-Tool': 'test'})
        _add_box(lines['s1-w2-x-plate'], 'plate', [0.2, 0.2, 0.81])
        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo),
                                                sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        await mgr.merge(parent, 's1-w1-x-cup')
        await mgr.merge(parent, 's1-w2-x-plate')
        with patch.object(scene_merge, 'merge_trees', side_effect=AssertionError('merged again')):
            with self.assertRaisesRegex(ToolError, 'resolve differs from last preview'):
                await mgr.merge(parent, 's1-w2-x-plate', accept=True, resolve={'plate': 'theirs'})
            with self.assertRaisesRegex(ToolError, r'unresolved merge conflicts \(1\): cup\. '):
                await mgr.merge(parent, 's1-w1-x-cup', accept=True)
            made = await mgr.merge(parent, 's1-w2-x-plate', accept=True)
        self.assertTrue(made['committed'])
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'cup', 'plate'])

    async def test_accept_rechecks_the_record_under_the_scene_gate(self):
        """A resume or a second accept while an accept waits for the scene gate: the waiting accept refuses on the record
        as it is when it holds the gate (no merge of an old preview, no raw git error)."""
        from ars.app.runtime.reload.scene_gate import SceneGate
        gate = SceneGate()
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-plate', 's1-w2-x-cup')}
        _add_box(lines['s1-w1-x-plate'], 'plate', [0.2, 0.2, 0.81])
        _add_box(lines['s1-w2-x-cup'], 'cup', [0.0, 0.0, 0.85])
        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(
            _main_repo=lambda: self.repo, _repo=lambda: self.repo, scene_gate=lambda: gate), sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        for wid in lines:
            await mgr.merge(parent, wid)
        held, release = asyncio.Event(), asyncio.Event()

        async def write():  # a coordinator scene write holds the gate (its own task: the gate is re-entrant per context)
            async with gate.exclusive():
                held.set()
                await release.wait()
        writer = asyncio.create_task(write())
        await held.wait()
        tasks = [asyncio.create_task(mgr.merge(parent, wid, accept=True)) for wid in ('s1-w1-x-plate', 's1-w1-x-plate', 's1-w2-x-cup')]
        await asyncio.sleep(0.05)
        mgr.workers['s1-w2-x-cup'].update(state='queued', last_preview=None)  # as start(worker_id=...) resumes it
        release.set()
        await writer
        made, again, resumed = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertTrue(made['committed'], made)
        self.assertIsInstance(again, ToolError)
        self.assertIn('already merged', str(again))
        self.assertIsInstance(resumed, ToolError)
        self.assertIn('is still queued', str(resumed))
        self.assertTrue(self.repo.line_branch_exists('s1-w2-x-cup'))
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'plate'])

    async def test_accept_after_head_moved_holds_new_physical_problems_for_the_agent(self):
        """T32: an accept after HEAD moved re-previews; physical problems the agent's preview did not show make the
        re-preview its preview (not merged), and the next accept merges it. Problems it already saw do not hold it."""
        lines = {wid: self.repo.line_add(wid) for wid in ('s1-w1-x-plate', 's1-w2-x-bowl')}
        _add_box(lines['s1-w1-x-plate'], 'plate', [0.2, 0.2, 0.81])
        _add_box(lines['s1-w2-x-bowl'], 'bowl', [-0.2, 0.2, 0.81])
        mgr = Delegations(types.SimpleNamespace(tools=types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo),
                                                sessions={}))
        for wid in lines:
            mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(lines[wid].root), scope=None,
                                    parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        pen = dict(ok=False, new_penetrations=[dict(geoms=['plate/g', 'saucer/g'], entities=['plate', 'saucer'], depth_m=0.01)],
                   lost_support=[], new_settle_drift=[])
        initial_head = self.repo.head()
        clear = dict(ok=True, new_penetrations=[], lost_support=[], new_settle_drift=[])

        async def physical(main_repo, preview, record):
            return clear if record['id'] == 's1-w1-x-plate' and preview['mine'] == initial_head else pen
        mgr._physical_preview = physical
        await mgr.merge(parent, 's1-w1-x-plate')  # physical ok
        await mgr.merge(parent, 's1-w2-x-bowl')  # the agent sees the penetration here
        _add_box(self.repo, 'saucer', [-0.3, 0.3, 0.81])  # the coordinator's own commit: HEAD moved
        head = self.repo.head()
        held = await mgr.merge(parent, 's1-w1-x-plate', accept=True)
        self.assertFalse(held['committed'])
        self.assertEqual(held['status'], 'not merged: new physical problems')
        self.assertIn('physical preview NOT ok', held['note'])
        self.assertEqual(tags.untagged(held, TOOLS['ars_delegate_merge'].fields), [])
        self.assertEqual(self.repo.head(), head)
        # The held re-preview is its preview now: accepting again on the same HEAD reuses it (no KeyError, no merge)
        from unittest.mock import patch
        from ars.base.project import scene_merge
        with patch.object(scene_merge, 'merge_trees', side_effect=AssertionError('merged again')):
            made = await mgr.merge(parent, 's1-w1-x-plate', accept=True)
        self.assertTrue(made['committed'])
        self.assertNotIn('note', made)
        # Let the background bowl preview finish before accept rechecks the same HEAD.
        prepared = await mgr.workers['s1-w2-x-bowl']['_prepared']
        self.assertEqual(prepared['physical'], pen)
        seen = await mgr.merge(parent, 's1-w2-x-bowl', accept=True)  # HEAD moved, but the agent saw this problem
        self.assertTrue(seen['committed'])
        self.assertIn('physical preview NOT ok', seen['note'])
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'saucer', 'plate', 'bowl'])

    async def test_coordinator_write_during_accept_queues_behind_it(self):
        """T31: Codex sends the coordinator's scene writes in parallel with an accept. A write issued during the
        accept's physical preview waits on the scene gate and lands after the merge; neither is refused. The locks are
        taken in one order (scene gate -> repository lock -> command gate), so nothing deadlocks."""
        from ars.app.runtime.reload.scene_gate import SceneGate
        gate, command_gate, order = SceneGate(), asyncio.Lock(), []

        async def write(name, pos):  # a coordinator scene write as ArsTools._call runs it (exclusive tool)
            async with gate.exclusive():
                await asyncio.to_thread(_add_box, self.repo, name, pos)
                async with command_gate:
                    order.append(name)

        async def merge_and_reload(worker_id, branch, **kw):  # as SceneLineTools.merge_and_reload: gate, commit, reload
            async with gate.hold(True):
                made = await asyncio.to_thread(self.repo.merge_commit, branch, subject=f'Merge {worker_id}',
                                               trailers={'ARS-Tool': 'test'}, **kw)
                async with command_gate:
                    order.append(worker_id)
                return dict(made, reload={'status': 'RELOADED'})

        tools = types.SimpleNamespace(_main_repo=lambda: self.repo, _repo=lambda: self.repo, scene_gate=lambda: gate,
                                      merge_and_reload=merge_and_reload)
        mgr = Delegations(types.SimpleNamespace(tools=tools, sessions={}))
        wid = 's1-w1-x-plate'
        _add_box(line := self.repo.line_add(wid), 'plate', [0.2, 0.2, 0.81])
        mgr.workers[wid] = dict(id=wid, branch=self.repo.line_branch(wid), line=str(line.root),
                                scope=None, parent=1, state='done', merged=False, last_preview=None)
        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        await mgr.merge(parent, wid)
        _add_box(self.repo, 'saucer', [-0.3, 0.3, 0.81])  # HEAD moved: the accept re-previews and runs the physical preview
        writes = []

        async def physical(main_repo, preview, record):
            # Its own MCP request task: a fresh context, not one started by (and re-entering the hold of) the accept.
            writes.append(asyncio.create_task(write('bowl', [0.3, -0.3, 0.81]), context=contextvars.Context()))
            await asyncio.sleep(0.2)  # the write would commit here and move HEAD without the gate (T31)
            return dict(ok=True)
        mgr._physical_preview = physical
        made = await asyncio.wait_for(mgr.merge(parent, wid, accept=True), 30)
        await asyncio.wait_for(writes[0], 30)
        self.assertTrue(made['committed'])
        self.assertEqual(order, [wid, 'bowl'])
        self.assertEqual(self.repo.git('rev-parse', 'HEAD~1').strip(), made['commit'])
        self.assertEqual([o['name'] for o in self.repo.scene()['objects']], ['table', 'saucer', 'plate', 'bowl'])

    async def test_empty_line_returns_nothing_to_merge_without_commit(self):
        class MiniBackend:
            def __init__(self):
                self.usage = {'input': 10, 'cached_input': 0, 'output': 5}
                self.turn = None
            async def interrupt(self): self.turn = None
            async def close(self): self.turn = None

        class EmptyService:
            def __init__(self, repo):
                self.log, self.port, self.count = EventLog(), 9, 1
                self.tools = types.SimpleNamespace(_main_repo=lambda: repo, _repo=lambda: repo,
                                                   _agent_dir=lambda r: r.prepare_agent_dir())
                self.sessions = {1: types.SimpleNamespace(number=1, active=True, worker=None, delegation={'budget_tokens': 50_000})}
                self.step_interrupt, self.recorders = None, {}
            async def start(self, name, port, tier, *, model, persist_thread, cwd, worker):
                self.count += 1
                self.sessions[self.count] = types.SimpleNamespace(
                    number=self.count, active=True, worker=worker, backend=MiniBackend(), cwd=cwd)
                return self.count
            async def send(self, text, session, origin, origin_session):
                s = self.sessions[session]
                s.backend.turn = None
                self.log.emit('done', session=s.number, turn='U', status='completed', usage=s.backend.usage)
            async def cancel_tools(self, number):
                self.sessions[number].active = False

        parent = tags.FULL._replace(classes=tags.FULL.classes | {'delegate'}, session=1)
        head_before = self.repo.head()
        mgr = Delegations(EmptyService(self.repo))
        w = await mgr.start(parent, 'read only')
        await mgr.result(parent, w['id'], wait_s=5)

        prev = await mgr.merge(parent, w['id'], accept=False)
        self.assertEqual(prev.get('status'), 'nothing to merge')
        acc = await mgr.merge(parent, w['id'], accept=True)
        self.assertFalse(acc['committed'])
        self.assertEqual(acc['status'], 'nothing to merge')
        self.assertEqual(self.repo.head(), head_before)
        self.assertFalse(Path(w['line']).exists())
        self.assertFalse(self.repo.line_branch_exists(w['id']))


class PhysicalPreviewTests(unittest.TestCase):
    def setUp(self):
        td = _temp_dir()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / 'scene'
        self.repo = _init_scene_repo(self.root)
        # Table top is at z = 0.4 + 0.4 = 0.80 m
        _add_box(self.repo, 'table', [0.0, 0.0, 0.4], half=(0.4, 0.3, 0.4), free=False)

    def test_intersecting_box_reports_exact_pair(self):
        from ars.front.agent_terminal.tools.line_sim import physical_delta
        line = self.repo.line_add('w1-pen')
        # half-z = 0.05 at z = 0.78 -> bottom at 0.73 intersects table top at 0.80 by 7 cm
        _add_box(line, 'box_hit', [0.0, 0.0, 0.78], half=(0.05, 0.05, 0.05), free=True)
        prev = self.repo.merge_preview(self.repo.line_branch('w1-pen'))
        phys = physical_delta(self.repo, prev['tree'], diff=prev['diff'])
        self.assertFalse(phys['ok'])
        entity_pairs = [tuple(p['entities']) for p in phys['new_penetrations']]
        self.assertIn(('box_hit', 'table'), entity_pairs)

    def test_floating_box_reports_lost_support_and_settle_drift(self):
        from ars.front.agent_terminal.tools.line_sim import physical_delta
        line = self.repo.line_add('w1-float')
        _add_box(line, 'box_float', [0.0, 0.0, 1.2], half=(0.05, 0.05, 0.05), free=True)
        prev = self.repo.merge_preview(self.repo.line_branch('w1-float'))
        phys = physical_delta(self.repo, prev['tree'], diff=prev['diff'])
        self.assertFalse(phys['ok'])
        self.assertIn('box_float', [r['entity'] for r in phys['lost_support']])
        self.assertIn('box_float', [r['entity'] for r in phys['new_settle_drift']])

    def test_resting_box_is_clean_and_filters_preexisting_main_issues(self):
        from ars.front.agent_terminal.tools.line_sim import physical_delta
        # Pre-existing floating box on main must NOT be blamed on the worker line
        _add_box(self.repo, 'pre_float', [1.5, 0.0, 1.2], half=(0.05, 0.05, 0.05), free=True)
        line = self.repo.line_add('w1-ok')
        _add_box(line, 'box_ok', [0.0, 0.0, 0.85], half=(0.05, 0.05, 0.05), free=True)
        prev = self.repo.merge_preview(self.repo.line_branch('w1-ok'))
        phys = physical_delta(self.repo, prev['tree'], diff=prev['diff'])
        self.assertTrue(phys['ok'], phys)
        self.assertEqual(phys['new_penetrations'], [])
        self.assertEqual(phys['lost_support'], [])
        self.assertEqual(phys['new_settle_drift'], [])

    def test_render_only_edit_skips_mujoco(self):
        from ars.front.agent_terminal.tools.line_sim import physical_delta
        line = self.repo.line_add('w1-render')
        s = line.scene()
        s['lighting'] = {'ambient': 0.5}
        line.scene_json.write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')
        line.commit('lighting tweak', {'ARS-Tool': 'ars_scene_set_lighting'})
        prev = self.repo.merge_preview(self.repo.line_branch('w1-render'))
        phys = physical_delta(self.repo, prev['tree'], diff=prev['diff'])
        self.assertTrue(phys['ok'])
        self.assertEqual(phys['skipped'], 'render_only')


if __name__ == '__main__':
    unittest.main()

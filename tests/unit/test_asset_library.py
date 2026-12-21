"""Library assets in one call: ars_scene_add_object kind "library" copies a catalogue record into .agent/library/<name>/
and records asset_source; a remote library is fetched over a (fake) ssh command and checked by SHA-256."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import textwrap
import unittest
from unittest.mock import patch

from ars.world.assets.library import records as library
from ars.world.assets.build import pack
from ars.base.records import library_files

import test_agent_scene_tools as base
from test_agent_scene_tools import git

MUG_ID = 'rev1/mug'
JAR_ID = 'rev1/jar'
FAKE_HOST = textwrap.dedent('''\
    """ssh stand-in: run the remote command in a local shell; FAKE_CORRUPT flips a data byte of the tar stream."""
    import os, subprocess, sys
    host, command = sys.argv[1], sys.argv[2]
    with open(os.environ['FAKE_LOG'], 'a', encoding='utf-8') as log:
        log.write(command.split()[3 if command.startswith('cd ') else 0] + '\\n')
    done = subprocess.run(['sh', '-c', command], capture_output=True)
    out = done.stdout
    if os.environ.get('FAKE_CORRUPT') and ' tar ' in command:
        out = out[:520] + bytes([out[520] ^ 1]) + out[521:]  # first member's data (after its 512-byte header)
    sys.stdout.buffer.write(out)
    sys.stderr.buffer.write(done.stderr)
    sys.exit(done.returncode)
''')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_library(root):
    """A catalogue under root/assets: a rigid qualified GLB mug, an articulated deviation MJCF jar, a failed record."""
    import trimesh
    assets = root / 'assets'
    mug = assets / 'src/mug'
    mug.mkdir(parents=True)
    trimesh.creation.box(extents=[0.06, 0.06, 0.08]).export(mug / 'model.glb')
    (mug / 'six-views.png').write_bytes(b'\x89PNG mug')
    # The record pack (process.py assemble()): one body at the origin, its qualified collision as group-3 mesh geoms.
    (mug / 'asset/meshes').mkdir(parents=True)
    for k, x in enumerate((-0.015, 0.015)):
        trimesh.creation.box(extents=[0.03, 0.06, 0.08]).apply_translation([x, 0, 0]).export(mug / f'asset/meshes/col_{k}.obj')
    (mug / 'asset/mug.xml').write_text(
        '<mujoco model="mug"><asset><mesh name="col_0" file="meshes/col_0.obj"/><mesh name="col_1" file="meshes/col_1.obj"/>'
        '</asset><worldbody><body name="part0"><freejoint/><geom type="mesh" mesh="col_0" group="3"/>'
        '<geom type="mesh" mesh="col_1" group="3"/></body></worldbody></mujoco>', encoding='utf-8')
    jar =assets / 'src/jar'
    pack.build(root / 'jar-build', 'jar', {'kind': 'primitives', 'density': 700, 'geoms': [
        {'type': 'cylinder', 'size': [0.04, 0.05], 'pos': [0, 0, 0.05], 'rgba': [0.5, 0.6, 0.7, 1]}]})
    shutil.copytree(root / 'jar-build/jar', jar / 'asset')
    from PIL import Image
    (jar / 'asset/textures').mkdir()
    Image.new('RGB', (4, 4), (128, 128, 255)).save(jar / 'asset/textures/normal.png')
    (jar / 'evidence/look').mkdir(parents=True)  # the assembled record look beside the pack (process.py)
    (jar / 'evidence/look/asset.json').write_text(json.dumps(dict(schema='scene-recon.look.v2', object='asset', materials=dict(
        steel=dict(source='glTF material 0 "steel"', base_color=[0.6, 0.6, 0.62], metallic=0.9, roughness=0.3,
                   normal_texture=dict(path='asset/textures/normal.png', projection='mesh', texcoord=0))),
        assign=[dict(geoms='*', material='steel')])), encoding='utf-8')
    base = dict(source='fixture', license='CC-BY-4.0', attribution='fixture authors', gated=False, tags=[], joints=[],
                category_path=['Vessels'], dimensions_m=[0.06, 0.06, 0.08], render_checks={})
    rows = [dict(base, asset_id=MUG_ID, name='mug', status='qualified', articulated=False, worst_col02_mm=2.0,
                 mass_guess_kg=0.2, density_kg_m3=600.0, friction=[0.8, 0.005, 0.0001], six_view_sheet=str(mug / 'six-views.png'),
                 outputs={'glb': str(mug / 'model.glb'), 'mjcf': str(mug / 'asset/mug.xml')}),
            dict(base, asset_id=JAR_ID, name='jar', status='deviation', articulated=True, worst_col02_mm=6.5,
                 six_view_sheet=None, outputs={'glb': None, 'mjcf': str(jar / 'asset/jar.xml')}),
            dict(base, asset_id='rev1/broken', name='broken mug', status='failed', articulated=False, worst_col02_mm=None,
                 six_view_sheet=None, outputs={'glb': str(mug / 'model.glb'), 'mjcf': str(mug / 'asset/jar.xml')})]
    (assets / 'catalogue').mkdir()
    (assets / 'catalogue/index.json').write_text(json.dumps(rows), encoding='utf-8')
    return assets


def fake_ssh(root):
    script = root / 'fake_ssh.py'
    script.write_text(FAKE_HOST, encoding='utf-8')
    return [sys.executable, str(script)]


def write_setting(root, assets, **extra):
    path = root / 'asset-library.json'
    path.write_text(json.dumps(dict(index=str(assets / 'catalogue/index.json'), root=str(assets), **extra)), encoding='utf-8')
    return path


def remote_ready():
    return all(shutil.which(tool) for tool in ('sh', 'find', 'sha256sum', 'tar'))


class LibraryAddObjectTests(unittest.IsolatedAsyncioTestCase):
    """kind "library" through the scene tools (the fake editor of test_agent_scene_tools, in-process build, no Newton load)."""
    call, events = base.SceneToolTests.call, base.SceneToolTests.events

    def setUp(self):
        base.SceneToolTests.setUp(self)
        self.assets = fixture_library(self.temp / 'lib')
        self.env = patch.dict(os.environ, {library_files.SETTING_ENV: str(write_setting(self.temp, self.assets)),
                                           'ARS_CACHE_ROOT': str(self.temp / 'cache')})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        base.SceneToolTests.tearDown(self)

    async def test_glb_record_is_copied_with_provenance(self):
        result, failed = await self.call('ars_scene_add_object', {'name': 'mug', 'spec': {'kind': 'library', 'id': MUG_ID},
                                                                  'position': [0, 0, 0.9]})
        self.assertFalse(failed, result)
        self.assertEqual(result['status'], 'DEFERRED')  # loaded by the next live-scene tool
        self.assertEqual(result['library'], dict(id=MUG_ID, license='CC-BY-4.0', attribution='fixture authors', files=3))
        copied = self.root / '.agent/library/mug/model.glb'
        self.assertEqual(sha(copied), sha(self.assets / 'src/mug/model.glb'))
        pieces = {f'collision/piece_{k}.obj': sha(self.root / f'.agent/library/mug/collision/piece_{k}.obj') for k in (0, 1)}
        self.assertEqual(pieces['collision/piece_1.obj'], sha(self.assets / 'src/mug/asset/meshes/col_1.obj'))
        source = json.loads(git(self.root, 'show', 'HEAD:evidence/mug.json'))['asset_source']
        self.assertEqual(source, dict(library_id=MUG_ID, library_path=f"{socket.gethostname()}:{self.assets / 'src/mug/model.glb'}",
                                      sha256={'model.glb': sha(copied), **pieces}, format='glb', license='CC-BY-4.0',
                                      attribution='fixture authors', source='fixture', scale=1))
        mjcf = git(self.root, 'show', 'HEAD:mug/mug.xml')
        self.assertIn('friction="0.8 0.005 0.0001"', mjcf)
        self.assertEqual(mjcf.count('group="3"'), 2)  # the record's stored collision, not a new decomposition
        self.assertEqual(json.loads((self.root / 'scene.json').read_text())['objects'][-1]['name'], 'mug')
        self.assertEqual(self.events()[-1]['inputs'], {'.agent/library/mug/model.glb': sha(copied),
                                                       **{f'.agent/library/mug/{k}': v for k, v in pieces.items()}})

    async def test_articulated_record_imports_its_pack(self):
        check, failed = await self.call('ars_asset_check', {'name': 'jar', 'spec': {'kind': 'library', 'id': JAR_ID}})
        self.assertFalse(failed, check)
        self.assertTrue(check['ok'], check)
        self.assertEqual(set(check['library']), {'id', 'license', 'attribution', 'files'})  # no library quality fields
        self.assertNotIn('PACK-01', json.dumps(check['warnings']))
        result, failed = await self.call('ars_scene_add_object', {'name': 'jar', 'spec': {'kind': 'library', 'id': JAR_ID},
                                                                  'position': [0.2, 0, 0.9]})
        self.assertFalse(failed, result)
        source = json.loads(git(self.root, 'show', 'HEAD:evidence/jar.json'))['asset_source']
        self.assertEqual(source['library_path'], f"{socket.gethostname()}:{self.assets / 'src/jar/asset'}")
        self.assertEqual(source['sha256']['jar.xml'], sha(self.assets / 'src/jar/asset/jar.xml'))
        self.assertNotIn('scale', source)
        self.assertEqual(source['format'], 'mjcf')
        self.assertFalse({'status', 'worst_col02_mm'} & set(source))
        self.assertEqual(git(self.root, 'show', 'HEAD:jar/jar.xml'), (self.assets / 'src/jar/asset/jar.xml').read_text().strip())
        # the record's look (metal, maps) comes along: the pack's MTL files keep only the base colour
        self.assertNotIn('look', source)
        look = json.loads(git(self.root, 'show', 'HEAD:evidence/look/jar.json'))
        self.assertEqual(look['object'], 'jar')
        self.assertEqual(look['materials']['steel']['metallic'], 0.9)
        self.assertEqual(look['materials']['steel']['normal_texture']['path'], 'jar/textures/normal.png')
        self.assertIn('jar/textures/normal.png', git(self.root, 'ls-files', 'jar/textures'))

    async def test_bad_specs_are_refused_before_any_write(self):
        head = git(self.root, 'rev-parse', 'HEAD')
        for spec, message in (({'kind': 'library'}, 'required id'),
                              ({'kind': 'library', 'id': MUG_ID, 'file': 'x.glb'}, 'required id'),
                              ({'kind': 'library', 'id': MUG_ID, 'scale': 0}, 'positive'),
                              ({'kind': 'library', 'id': 'rev1/none'}, 'LIBRARY_UNKNOWN'),
                              ({'kind': 'library', 'id': 'rev1/broken'}, 'LIBRARY_STATUS'),
                              ({'kind': 'library', 'id': JAR_ID, 'format': 'glb'}, 'only as its MJCF pack'),
                              ({'kind': 'library', 'id': JAR_ID, 'scale': 2}, 'authored dimensions'),
                              ({'kind': 'library', 'id': JAR_ID, 'density': 800}, 'omit scale and density'),
                              ({'kind': 'library', 'id': JAR_ID, 'free': 'yes'}, 'free must be a boolean')):
            text, failed = await self.call('ars_scene_add_object', {'name': 'thing', 'spec': spec, 'position': [0, 0, 1]})
            self.assertTrue(failed, spec)
            self.assertIn(message, text)
            self.assertNotRegex(text, 'deviation|qualified|col02')
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

    async def test_free_and_density_reach_the_import(self):
        """               total        used        free      shared  buff/cache   available
Mem:       527815284    19182372    36161636      929332   472471276   507894224
Swap:        2097148       87476     2009672 and  on a GLB record are forwarded to the import spec (they were refused before)."""
        spec = {'kind': 'library', 'id': MUG_ID, 'free': False, 'density': 900}
        built, _ = await self.tools._library_spec(self.tools._repo(), 'mug', spec)
        self.assertEqual((built['free'], built['density']), (False, 900))
        self.assertNotIn('mass', built)  # the given density replaces the record's mass guess
        result, failed = await self.call('ars_scene_add_object', {'name': 'mug', 'spec': spec, 'position': [0, 0, 0.9]})
        self.assertFalse(failed, result)
        self.assertNotIn('freejoint', git(self.root, 'show', 'HEAD:mug/mug.xml'))

    async def test_library_field_is_tagged(self):
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.core import TOOLS
        for name in ('ars_scene_add_object', 'ars_asset_check'):
            tags.check_spec(name, TOOLS[name])
            self.assertEqual(TOOLS[name].fields['library'], 'meta')


class AgentSearchViewTests(unittest.TestCase):
    def test_search_hides_library_quality_but_keeps_its_ranking(self):
        import tempfile
        from ars.world.assets.library import retrieve
        temp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, temp, ignore_errors=True)
        base = dict(category_path=['Vessels'], tags=[], articulated=True, source='fixture', license='CC0', gated=False,
                    attribution=None, dimensions_m=[.1, .1, .1], render_checks={}, outputs={'mjcf': 'a/model.xml'},
                    joints=[dict(type='hinge', path='/lid', range=[0, 1.5], limit_status='AC-05-inferred')])
        witness = dict(blocking_body='part0', direction='collision_to_visual', witness_part_m=[0, 0, .1], feature=None)
        rows = [dict(base, asset_id='r/far', name='far jar', status='deviation', qualification='deviation',
                     worst_col02_mm=9., reasons=['COL-02'], **witness),
                dict(base, asset_id='r/good', name='good jar', status='qualified', worst_col02_mm=1.),
                dict(base, asset_id='r/near', name='near jar', status='deviation', qualification='deviation',
                     worst_col02_mm=6., reasons=['COL-02', 'AC-05-inferred'], **witness)]
        index = temp / 'index.json'
        index.write_text(json.dumps(rows), encoding='utf-8')
        hits = retrieve.main(['jar', '--index', str(index)])
        self.assertEqual([h['asset_id'] for h in hits], ['r/good', 'r/near', 'r/far'])
        text = json.dumps(hits)
        for word in ('status', 'qualif', 'deviation', 'col02', 'COL-02', 'AC-05', 'limit_status', 'blocking_body', 'witness'):
            self.assertNotIn(word, text)
        self.assertEqual(hits[0]['joints'], [dict(type='hinge', path='/lid', range=[0, 1.5])])
        self.assertNotIn('max_col02_mm', retrieve.FILTER_KEYS)


@unittest.skipUnless(remote_ready(), 'the fake library host needs sh, find, sha256sum and tar')
class NoLibraryTests(unittest.TestCase):
    def test_search_without_a_library_finds_nothing_and_says_so(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as work:
            index = Path(work)/'index.json'
            command = [sys.executable, '-B', '-m', 'ars.world.assets.library.retrieve', 'mug']
            setting = Path(work)/'setting.json'
            setting.write_text(json.dumps(dict(index=str(index), root=work)), encoding='utf-8')
            env = dict(os.environ, **{library_files.SETTING_ENV: str(setting)})
            done = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertEqual((done.returncode, json.loads(done.stdout)), (0, []), done.stderr)
            self.assertEqual(done.stderr.strip(), f'No asset library is installed (no index at {index}), so there are no hits; '
                             'install one with: ars assets library install')
            wrong = subprocess.run([*command, '--index', str(index)], env=env, capture_output=True, text=True)
        self.assertEqual(wrong.returncode, 2)
        self.assertIn(f'no index at {index}', wrong.stderr)
        self.assertNotIn('Traceback', wrong.stderr)


class RemoteFetchTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.temp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.assets = fixture_library(self.temp / 'lib')
        self.log = self.temp / 'ssh.log'
        self.config = dict(index=str(self.assets / 'catalogue/index.json'), root=str(self.assets), host='lib-host',
                           ssh=fake_ssh(self.temp))
        self.env = patch.dict(os.environ, {'ARS_CACHE_ROOT': str(self.temp / 'cache'), 'FAKE_LOG': str(self.log)})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.temp, ignore_errors=True)

    def commands(self):
        return self.log.read_text().split() if self.log.exists() else []

    def test_record_is_fetched_once_and_marked_with_the_host(self):
        kind, entry, row, source = library.copy_record(self.config, JAR_ID, self.temp / 'copy')
        self.assertEqual((kind, entry), ('mjcf', 'jar.xml'))
        self.assertEqual(source['library_path'], f'lib-host:{self.assets}/src/jar/asset')
        self.assertEqual(source['sha256']['jar.xml'], sha(self.assets / 'src/jar/asset/jar.xml'))
        self.assertTrue((self.temp / 'cache/asset-library/lib-host/files/src/jar/asset/jar.xml').is_file())
        self.assertEqual(self.commands(), ['cat', 'find', 'tar'])
        library.copy_record(self.config, JAR_ID, self.temp / 'again')
        self.assertEqual(self.commands(), ['cat', 'find', 'tar', 'cat', 'find'])  # cache hit: no second tar

    def test_sha256_mismatch_is_refused(self):
        with patch.dict(os.environ, {'FAKE_CORRUPT': '1'}):
            with self.assertRaisesRegex(library.LibraryError, 'LIBRARY_SHA256'):
                library.fetch(self.config, [str(self.assets / 'src/mug/model.glb')])
        self.assertFalse((self.temp / 'cache/asset-library/lib-host/files/src/mug/model.glb').exists())

    def test_unreachable_host_and_foreign_paths(self):
        down = dict(self.config, ssh=[sys.executable, '-c', 'import sys; sys.exit(255)'])
        with self.assertRaisesRegex(library.LibraryError, 'LIBRARY_UNREACHABLE.*search online'):
            library.index_path(down)
        with self.assertRaisesRegex(library.LibraryError, 'LIBRARY_PATH'):
            library.fetch(self.config, ['/etc/passwd'])

    def test_search_copies_index_and_sheets(self):
        from ars.world.assets.library import retrieve
        setting = write_setting(self.temp, self.assets, host='lib-host', ssh=self.config['ssh'])
        with patch.dict(os.environ, {library_files.SETTING_ENV: str(setting)}):
            hits = retrieve.main(['mug'])
        self.assertEqual([h['asset_id'] for h in hits], [MUG_ID])
        sheet = Path(hits[0]['six_view_sheet'])
        self.assertTrue(sheet.is_relative_to(self.temp / 'cache'))
        self.assertEqual(sheet.read_bytes(), b'\x89PNG mug')


if __name__ == '__main__':
    unittest.main()

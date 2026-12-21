"""The asset library installer against a tiny dataset on a local HTTP server: resume, SHA-256, index paths, setting."""
import functools
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from ars.base.records import library_files
from ars.world.assets.library import install, records, retrieve


def row(source, name, license='Apache-2.0'):
    folder = f'{source}/vessels/{name}'
    return dict(asset_id=f'rev/{name}', source=source, name=name, category_path=['Vessels'], tags=[], dimensions_m=[.1, .1, .1],
                articulated=False, joints=[], license=license, gated=False, status='qualified', worst_col02_mm=1.0, path=folder,
                outputs=dict(mjcf=f'{folder}/asset/model.xml', glb=f'{folder}/model.glb'), thumbnail=f'{folder}/thumbnail.png',
                license_file=f'LICENSES/{license}.txt', refit={}, zip=f'{source}.zip')


class Dataset(http.server.BaseHTTPRequestHandler):
    files, cut, ranges = {}, {}, []

    def do_GET(self):
        data = self.files.get(self.path.lstrip('/'))
        if data is None:
            return self.send_error(404)
        start = int((self.headers.get('Range') or 'bytes=0-')[6:-1])
        self.ranges.append((self.path, start))
        self.send_response(206 if start else 200)
        self.send_header('Content-Length', str(len(data) - start))
        self.end_headers()
        stop = self.cut.pop(self.path.lstrip('/'), None)  # a dropped connection, once
        self.wfile.write(data[start:stop])

    def log_message(self, *args):
        pass


class InstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name).resolve()
        rows = [row('artvip', 'basket'), row('robowild', 'book', 'CC-BY-NC-4.0')]
        files = {'index.json': json.dumps(rows).encode(), 'ATTRIBUTION.md': b'who', 'LICENSES/Apache-2.0.txt': b'text'}
        for r in rows:
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, 'w') as archive:
                for path in (*r['outputs'].values(), r['thumbnail']):
                    archive.writestr(path, r['name'] * 500)
            files[r['zip']] = stream.getvalue()
        files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k, v in files.items()).encode()
        handler = type('Handler', (Dataset,), dict(files=files, cut={}, ranges=[]))
        self.handler, server = handler, http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.setting, self.library = self.temp / 'setting.json', self.temp / 'library'
        proxies = {k: v for k, v in os.environ.items() if k.lower() in ('http_proxy', 'all_proxy')}
        for change in (patch.dict(os.environ, {library_files.SETTING_ENV: str(self.setting), **{k: '' for k in proxies}}),
                       patch.object(install, 'BASE', f'http://127.0.0.1:{server.server_port}/'),
                       patch.object(install, 'say', lambda text: None)):
            change.start()
            self.addCleanup(change.stop)
        self.install = functools.partial(install.install, to=self.library)

    def test_install_search_and_second_source(self):
        self.assertEqual(self.install(['artvip'])['assets'], 1)
        config = library_files.settings()
        self.assertEqual(config, dict(index=str(self.library / 'catalogue/index.json'), root=str(self.library)))
        hit, = retrieve.main(['basket'])
        self.assertTrue(Path(hit['six_view_sheet']).is_file())
        self.assertEqual(hit['attribution'], 'X-Humanoid ArtVIP team')
        self.assertTrue(Path(records.choose(records.record(config, 'rev/basket'))[1]).is_file())
        self.assertFalse((self.library / '.install').exists())
        self.assertEqual(self.install(['robowild'])['sources'], ['artvip', 'robowild'])  # added to the same library
        self.assertEqual(len(retrieve.main([''])), 2)
        self.handler.ranges.clear()
        self.install(['artvip'])
        self.assertEqual([p for p, _ in self.handler.ranges], ['/SHA256SUMS'])  # nothing is downloaded twice

    def test_dropped_download_continues_and_bad_sha_is_refused(self):
        data = self.handler.files['artvip.zip']
        sha = hashlib.sha256(data).hexdigest()
        self.handler.cut['artvip.zip'] = 200
        self.assertEqual(install.download('artvip.zip', sha, self.temp / 'd').read_bytes(), data)
        self.assertEqual([s for _, s in self.handler.ranges], [0, 200])
        self.handler.files['artvip.zip'] = data[:-1] + b'x'
        with self.assertRaisesRegex(library_files.LibraryError, 'LIBRARY_SHA256'):
            self.install(['artvip'])
        self.assertFalse(self.setting.exists() or (self.library / 'artvip').exists())

    def test_existing_setting_and_default_sources_need_a_yes(self):
        self.assertEqual(install.DEFAULT_SOURCES, ('simready', 'usdcraft', 'artvip'))
        other = json.dumps(dict(index='/other/index.json', root='/other'))
        self.setting.write_text(other)
        with self.assertRaisesRegex(library_files.LibraryError, '--replace-setting'):
            self.install(['artvip'])
        self.assertEqual(self.setting.read_text(), other)
        self.install(['artvip'], replace_setting=True)
        self.assertEqual(library_files.settings()['root'], str(self.library))
        with patch.object(install, 'DEFAULT_SOURCES', ('robowild',)), patch.object(install.sys, 'stdin', io.StringIO()):
            with self.assertRaisesRegex(library_files.LibraryError, '--yes'):
                self.install()

    def test_environment_file_keeps_its_other_keys(self):
        marker = self.temp / 'ars-env.json'
        marker.write_text(json.dumps(dict(blender='/b')))
        with patch.dict(os.environ), patch('ars.base.contracts.env.dependency_environment', return_value=(self.temp, None)):
            del os.environ[library_files.SETTING_ENV]
            self.install(['artvip'])
            self.assertEqual(library_files.settings()['root'], str(self.library))
        self.assertEqual(json.loads(marker.read_text())['blender'], '/b')


if __name__ == '__main__':
    unittest.main()

"""Live knowledge-tree viewer (agent_workflows_verified/knowledge/view.py): serves its page and reflects a shard change."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store, view


def node(id_, kind='category', **extra):
    n = {'id': id_, 'parent': id_.rpartition('.')[0], 'kind': kind,
         'title': {'zh': '标题 ' + id_, 'en': 'title ' + id_}, 'tags': {}, 'refs': [],
         'owner': store.owner_for(id_), 'usage': {'retrieved': 0, 'chosen': 0, 'succeeded': 0}}
    if kind == 'leaf':
        n['statement'] = {'zh': '陈述 ' + id_, 'en': 'statement ' + id_}
    else:
        n['summary'] = {'zh': '概要 ' + id_, 'en': 'summary ' + id_}
    n.update(extra)
    return n


class ViewCliTest(unittest.TestCase):
    def test_capabilities_preview(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            root = Path(folder) / 'content' / 'capabilities'
            store.write_tree(root, [node('7')])
            env = dict(os.environ, ARS_CATALOGUE_ROOT=folder, ARS_KNOWLEDGE_INDEX=str(root / 'index.sqlite'))
            cmd = [sys.executable, '-m', 'ars', 'knowledge', 'view', '--tree', 'capabilities', '--port', '0']
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True, encoding='utf-8') as proc:
                try:
                    url = proc.stdout.readline().split()[2]
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(url, timeout=30) as response:
                        self.assertIn('<html', response.read().decode('utf-8'))
                    with opener.open(url + 'api/children', timeout=30) as response:
                        self.assertEqual([row['id'] for row in json.load(response)['rows']], ['7'])
                finally:
                    proc.terminate()


class ViewTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'knowledge'
        store.write_tree(self.root, [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1'),
                                     node('1.1.1.1.1', 'leaf'), node('1.1.1.1.2', 'leaf')])
        (self.root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
        self.server = view.make_server(self.root, Path(folder.name) / 'index.sqlite', '127.0.0.1', 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.viewer.close)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open  # never via a proxy
        self.base = f'http://127.0.0.1:{self.server.server_port}'

    def get(self, path):
        with self.open(self.base + path, timeout=30) as r:
            return json.loads(r.read().decode('utf-8'))

    def test_page_and_live_change(self):
        with self.open(self.base + '/', timeout=30) as r:
            self.assertIn('Knowledge tree live view', r.read().decode('utf-8'))
        first = self.get('/api/changes?since=0')
        self.assertEqual(first['events'], [])
        self.assertEqual(first['stats']['leaves'], {'total': 2, 'cited': 0, 'paper': 0})
        rows = self.get('/api/children?id=1.1.1.1')['rows']
        self.assertEqual([r['id'] for r in rows], ['1.1.1.1.1', '1.1.1.1.2'])

        path = self.root / store.TREE_DIR / f'{store.shard_of("1.1.1.1.1")}.jsonl'
        nodes = store.read_shard(path)
        for n in nodes:
            if n['id'] == '1.1.1.1.1':
                n['title'] = {'zh': '新标题', 'en': 'new title'}
                n['example'] = {'zh': '给离心管贴标签', 'en': 'labelling a centrifuge tube'}
                n['refs'] = [{'kind': 'trial', 'run': 'r1', 'record': 'log.md'}]
        before = path.stat()
        store.write_shard(path, nodes + [node('1.1.1.1.3', 'leaf')])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10 ** 9))  # coarse mtime clocks

        changed = self.get(f'/api/changes?since={first["seq"]}')
        what = {e['id']: e['what'] for e in changed['events']}
        self.assertEqual(what['1.1.1.1.3'], 'added')
        self.assertIn('title', what['1.1.1.1.1'])
        self.assertIn('refs 0→1', what['1.1.1.1.1'])
        self.assertNotIn('1.1.1.1.2', what)
        self.assertEqual(changed['stats']['leaves']['cited'], 1)
        rows = {r['id']: r for r in self.get('/api/children?id=1.1.1.1')['rows']}
        self.assertEqual(rows['1.1.1.1.1']['title']['zh'], '新标题')
        self.assertEqual(rows['1.1.1.1.1']['example'], {'zh': '给离心管贴标签', 'en': 'labelling a centrifuge tube'})
        hits = self.get('/api/search?q=' + urllib.parse.quote('离心管'))['hits']
        self.assertEqual(hits[0]['id'], '1.1.1.1.1')
        self.assertEqual(rows['1.1.1.1.1']['evidence'], {'paper': 0, 'video': 0, 'trial': 1})
        self.assertEqual(self.get(f'/api/changes?since={changed["seq"]}')['events'], [])
        self.assertEqual(self.get('/api/search?q=' + urllib.parse.quote('新标题'))['hits'][0]['id'], '1.1.1.1.1')


if __name__ == '__main__':
    unittest.main()

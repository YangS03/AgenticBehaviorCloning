"""Exercise real immutable publication, budgets, identities and corruption rejection."""
import json
from pathlib import Path
import tempfile
import unittest
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.visual_resources import VisualPublication, load_publication, resource_path
from ars.base.contracts.protocol.visual import LOAD_BUDGETS

class Array:
    def __init__(self, raw):self.raw=raw;self.shape=(len(raw)//4,)
    def astype(self, dtype, copy=False):return self
    def tobytes(self, order='C'):return self.raw

class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.ctx=RunContext.create(task_id='test',candidate_commit='0'*40,root=self.root/'data',cache=self.root/'cache')
    def tearDown(self):self.temp.cleanup()
    def test_large_raw_deduplicated_and_paginated(self):
        pub=VisualPublication(self.ctx,'session')
        a=pub.array(Array(b'abcd'*(3*1024*1024)),'<u4')
        self.assertEqual(pub.array(Array(b'abcd'*(3*1024*1024)),'<u4'),a)
        scene=dict(schema='ars.visual-scene.v1',config_sha256='a'*64,shapes=[dict(entity_id='item'+str(i),scale=[1,2,3],local_pose=[0,0,0,0,0,0,1]) for i in range(4000)],assets={'mesh':dict(vertices=a,indices=a)})
        root=pub.publish(scene)
        self.assertGreater(len(root['pages']),1)
        self.assertEqual(pub.writes,1)
        self.assertNotIn('data',a)
        loaded,resources=load_publication(self.ctx.path/'worker-access.json',self.ctx.cache)
        self.assertEqual(root,loaded);self.assertEqual(resources[a['resource_id']],a)
        self.assertTrue(all(p['bytes']<=LOAD_BUDGETS['page_bytes'] for p in root['pages']))
    def test_cache_hit_and_corruption(self):
        first=VisualPublication(self.ctx,'one');meta=first.array(Array(b'1234'*32),'<f4')
        second=VisualPublication(self.ctx,'two');self.assertEqual(second.array(Array(b'1234'*32),'<f4'),meta);self.assertEqual(second.hits,1)
        path=resource_path(self.ctx.cache,meta['resource_id']);path.write_bytes(b'x'*128)
        with self.assertRaisesRegex(ValueError,'CORRUPT'):VisualPublication(self.ctx,'three').array(Array(b'1234'*32),'<f4')
    def test_resource_scene_cache_budgets_and_bad_paths(self):
        for field in ['resource_bytes','scene_resource_bytes','cache_bytes']:
            budgets={**LOAD_BUDGETS,field:4}
            with self.subTest(field=field),self.assertRaises(ValueError):VisualPublication(self.ctx,'one',budgets).array(Array(b'12345678'),'<u4')
        for key in ['../x','A'*64,'x','0'*63]:
            with self.assertRaises(ValueError):resource_path(self.ctx.cache,key)
    def test_mixed_page_identity_rejected(self):
        pub=VisualPublication(self.ctx,'one');pub.publish(dict(shapes=[dict(name='one')],assets={}))
        path=self.ctx.path/'visual-page-00000.json';value=json.loads(path.read_text());value['manifest_id']='wrong';path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'CORRUPT'):load_publication(self.ctx.path/'worker-access.json',self.ctx.cache)

    def test_reject_before_allocation_and_failed_write_cleanup(self):
        from unittest.mock import patch
        from ars.app.runtime.session.visual_resources import cache_lock
        class Oversized:
            shape=(LOAD_BUDGETS['resource_bytes'],)
            def astype(self,*args,**kwargs):raise AssertionError('must not allocate')
        with self.assertRaisesRegex(ValueError,'RESOURCE_LIMIT'):
            VisualPublication(self.ctx,'large').array(Oversized(),'<f4')
        pub=VisualPublication(self.ctx,'io-failure')
        with patch('ars.app.runtime.session.visual_resources.os.replace',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):pub.array(Array(b'abcd'),'<f4')
        root=resource_path(self.ctx.cache,'0'*64).parent
        self.assertFalse(list(root.glob('.pending-*')));self.assertFalse(list(root.glob('*.bin')))
        pending=root/'.pending-abandoned';pending.write_bytes(b'unpublished')
        with cache_lock(root):self.assertFalse(pending.exists())
        self.assertIsNone(pub.root)

    def test_symbolic_link_escape_rejected(self):
        import os
        root=resource_path(self.ctx.cache,'0'*64).parent;root.mkdir(parents=True,exist_ok=True)
        target=self.root/'outside.bin';target.write_bytes(b'abcd')
        link=root/('0'*64+'.bin')
        try:os.symlink(target,link)
        except OSError as exc:self.skipTest('OS does not permit creating test symlink: '+str(exc))
        with self.assertRaisesRegex(ValueError,'PATH_ESCAPE'):resource_path(self.ctx.cache,'0'*64)

    def test_actual_formatted_manifest_bytes_enforce_total_budget(self):
        from ars.app.runtime.session.visual_resources import encoded
        scene=dict(shapes=[dict(name='item',position=[1,2,3])],assets={})
        pub=VisualPublication(self.ctx,'one');root=pub.publish(scene)
        raw=(self.ctx.path/'visual-page-00000.json').read_bytes();compact=len(encoded(json.loads(raw)))
        self.assertGreater(len(raw),compact)
        other=RunContext.create(task_id='test',candidate_commit='0'*40,root=self.root/'data',cache=self.root/'cache')
        limited=VisualPublication(other,'two',{**LOAD_BUDGETS,'manifest_bytes':(compact+len(raw))//2})
        with self.assertRaisesRegex(ValueError,'MANIFEST_LIMIT'):limited.publish(scene)
        self.assertIsNone(limited.root);self.assertFalse((other.path/'visual-manifest.json').exists())

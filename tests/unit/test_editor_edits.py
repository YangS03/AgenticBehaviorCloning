"""Engine-free revision safety tests for the restricted static-position editor."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.protocol.visual import validate_request
from ars.base.project.revisions import prepare_position_revision
from ars.app.runtime.reload.replacement import EditorRevision


class Context:
    def __init__(self,path):self.path=path
    def write(self,name,value):
        p=self.path/name
        with p.open('x',encoding='utf-8') as f:json.dump(value,f)
        return p


class Edits(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.context=Context(Path(self.tmp.name))
        from ars.base.project.loading import load_project
        config,_=load_project(Path(__file__).resolve().parents[2]/'examples/soft-goods/panda-ring/scene.json')
        self.base={'index':0,'config_sha256':config.sha256,'definition':str(self.context.write('base.json',config.to_dict()))}
        self.edit={'entity':'bench','position':[1,2,3],'base_revision':config.sha256,'generation':0}

    def test_position_only_immutable(self):
        before=Path(self.base['definition']).read_bytes()
        revision=prepare_position_revision(self.base,self.edit,self.context,1)
        old=json.loads(before);new=json.loads(Path(revision['definition']).read_text())
        self.assertEqual(new['statics'][0]['position'],[1,2,3]);new['statics'][0]['position']=old['statics'][0]['position']
        self.assertEqual(new,old);self.assertEqual(Path(self.base['definition']).read_bytes(),before)

    def test_invalid_edit_never_writes(self):
        for extra in ({'entity':'ground'},{'base_revision':'0'*64},{'position':[float('nan'),0,0]},{'position':[True,0,0]},{'half_extents':[2,2,2]}):
            with self.subTest(extra=extra),self.assertRaises((ValueError,TypeError)):
                prepare_position_revision(self.base,{**self.edit,**extra},self.context,1)
        self.assertEqual(len(list(self.context.path.iterdir())),1)

    def test_wire_contract(self):
        message={'schema':'ars.editor-request.v1','id':'edit1','session_id':'s','kind':'project_edit','edit':self.edit}
        self.assertEqual(validate_request(message,'s'),'project_edit')
        for extra in ({'command':{}},{'session_id':'old'},{'edit':{**self.edit,'generation':True}}):
            with self.assertRaises(ValueError):validate_request({**message,**extra},'s')

    def test_failed_candidate_keeps_old_owner(self):
        old=object();owner=EditorRevision(old,self.base,self.context,'python','cpu')
        with patch('ars.app.runtime.reload.replacement.WorkerProcess',side_effect=RuntimeError('build failed')):
            with self.assertRaisesRegex(RuntimeError,'build failed'):owner.prepare(self.edit)
        self.assertIs(owner.worker,old);self.assertIs(owner.revision,self.base)

if __name__=='__main__':unittest.main()

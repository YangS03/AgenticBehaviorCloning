import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from ars.base.contracts.scene.robots import EffectorBinding, RobotDefinition
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.base.contracts.robots.pack import load_pack

FIXTURE=Path(__file__).resolve().parents[1]/"fixtures/joints.json"


class Robots(unittest.TestCase):
    def test_explicit_pack_roundtrip_and_separate_install(self):
        config,_=load_project(FIXTURE)
        a,b=config.robots
        self.assertEqual(a.definition,b.definition)
        self.assertNotEqual(a.position,b.position)
        self.assertNotEqual(a.effector_id,b.effector_id)
        self.assertEqual(config.sha256,SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256)

    def test_pack_identity_and_escape(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
            root=Path(tmp);outside=root/"robot.json";outside.write_text('{}',encoding="utf-8")
            pack=root/"pack";pack.mkdir();manifest=pack/"manifest.json"
            manifest.write_text(json.dumps({"schema_version":1,"definition":"../robot.json","sha256":hashlib.sha256(outside.read_bytes()).hexdigest()}),encoding="utf-8")
            digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,"escapes"):load_pack(manifest,digest)
            with self.assertRaisesRegex(ValueError,"manifest hash"):load_pack(manifest,"0"*64)

    def test_gains_ids_axis_and_limits_rejected(self):
        config,_=load_project(FIXTURE)
        data=json.loads(json.dumps(config.to_dict()))
        data["robots"][1]["effector_id"]=data["robots"][0]["effector_id"]
        with self.assertRaisesRegex(ValueError,"duplicate"):SceneConfig.from_dict(data)
        with self.assertRaises(ValueError):dataclasses.replace(config.robots[0].definition.joints[0],axis=(0,0,0))
        with self.assertRaises(ValueError):dataclasses.replace(config.robots[0].definition.joints[0],home=1.)
        with self.assertRaises(ValueError):dataclasses.replace(config.robots[0].control,kp=[-1.])

    def test_action_indices_and_strict_width(self):
        binding=EffectorBinding("tool_blue",(7,),(6,),(-.4,),(.4,))
        self.assertEqual(binding.validate([.2]),(.2,))
        for values in ([.2,.1],[1.],[float("nan")],[True]):
            with self.assertRaises(ValueError):binding.validate(values)

import dataclasses
import json
from pathlib import Path
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project


class Soft(unittest.TestCase):
    def test_units_schema_and_limits(self):
        path=Path(__file__).resolve().parents[1]/'fixtures/soft.json'
        config,_=load_project(path);soft=config.softs[0]
        self.assertEqual(soft.lame,(8000.,8000.))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))),config)
        for key,value in (('young',0),('poisson',.5),('poisson',-1),('cells',[2,0,2]),('density',-1),('stiffness_damping',float('nan'))):
            with self.assertRaises(ValueError):dataclasses.replace(soft,**{key:value})
        with self.assertRaises(ValueError):dataclasses.replace(config,solver='xpbd')

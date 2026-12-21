"""Offline records must preserve unknown samples and reject broken identities."""
import copy
import unittest
from ars.base.records.coupling import validate_measurement


class CouplingRecordTests(unittest.TestCase):
    def initial(self):
        return dict(schema='ars.coupling-measurement.v1',config_sha256='a'*64,generation=0,world_id=0,
            step=0,time_s=0.,body_names=['probe'],actor='soft',measurement=None,
            dependencies={k:'1' for k in ('newton','warp-lang','numpy','mujoco','mujoco-warp','superdex-physics')})

    def test_unknown_initial_is_not_zero_measurement(self):
        value=self.initial()
        self.assertIsNone(validate_measurement(value)['measurement'])
        value['step']=1
        with self.assertRaises(ValueError):validate_measurement(value)

    def test_foreign_or_unversioned_records_rejected(self):
        for changes in ({'world_id':1},{'config_sha256':'bad'},{'dependencies':{}},{'time_s':float('nan')},
                        {'body_names':['probe','probe']},{'identity':{'run_id':'bad'}},{'measurement':{}}):
            with self.assertRaises(ValueError):validate_measurement({**self.initial(),**changes})

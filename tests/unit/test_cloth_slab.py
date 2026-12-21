"""Pure contract compatibility and topology validation for the slab extension."""
import copy
import hashlib
import json
import unittest
from ars.base.contracts.scene.deformables import ClothGrid, ClothSlab
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.topology import validate_topology


class SlabContractTests(unittest.TestCase):
    def cloth(self, **overrides):
        return ClothGrid(**dict(name='sheet', position=(0, 0, 1), size=(.2, .3), cells=(2, 3),
            areal_density=.5, particle_radius=.001, tri_ke=100., tri_ka=100., tri_kd=.01,
            edge_ke=.1, edge_kd=.001, **overrides))

    def test_old_fingerprint_and_roundtrip(self):
        scene = SceneConfig(bodies=(), cloths=(self.cloth(),), solver='vbd')
        legacy = json.loads(json.dumps(scene.to_dict()))
        self.assertNotIn('slab', legacy['cloths'][0])
        self.assertEqual(scene.sha256, 'e993d7905d064d6f6d065c9c675025b6ab4bdf75f5f77ff9762a9d0bc0eea09b')
        self.assertEqual(scene.sha256, hashlib.sha256(json.dumps(legacy, sort_keys=True, allow_nan=False).encode()).hexdigest())
        legacy['bodies'] = []
        legacy['cloths'] = list(legacy['cloths'])
        self.assertEqual(SceneConfig.from_dict(legacy).sha256, scene.sha256)

    def test_invalid_slab_and_unknown_parameter(self):
        for thickness in (0., -1., float('nan'), True):
            with self.assertRaises(ValueError):
                ClothSlab(thickness, 3000., 10000., .01)
        with self.assertRaises(ValueError):
            self.cloth(slab={'thickness': .005})
        data = SceneConfig(bodies=(), cloths=(self.cloth(),), solver='vbd').to_dict()
        data['bodies'] = []
        data['cloths'] = list(data['cloths'])
        data['cloths'][0]['slab'] = {'thickness': .005, 'typo': 3}
        with self.assertRaises(ValueError):
            SceneConfig.from_dict(data)

    def test_slab_changes_fingerprint(self):
        membrane = SceneConfig(bodies=(), cloths=(self.cloth(),), solver='vbd')
        slab = SceneConfig(bodies=(), cloths=(self.cloth(slab=ClothSlab(.005, 3000., 10000., .01)),), solver='vbd')
        self.assertNotEqual(slab.sha256, membrane.sha256)

    def test_invalid_topology(self):
        material = dict(areal_density=.5, particle_radius=.001, tri_ke=100., tri_ka=100.,
                        tri_kd=.01, edge_ke=.1, edge_kd=.001, zero_rest_angle=False, slab=None)
        entity = dict(name='sheet', kind='cloth', backend='newton-vbd', representation='membrane',
                      start=0, end=3, surface_count=3, mid_triangles=[[0, 1, 2]],
                      triangles=[[0, 1, 2]], tets=[], material=material)
        valid = dict(schema='ars.deformable-topology.v1', config_sha256='0'*64, particle_count=3, entities=[entity])
        validate_topology(valid)
        for key, bad in [('triangles', [[0, 1, 3]]), ('mid_triangles', [[0, 0, 1]]), ('surface_count', 4), ('backend', 'unknown')]:
            changed = copy.deepcopy(valid)
            changed['entities'][0][key] = bad
            with self.assertRaises(ValueError):
                validate_topology(changed)

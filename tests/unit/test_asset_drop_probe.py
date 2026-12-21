import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import trimesh

from ars.app.evaluation.assets.drop_probe import probe
from ars.world.assets.build.pack import build


class TestPackedCollision(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_cup_coacd_report(self):
        tmp_path = self.work
        self.enterContext(patch.dict("os.environ", ARS_CACHE_ROOT=str(tmp_path / "cache")))
        source = tmp_path / "source"
        source.mkdir()
        cup = trimesh.creation.revolve([[0, 0], [.04, 0], [.04, .06], [.03, .06], [.03, .01], [0, .01]], sections=12)
        cup.export(source / "cup.obj")
        report = build(tmp_path / "packed", "cup", {"kind": "mesh", "dir": str(source)})
        collision = report["collision"]
        assert collision["pieces"] > 1
        assert f"{collision['pieces']} hulls" in collision["reminder"]
        assert "between adjacent hulls" in collision["reminder"]


    def test_blender_cup_uses_separate_colliders(self):
        import json
        import mujoco
        from ars.world.assets.sources import digest
        from ars.world.assets.build.blender import collider_digests
        folder = self.work / 'export'
        (folder / 'collision').mkdir(parents=True)
        cup = trimesh.creation.revolve([[0,0],[.04,0],[.04,.06],[.03,.06],[.03,.01],[0,.01]], sections=12)
        cup.export(folder / 'asset.glb')
        (folder / 'model.py').write_text('# fixture')
        pieces = [([.08,.08,.01], [0,0,.005])]
        for sign in (-1, 1):
            pieces.extend([([.01,.08,.05],[sign*.035,0,.035]), ([.06,.01,.05],[0,sign*.035,.035])])
        for i, (size, pos) in enumerate(pieces):
            trimesh.creation.box(size).apply_translation(pos).export(folder / 'collision' / f'{i}.obj')
        hashes = collider_digests(folder)
        (folder / 'blender.json').write_text(json.dumps(dict(blender_version='4.5.16',
            sha256=digest(folder / 'model.py'), glb_sha256=digest(folder / 'asset.glb'), collision_sha256=hashes)))
        out = self.work / 'packed'
        report = build(out, 'cup', dict(kind='import', dir=str(folder)))
        entry = out / report['entry']
        model = mujoco.MjModel.from_xml_path(str(entry))
        self.assertEqual(sum(model.geom_group == 3), len(pieces))
        self.assertTrue(any(model.geom_contype == 0))
        from ars.world.scene.native_scene import native_scene
        scene = out / 'scene.json'
        scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2,
            statics=[dict(name='table', kind='box', position=[0,0,.5], half_extents=[.2,.2,.1])],
            bodies=[dict(name='bead', position=[0,0,.64], half_extents=[.004]*3)],
            objects=[dict(name='cup', pack=report['pack'], pack_sha256=report['pack_sha256'],
                          source_root='.', position=[0,0,.602])])))
        assembled = native_scene(scene, cache=self.work / 'cache')
        mujoco.mj_step(assembled.model, assembled.data, nstep=500)
        self.assertAlmostEqual(assembled.data.body('bead').xpos[2], .614, delta=.001)
        self.assertLess(max(abs(assembled.data.qvel)), .001)
        self.assertIn(hashes['0.obj'], (out / 'evidence/cup.json').read_text())

    def test_drop_through_gap_and_onto_bottom(self):
        tmp_path = self.work
        report = build(tmp_path / "packed", "tray", {"kind": "primitives", "geoms": [
            {"type": "box", "size": [.02, .05, .005], "pos": [x, 0, .005]} for x in [-.03, .03]]})
        gap, solid = probe(tmp_path / "packed" / report["entry"], .004, [(x, 0, .05, .01) for x in [0, .03]])
        assert gap["bottom_minus_inner_z"] < -.01
        assert abs(solid["bottom_minus_inner_z"]) < .0005
        assert solid["speed_m_s"] < .001

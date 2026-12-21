import json
from pathlib import Path
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from ars.world.assets.build import blender, pack
from ars.app.evaluation.assets import contract
from ars.world.assets.sources import digest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/soft-goods/blender-assets"


class BlenderImportTest(unittest.TestCase):
    def test_script_to_checked_scene_files(self):
        try:
            blender.executable()
        except blender.BlenderError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = EXAMPLE / "evidence/blender/cushion.py"
            shutil.copyfile(source, root / "source.py")
            record = blender.export(root, "source.py", "export")
            out = root / "packed"
            result = pack.build(out, "cushion", {"kind": "import", "dir": root / "export", "scale": 0.5})
            check = contract.check(out, result["entry"], pack=result["pack"])
            self.assertTrue(check["ok"], check)
            evidence = json.loads((out / "evidence/cushion.json").read_text())["asset_source"]
            self.assertEqual(evidence["blender_version"], record["blender_version"])
            self.assertIn(evidence["script"], pack.scene_files(result))
            self.assertEqual(digest(out / evidence["script"]), digest(source))
            self.assertEqual(evidence["sha256"], digest(source))
            bbox = result["importer"]["bbox_m"]
            self.assertAlmostEqual(bbox["max"][0] - bbox["min"][0], 0.212, places=2)
            geoms = ET.parse(out / result["entry"]).findall(".//geom")
            self.assertTrue(any(g.get("contype") == "0" for g in geoms))
            self.assertGreater(result["collision"]["pieces"], 0)

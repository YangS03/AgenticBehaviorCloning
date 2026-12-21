"""Source and semantic contracts, runnable without a simulation installation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from ars.world.assets.sources import contained, digest
from ars.base.contracts.robots.pack import read_manifest
from ars.world.robots.library.catalog import RobotCatalog, library_pack
from ars.world.robots.model import fingerprint


class RobotCatalogTests(unittest.TestCase):
    def test_library_pack_finds_a_pack_by_id_or_category_path(self):
        hand = library_pack('leap-hand-right')
        self.assertEqual(hand.relative_to(hand.parents[2]).as_posix(), 'robots/hands/leap-hand-right')
        self.assertEqual(library_pack('hands/leap-hand-right'), hand)
        with self.assertRaises(FileNotFoundError):
            library_pack('no-such-pack')

    def test_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            for ref in ("../escape", str(Path(d).anchor)):
                with self.assertRaises(ValueError):
                    contained(d, ref)
            self.assertEqual(contained(d, "assets/a.obj"), Path(d)/"assets/a.obj")

    def test_offline_imports(self):
        code = "import sys; from ars.world.robots.manager import RobotManager; from ars.world.robots.model import RobotModelIR; assert not any(n in sys.modules for n in ('newton','warp','numpy','mujoco'))"
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"sem.json").write_text("{}")
            manifest = {"schema_version":2,"id":"fixture","source":"mujoco_menagerie","entry":"fixture/a.xml",
                        "semantics":"sem.json","semantics_sha256":digest(root/"sem.json")}
            (root/"manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(read_manifest(root/"manifest.json")[1], {})
            (root/"sem.json").write_text('{"changed":true}')
            with self.assertRaises(ValueError):
                read_manifest(root/"manifest.json")

    def test_catalog_requires_explicit_git_root(self):
        with self.assertRaises(ValueError):
            RobotCatalog(".")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                RobotCatalog(d)

    def test_fingerprint_distinguishes_content(self):
        self.assertEqual(fingerprint({"a":1,"b":2}), fingerprint({"b":2,"a":1}))
        self.assertNotEqual(fingerprint({"a":1}), fingerprint({"a":2}))


if __name__ == "__main__":
    unittest.main()

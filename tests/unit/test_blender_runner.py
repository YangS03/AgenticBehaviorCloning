import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ars.world.assets.build.blender import BlenderError, export, next_step
from ars.world.assets.sources import digest


class BlenderRunnerTest(unittest.TestCase):
    def test_next_step_names_the_glb_and_the_import_spec(self):
        text = next_step(Path("exports") / "bottle", dict(blender_version="4.5.16"))
        self.assertIn("GLB: exports/bottle/asset.glb (Blender 4.5.16)", text)
        self.assertIn('{"kind":"import","dir":"exports/bottle"}', text)
        self.assertIn('"blender":"exports/bottle"', text)

    def test_subprocess_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            driver = root / "fake.py"
            driver.write_text("""import os, sys, time
from pathlib import Path
mode = os.environ['FAKE_MODE']
if mode == 'success':
    assert sys.argv[1:3] == ['-t', '2']
    del sys.argv[1:3]
if sys.argv[1:] == ['--version']:
    print('USD thread configuration notice')
    print('Blender ' + ('4.4.0' if mode == 'version' else '4.5.9') + ' LTS')
    sys.exit(0)
assert sys.argv[1:6] == ['-b', '--factory-startup', '--python-exit-code', '1', '--python']
assert Path(sys.argv[6]) == Path.cwd() / 'model.py'
assert sys.argv[7:] == ['--', 'asset.glb']
print('model log', flush=True)
if mode == 'timeout': time.sleep(1)
if mode == 'fail': sys.exit(3)
if mode != 'empty': Path('asset.glb').write_bytes(b'mesh')
""", encoding="utf-8")
            if os.name == "nt":
                binary = root / "fake.cmd"
                binary.write_text(f'@"{sys.executable}" "{driver}" %*\n')
            else:
                binary = root / "fake"
                binary.write_text(f"#!{sys.executable}\n" + driver.read_text())
                binary.chmod(0o700)
            (root / "ars-env.json").write_text(json.dumps({"blender": str(binary)}))
            with patch.object(sys, "prefix", str(root)), patch.dict(os.environ, ARS_BLENDER=""):
                from ars.world.assets.build.blender import executable
                self.assertEqual(executable(), str(binary))
            with patch.dict(os.environ, ARS_BLENDER=str(binary), ARS_BLENDER_THREADS="2", FAKE_MODE="success"):
                record = export(root, "fake.py", "export")
                self.assertEqual(record, dict(sha256=digest(driver), blender_version="4.5.9",
                                              glb_sha256=digest(root / "export/asset.glb")))
                self.assertEqual(record, json.loads((root / "export/blender.json").read_text()))
                for mode, code in [("timeout", "BLENDER_STALLED"), ("fail", "BLENDER_FAILED"),
                                   ("version", "BLENDER_VERSION"), ("empty", "BLENDER_NO_EXPORT")]:
                    with self.subTest(mode=mode), patch.dict(os.environ, ARS_BLENDER_THREADS="", FAKE_MODE=mode):
                        with self.assertRaises(BlenderError) as raised:
                            export(root, "fake.py", "retry", stall_s=0.1 if mode == "timeout" else 10)
                        self.assertEqual(raised.exception.code, code)
                        self.assertFalse((root / "retry").exists())
                        self.assertEqual(list(root.glob(".retry.*")), [])
                with patch.dict(os.environ, ARS_BLENDER=str(root / "missing")):
                    with self.assertRaisesRegex(BlenderError, "BLENDER_MISSING"):
                        export(root, "fake.py", "retry")

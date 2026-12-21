"""Scene options from a composed pack's recorded physics verification, and the verifier the composition tooling
registers with scene compile (ars.world.robots.adapters.verified)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.world.assets.sources import digest
from ars.world.robots.adapters import verified


def scene(root, *, verified_at, control_hz):
    """A scene with one composed pack whose provenance records a passed verification at 5 ms and `verified_at` Hz."""
    (root / 'provenance.json').write_text(json.dumps(dict(physics_verification=dict(
        passed=True, failure=None, options={**verified.SUPPORT_OPTIONS, 'timestep': .005}, control_hz=verified_at))))
    manifest = root / 'manifest.json'
    manifest.write_text('{}')
    robot = dict(name='robot', pack=str(manifest), source_root=str(root), pack_sha256=digest(manifest))
    return SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', model_robots=[robot],
                                      control_hz=control_hz))


class VerifiedOptionsTests(unittest.TestCase):
    def test_recorded_options_need_no_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            config = verified.scene_with_verified_options(scene(Path(tmp), verified_at=100, control_hz=100), tmp,
                                                          verify=lambda *a: calls.append(a))
            self.assertEqual((calls, config.substeps), ([], 2))

    def test_other_control_rate_calls_the_injected_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            config = verified.scene_with_verified_options(scene(Path(tmp), verified_at=100, control_hz=50), tmp,
                                                          verify=lambda *a: calls.append(a))
            (pack, _, options, control_hz, cache), = calls
            self.assertEqual((pack, options['timestep'], control_hz, cache), (Path(tmp), .005, 50, tmp))
            self.assertEqual(config.substeps, 4)

    def test_default_verifier_is_loaded_by_name_only_for_a_recheck(self):
        # A fresh process that never imports the composition tooling: compiling options for a robot verified at
        # another control rate loads DEFAULT_VERIFIER by name and calls it; recorded options load nothing.
        code = """
import json, sys, types
from pathlib import Path
from ars.world.robots.adapters import verified
sys.path.insert(0, sys.argv[1])
from test_robot_verified_options import scene
root = Path(sys.argv[2])
calls = []
module, name = verified.DEFAULT_VERIFIER.split(':')
assert not any(m.startswith('ars.world.robots.parts') for m in sys.modules)
verified.scene_with_verified_options(scene(root, verified_at=100, control_hz=100), str(root))
assert module not in sys.modules
sys.modules[module] = types.SimpleNamespace(**{name: lambda *a: calls.append(a[3])})
config = verified.scene_with_verified_options(scene(root, verified_at=100, control_hz=50), str(root))
print(json.dumps([calls, config.substeps]))
"""
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, '-c', code, str(Path(__file__).parent), tmp], check=True,
                                 capture_output=True, text=True).stdout
        self.assertEqual(json.loads(out.splitlines()[-1]), [[50], 4])

    def test_default_verifier_names_the_tooling_recheck(self):
        from importlib import import_module
        module, name = verified.DEFAULT_VERIFIER.split(':')
        from ars.world.robots.parts.verification import recheck_scene
        self.assertIs(getattr(import_module(module), name), recheck_scene)

if __name__ == '__main__':
    unittest.main()

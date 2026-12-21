import json
from pathlib import Path
import tempfile
import unittest

from ars.world.robots.manager import build_manager

ROOT = Path(__file__).resolve().parents[2]


class PackMass(unittest.TestCase):
    def test_published_derived_mass_matches_ir(self):
        managers = {}
        with tempfile.TemporaryDirectory() as cache:
            for path in sorted((ROOT / 'content/robots').glob('*/*/manifest.json')):
                part = json.loads(path.with_name('part.json').read_bytes())
                mass = part.get('properties', {}).get('mass_kg', {})
                if mass.get('source') != 'ir:sum(bodies.mass)':
                    continue
                manifest = json.loads(path.read_bytes())
                source = ROOT / 'third_party/mujoco_menagerie' if manifest['source'] == 'mujoco_menagerie' else path.parent
                with self.subTest(pack=manifest['id']):
                    ir = build_manager(managers, source, Path(cache)).prepare(path).ir
                    self.assertAlmostEqual(sum(body['mass'] for body in ir.bodies), mass['value'], delta=.001)

    def test_named_home_respects_joint_stops(self):
        import os
        import mujoco
        managers = {}
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(os.environ.get('ARS_CACHE_ROOT', tmp))
            for path in sorted((ROOT / 'content/robots').glob('*/*/manifest.json')):
                manifest = json.loads(path.read_bytes())
                home = json.loads((path.parent / manifest['semantics']).read_bytes()).get('home')
                source = ROOT / 'third_party/mujoco_menagerie' if manifest['source'] == 'mujoco_menagerie' else path.parent
                with self.subTest(pack=manifest['id']):
                    prepared = build_manager(managers, source, cache).prepare(path)
                    model = mujoco.MjModel.from_xml_path(str(prepared.xml))
                    qpos = model.key(home).qpos if home is not None and model.nkey else model.qpos0
                    for j in range(model.njnt):
                        if model.jnt_limited[j] and model.jnt_type[j] in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                            lo, hi = model.jnt_range[j]
                            value = qpos[model.jnt_qposadr[j]]
                            self.assertLessEqual(max(lo - value, value - hi), 1e-4,
                                                 f'{model.joint(j).name}: home {value} outside [{lo}, {hi}]')

"""Structure ratchets (ars dev check, check f; src/ars/front/cli/structure.py)."""
import os
from pathlib import Path
import tempfile
import unittest

from ars.front.cli.structure import (MODULE_LINES, check_structure, ratchet_document, structure_facts, update_structure,
                                     write_ratchets)

ROOT = Path(__file__).resolve().parents[2]


class StructureRatchet(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        for package in ('', 'world/', 'world/physics/', 'world/physics/fba/', 'world/physics/fba/integration/',
                        'world/robots/', 'world/robots/parts/'):
            self.write(package + '__init__.py')
        (self.root / 'tests/unit').mkdir(parents=True)

    def write(self, name, *lines):
        path = self.root / 'src/ars' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(line + '\n' for line in lines), encoding='utf-8')

    def record(self, mode='recorded'):
        write_ratchets(self.root, ratchet_document(structure_facts(self.root), mode=mode))
        self.assertEqual(check_structure(self.root), [])

    def issues(self, *words):
        found = check_structure(self.root)
        self.assertTrue(found and all(any(w in i for i in found) for w in words), found)

    def test_current_tree_matches_ratchets(self):
        self.assertEqual(check_structure(ROOT), [])

    def test_directory_cycle_lazy_and_eager(self):
        self.write('world/physics/a.py', 'X = 1')
        self.write('world/physics/backends/fba/b.py', 'def f():', '    from ars.world.physics import a')
        self.record()
        self.write('world/physics/a.py', 'def g():', '    from ars.world.physics.backends.fba import b')
        self.issues('dir_cycles all world: new or larger directory cycle')
        self.record()
        self.write('world/physics/a.py', 'X = 1')
        self.issues('stale', 'dir_cycles all world: recorded cycle')

    def test_module_cycle_counts_import_time_only(self):
        self.write('world/physics/a.py', 'from ars.world.physics import b')
        self.write('world/physics/b.py', 'def f():', '    from ars.world.physics import a')
        self.record()
        self.write('world/physics/b.py', 'from ars.world.physics import a')
        self.issues('module_cycles: new or larger import-time cycle')

    def test_private_imports_and_execution_reads(self):
        self.write('world/robots/x.py', '_helper = 1')
        self.write('world/physics/a.py', 'def f(execution):', '    return execution._host')
        self.record()
        self.write('world/physics/b.py', 'from ars.world.robots.x import _helper', 'def g(e):', '    return e._roller_axes')
        self.issues('private_imports: ars.world.physics.b -> ars.world.robots.x:_helper 1 > allowed 0',
                    'execution_private: world/physics/b.py 1 > allowed 0')
        self.write('world/physics/b.py', 'X = 1')
        self.write('world/physics/a.py', 'X = 1')
        self.issues('stale, execution_private: world/physics/a.py 0 < allowed 1')
        update_structure(self.root)
        self.assertEqual(check_structure(self.root), [])

    def test_module_size_pins_growth_only(self):
        self.write('world/physics/big.py', *['x = 1'] * (MODULE_LINES + 5))
        self.record()
        self.write('world/physics/big.py', *['x = 1'] * (MODULE_LINES + 2))
        self.assertEqual(check_structure(self.root), [])
        self.write('world/physics/big.py', *['x = 1'] * (MODULE_LINES + 6))
        self.write('world/physics/new.py', *['x = 1'] * (MODULE_LINES + 1))
        self.issues('big.py has 806 lines > allowed 805', 'new.py has 801 lines > allowed 800')
        self.write('world/physics/backends/fba/frozen.py', *['x = 1'] * (MODULE_LINES * 2))
        self.assertNotIn('world/physics/backends/fba/frozen.py', structure_facts(self.root)['module_lines'])

    def test_fba_boundary_recorded_then_enforced(self):
        self.write('world/physics/backends/fba/core.py', 'X = 1')
        self.write('world/physics/backends/fba/integration/effect.py', 'from ars.world.physics.backends.fba import core')
        self.write('world/physics/user.py', 'from ars.world.physics.backends.fba.integration import effect')
        self.record(mode='enforced')
        self.write('world/physics/other.py', 'def f():', '    from ars.world.physics.backends.fba import core')
        self.write('world/physics/backends/fba/out.py', 'from ars.world.robots import parts')
        self.issues('fba_boundary: ars.world.physics.other -> ars.world.physics.backends.fba.core',
                    'fba_boundary: ars.world.physics.backends.fba.out -> ars.world.robots.parts')
        self.record(mode='recorded')
        document = ratchet_document(structure_facts(self.root), mode='enforced')
        self.assertEqual(document['fba_boundary']['allowed'], {})
        self.assertEqual(len(check_structure(self.root, document=document)), 2)

    def test_robot_runtime_must_not_import_tooling(self):
        self.write('world/robots/parts/compose.py', 'X = 1')
        self.write('world/robots/parts/use.py', 'from ars.world.robots import model')
        self.write('world/robots/model.py', 'X = 1')
        self.record()
        self.write('world/robots/model.py', 'def f():', '    from ars.world.robots.parts import compose')
        self.issues('robots_tooling: ars.world.robots.model -> ars.world.robots.parts.compose 1 > allowed 0')

    def test_update_never_raises_an_allowance(self):
        self.record()
        self.write('world/physics/b.py', 'def g(execution):', '    return execution._x')
        with self.assertRaises(ValueError):
            update_structure(self.root)


if __name__ == '__main__':
    unittest.main()

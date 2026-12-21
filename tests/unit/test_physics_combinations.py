"""Combination rules (world.physics.core.registry.COMBINATIONS): each rejected combination raises its own error and message."""
import unittest
from types import SimpleNamespace

from ars.base.contracts.checkpoint import CheckpointMode
from ars.world.physics.core.registry import COMBINATIONS, PROCESS_COMBINATIONS, check_combination

BASE = dict(particles=(), particle_options=None, cuttables=(), solver='mujoco', vbd_backend='vbd', fba=None, host=None, one_way=None, fba_coupling=None, cloths=(),
            softs=(), rods=(), cables=(), constraints=(), behavior=None, solver_options=None, self_contact=None,
            contaminated_surfaces=(), cloth_uipc=(), peeling=None, model_robots=(), fluid=None,
            porous_bath=None, passive_forces=None, thermal=None, gas=None, writing=None)
OFF, ON = CheckpointMode.parse(False), CheckpointMode.parse(True)
IMPULSE = SimpleNamespace(feedback='contact_impulse', exchange_substeps=None)

# rule name -> (config fields, check_combination arguments, expected message)
CASES = {
    'particles_worlds': (dict(particles=(1,)), dict(num_worlds=2), 'particles cannot be combined with num_worlds'),
    'cutting_solver': (dict(cuttables=(1,), solver='vbd'), {}, 'rigid cutting requires native MuJoCo'),
    'cutting_worlds': (dict(cuttables=(1,)), dict(num_worlds=2), 'rigid cutting does not support multi-world'),
    'cutting_state': (dict(cuttables=(1,), cloths=(1,)), {}, 'rigid cutting cannot carry'),
    'rules_worlds': (dict(constraints=(1,)), dict(num_worlds=2), 'axial constraints and object behaviour'),
    'fba_graph': (dict(fba=object(), solver='fba'), dict(use_cuda_graph=True), 'FBA requires outer eager'),
    'fba_worlds': (dict(fba=object(), solver='fba'), dict(num_worlds=2), 'FBA does not support Fleet'),
    'world_count': ({}, dict(num_worlds=0), 'positive world count required'),
    'deformable_worlds': (dict(cloths=(1,)), dict(num_worlds=2), 'deformable Fleet not validated'),
    'self_contact_single_world': (dict(self_contact=object()), dict(num_worlds=2),
                                  r'self_contact requires single-world execution \(no Fleet'),
    'contact_impulse_graph': (dict(host=IMPULSE), dict(use_cuda_graph=True, device='cuda:0'),
                              'contact_impulse graph requires CUDA MuJoCo'),
    'noslip_cuda': (dict(solver_options=SimpleNamespace(noslip_iterations=3)), dict(device='cuda:0'),
                    'noslip_iterations requires the MuJoCo CPU solver'),
    'coupled_cpu_worlds': (dict(one_way=object()), dict(num_worlds=2), 'coupled_solver'),
    'motors_cpu_worlds': (dict(model_robots=(SimpleNamespace(motor_model={}),)), dict(num_worlds=2), 'motor_model runs several worlds on CUDA only'),
}


def check(fields, **kwargs):
    args = dict(num_worlds=None, mode=OFF, use_cuda_graph=False, device='cpu')
    args.update(kwargs)
    config = SimpleNamespace(**{**BASE, **fields})
    check_combination(config, args.pop('num_worlds'), args.pop('mode'), args.pop('use_cuda_graph'), **args)


class Combinations(unittest.TestCase):
    def test_rejected_combinations_raise_their_message(self):
        for name, (fields, kwargs, message) in CASES.items():
            with self.subTest(rule=name), self.assertRaisesRegex(ValueError, message):
                check(fields, **kwargs)

    def test_accepted_runs_pass(self):
        check({})
        check({}, num_worlds=4, use_cuda_graph=True, device='cuda:0')
        check(dict(cloths=(1,), self_contact=object()), mode=ON)
        check(dict(host=SimpleNamespace(feedback='contact_impulse', exchange_substeps=2)), use_cuda_graph=True,
              device='cuda:0')
        check(dict(solver_options=SimpleNamespace(noslip_iterations=3)))
        check(dict(one_way=object()), num_worlds=1)
        check(dict(cuttables=(1,), contaminated_surfaces=(1,)), mode=ON)
        check(dict(cuttables=(1,)), mode=CheckpointMode.parse('boundaries'), use_cuda_graph=True, device='cuda:0')

    def test_coupled_cpu_worlds_keeps_its_error_type(self):
        from ars.world.physics.backends.mujoco.cpu_worlds import CpuWorldsUnsupported
        with self.assertRaises(CpuWorldsUnsupported):
            check(dict(one_way=object()), num_worlds=2)

    def test_every_rule_has_a_case_or_is_an_effect_rule(self):
        names = {rule.name for rule in COMBINATIONS}
        self.assertEqual({n for n in names if not n.endswith(('_single_world', '_checkpoint'))}
                         | {'self_contact_single_world'},
                         set(CASES) | {'particles_graph'})
        self.assertEqual(len(names), len(COMBINATIONS))

    def test_eager_particle_solver_refuses_graph(self):
        # particles_graph: every particle solver row claims cuda_graph today, so an eager row is patched in.
        import dataclasses
        from unittest import mock
        from ars.base.contracts import solvers
        eager = dataclasses.replace(solvers.MPM_MATERIAL, features={})
        grains = dict(particles=(SimpleNamespace(material='sand'),))
        with mock.patch.dict(solvers.PARTICLE_SOLVERS, {'mpm': eager}):
            with self.assertRaisesRegex(ValueError, 'a particle solver of this scene runs eagerly'):
                check(grains, use_cuda_graph=True, device='cuda:0')
            check(grains, device='cuda:0')
        check(grains, use_cuda_graph=True, device='cuda:0')


VBD_CLOTH = dict(solver='vbd', cloths=(1,))
FBA_CLOTH = dict(solver='fba', fba=object(), cloths=(1,))
# Process worlds (worlds_mode='process'): rule name or single-world rule -> (fields, arguments, expected message)
PROCESS_CASES = {
    'process_world_count': (VBD_CLOTH, dict(num_worlds=0), 'process worlds require a positive world count'),
    'process_checkpoints': (VBD_CLOTH, dict(num_worlds=4, mode=ON), 'process worlds run with checkpoints off'),
    'process_rows': ({}, dict(num_worlds=4), 'process worlds are validated for particle_iteration vbd, solver fba, '
                                             'solver vbd only'),
    'nedo': (dict(VBD_CLOTH, vbd_backend='nedo'), dict(num_worlds=4), 'process worlds are validated for'),
    'one_way': (dict(VBD_CLOTH, solver='mujoco', one_way=object()), dict(num_worlds=4), 'process worlds are validated'),
    # The run of one worker keeps the single-world rules.
    'fba_graph': (FBA_CLOTH, dict(num_worlds=4, use_cuda_graph=True), 'FBA requires outer eager'),
}


class ProcessWorlds(unittest.TestCase):
    def test_claiming_rows_get_process_worlds(self):
        for fields in (VBD_CLOTH, FBA_CLOTH, dict(VBD_CLOTH, self_contact=object())):
            check(fields, num_worlds=4, worlds_mode='process')
            check(fields, num_worlds=4, worlds_mode='process', device='cuda:0')

    def test_refusals(self):
        for name, (fields, kwargs, message) in PROCESS_CASES.items():
            with self.subTest(rule=name), self.assertRaisesRegex(ValueError, message):
                check(fields, worlds_mode='process', **kwargs)
        self.assertEqual({r.name for r in PROCESS_COMBINATIONS} - set(PROCESS_CASES), set())

    def test_batched_worlds_unchanged(self):
        with self.assertRaisesRegex(ValueError, 'deformable Fleet not validated'):
            check(VBD_CLOTH, num_worlds=4)
        with self.assertRaisesRegex(ValueError, 'worlds_mode must be one of'):
            check(VBD_CLOTH, num_worlds=4, worlds_mode='threads')


if __name__ == '__main__':
    unittest.main()

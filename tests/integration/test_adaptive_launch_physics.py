"""Bitwise CUDA rollout comparisons and perf lane inputs for default Warp launches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PERF_CASES = ('cloth', 'fba', 'fba-tiny', 'pbf-quarter', 'pbf', 'mpm', 'surface')
PERF_SPEC = dict(renderer='nyx_fast', render_frames=0, render_warmup=0, sim_seconds=4.5, warmup_steps=25)
_SCENES = dict(cloth='soft-goods/deformables/tablecloth/scene.json', fba='soft-goods/deformables/fba/tet.json',
               pbf='fluids-granular/liquid-pour/scene.json', mpm='fluids-granular/granular-pour/scene.json',
               surface='fluids-granular/surface-fluid-phases/scene.json')
_REPO = Path(__file__).resolve().parents[2]


def prepare(work_dir, repo_root, case):
    source = repo_root / 'examples' / _SCENES[case.split('-')[0]]
    if case not in ('cloth', 'fba', 'pbf-quarter'):
        return source
    data = json.loads(source.read_text())
    if case == 'cloth':
        data['cloths'][0]['cells'] = [32, 32]
    elif case == 'fba':
        data['softs'][0]['cells'] = [4, 4, 4]
    else:
        data['particles'][0]['spacing_m'] = 0.00397
        data['particle_options'].update(max_particles=200000, min_rtf=0.001)
    for robot in data.get('robots', []):
        for field in ('pack', 'source_root'):
            robot[field] = str((source.parent / robot[field]).resolve())
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / 'scene.json'
    target.write_text(json.dumps(data))
    return target


def step_action(execution, index, dt, case):
    if case in ('pbf', 'pbf-quarter', 'mpm'):
        tilt = 1.95 * min(1., max(0., (index / 60. - 0.1) / 2.))
        execution.robots.set_actuator_controls('rig', {'tilt': tilt})
    elif case == 'surface' and index > 18:
        execution.robots.set_actuator_controls('rig', {'tilt': 1.35 * min(1., (index / 60. - 0.3) / 1.8)})


def _rollout(case, work, device):
    from ars.base.contracts.physics.effects import effect
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene, cuda_graph_supported

    config, _ = load_project(prepare(work / case, _REPO, case))
    runtime = compile_scene(config, device=device, use_cuda_graph=cuda_graph_supported(config, device), cache=work / 'cache')
    hashes = []
    try:
        ex = getattr(runtime, 'execution', runtime)
        for index in range(200):
            step_action(ex, index, 1. / config.control_hz, case)
            runtime.step(1)
            state = ex.state_0
            arrays = [getattr(state, name, None) for name in ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'particle_q', 'particle_qd')]
            if case == 'surface':
                layer, = effect(ex, 'surface_fluid').render().layers
                arrays.extend((layer.foam, layer.crema, layer.u, layer.v))
            digest = hashlib.sha256()
            for array in arrays:
                if array is not None and array.size:
                    digest.update(array.numpy().tobytes())
            hashes.append(digest.hexdigest())
    finally:
        runtime.close()
    return hashes


class AdaptiveLaunchPhysics(unittest.TestCase):
    def test_cuda_hashes(self):
        import warp as wp
        device = os.environ.get('ARS_TEST_DEVICE', 'cuda:0')
        if not device.startswith('cuda') or not wp.is_cuda_available():
            self.skipTest('CUDA required')
        launch = wp.launch.__wrapped__ if getattr(wp.launch, '_ars_adaptive', False) else wp.launch
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            for case in PERF_CASES:
                with self.subTest(scene=case), patch.object(wp, 'launch', launch):
                    with patch.dict(os.environ, ARS_ADAPTIVE_BLOCK_DIM='0'):
                        base = _rollout(case, Path(tmp), device)
                    with patch.dict(os.environ, ARS_ADAPTIVE_BLOCK_DIM='1'):
                        head = _rollout(case, Path(tmp), device)
                    if case in ('cloth', 'fba'):
                        self.assertIsNot(wp.launch, launch)
                    elif case == 'fba-tiny':
                        self.assertIs(wp.launch, launch)
                    self.assertEqual(base, head)


if __name__ == '__main__':
    unittest.main()

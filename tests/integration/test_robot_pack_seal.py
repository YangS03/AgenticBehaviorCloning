"""A minimal scene with one robot pack, imported the way the agent tools do (bundle.import_robot), passes the GEN-06
package check, seals, and loads from another directory with every mesh present and no host path in the payload.
The packs cover the failure classes seen in agent runs: archived upstream URDFs with package:// meshes the pack does
not ship (agilex-piper-x), generator paths in provenance (ur3e), and MJCF assets named only by their file (trossen-vx300s,
robotiq-2f85), plus hand packs whose look is MJCF materials in the pack model (wuji-hand-left: vendor meshes in the
pack's meshes directory; sharpa-wave-left: meshes in the Menagerie submodule)."""
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
PACKS = ['content/robots/arms/agilex-piper-x', 'content/robots/arms/ur3e', 'content/robots/arms/trossen-vx300s',
         'content/robots/grippers/robotiq-2f85', 'content/robots/hands/wuji-hand-left',
         'content/robots/hands/sharpa-wave-left', 'content/robots/arms/dobot-cr5a',
         'content/robots/grippers/dh-ag95', 'content/robots/assemblies/dobot-cr5a-dh-ag95']
HOST = re.compile(r'(?<![A-Za-z])[A-Za-z]:[\\/][^\s"\'/]|(?<![\w.:])/(?:data|tmp|home)/')  # not a URL scheme or path
TEXT = {'.json', '.xml', '.urdf', '.xacro', '.md', '.txt', '.yaml', '.obj', '.mtl'}


def seal_one(pack_dir, root):
    from ars.front.cli.main import _validate_sealed_scene
    from ars.base.contracts.scene.repo import package_errors
    from ars.base.project.bundle import canonical, import_robot, pack_recon, seal
    from ars.world.robots.manager import RobotManager
    from ars.base.project.scene_repo import SceneRepo, _run
    pack = REPO / pack_dir / 'manifest.json'
    manifest = json.loads(pack.read_bytes())
    source = REPO / (pack_dir if manifest['source'] == 'local_robot' else 'third_party/mujoco_menagerie')
    repo = root / 'repo'
    repo.mkdir(parents=True)
    robot = dict(name='robot', pack=str(pack),
                 source_root=str(source), position=[0, 0, 0], quaternion=[0, 0, 0, 1])
    (repo / '.gitignore').write_bytes(b'.agent/\n')
    _run(repo, 'init', '-q')
    import_robot(robot, repo, robot_manager=RobotManager)
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                 ground_height=0, contact_gap=0, robots=[robot])
    (repo / 'scene.json').write_bytes(canonical(scene))
    scene_repo = SceneRepo.open(repo / 'scene.json')
    scene_repo.commit('robot', {})
    errors = package_errors(repo, scene, filter(None, _run(repo, 'ls-files', '-z').split('\0')))
    recon = root / 'scene.arsrecon'
    pack_recon(repo, recon)
    sealed = seal(recon, scene_repo.head(), out=root / 'robot.arsscene', validate=_validate_sealed_scene, robot_manager=RobotManager)['scene']
    return errors, Path(sealed)


def open_and_check(sealed, dest):
    from ars.base.project.bundle import open_scene
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    scene = open_scene(sealed, dest=dest)
    problems = []
    for path in sorted(dest.rglob('*')):
        if path.is_file() and '.git' not in path.relative_to(dest).parts and path.suffix.lower() in TEXT:
            hit = HOST.search(path.read_text(encoding='utf-8', errors='replace'))
            if hit:
                problems.append(f'{path.relative_to(dest).as_posix()}: host path {hit.group(0)!r}')
    config, _ = load_project(scene)
    execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=dest.parent / 'compile-cache')
    try:
        execution.step(5)
    finally:
        execution.close()
    return problems


class RobotPackSealTest(unittest.TestCase):
    def test_minimal_robot_scenes_seal_and_load_elsewhere(self):
        os.environ.pop('ARS_CATALOGUE_ROOT', None)  # absolute packs are copied into the scene repository
        for pack_dir in PACKS:
            with self.subTest(pack=pack_dir), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
                root = Path(tmp)
                errors, sealed = seal_one(pack_dir, root / 'build')
                self.assertEqual(errors, [])
                problems = open_and_check(sealed, root / 'elsewhere' / 'scene')
                self.assertEqual(problems, [], '; '.join(problems))

    def test_old_sealed_scene_without_controller_record(self):
        # Scenes sealed before packs had controller.json do not hold it: they load and replay a recording as before.
        import numpy as np
        from ars.base.contracts.robots import controller
        from ars.base.project.bundle import open_scene
        from ars.base.project.loading import load_project
        from ars.world.physics.control.stack import ControlStack
        from ars.world.scene.compiler import compile_scene
        os.environ.pop('ARS_CATALOGUE_ROOT', None)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root = Path(tmp)
            _, sealed = seal_one('content/robots/hands/wuji-hand-2-right', root / 'build')

            def run(name, old, stream=None):
                scene = open_scene(sealed, dest=root / name)
                files = list((root / name).rglob(controller.FILE))
                self.assertEqual(len(files), 1)
                if old:
                    files[0].unlink()
                config, _ = load_project(scene)
                e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=root / 'cache')
                self.addCleanup(e.close)
                stack = ControlStack.of(e)
                stack.record_stream()
                if stream is None:
                    points = stack.joints('robot')
                    stack.set_joint_target('robot', {n: float(.5 * (lo + hi)) for n, lo, hi in zip(
                        points.names, points.lower_limits, points.upper_limits)})
                else:
                    stack.replay_stream(stream)
                rows = []
                for _ in range(60):
                    e.step()
                    rows.append(e.state_0.joint_q.numpy().copy())
                return np.array(rows), stack.stop_stream()
            old, stream = run('old', True)
            self.assertGreater(np.abs(old[-1] - old[0]).max(), .3)
            for name, without in (('old-again', True), ('new', False)):
                np.testing.assert_array_equal(run(name, without, stream)[0], old)


if __name__ == '__main__':
    unittest.main()

"""Export and check one committed scene in a CPU worker."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

from filelock import FileLock

from ars.base.process.stability import StabilityWatch, coupled_scene
from ars.base.process.watched import worker_group
from ars.base.project.scene_repo import SceneRepo
from ars.base.records.artifacts import artifact_home, checked_root
from ars.agent_workflows_verified.rubric.loader import RUBRIC_DIR


def _export(scene, cache):
    from dataclasses import replace
    from ars.base.contracts.scene.solver import SolverOptions
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.world.physics.probes.stability import export_rigid
    config = load_project(scene)[0]
    config = replace(config, solver_options=replace(config.solver_options or SolverOptions(), sleep=False))
    ex = compile_scene(config, device='cpu', use_cuda_graph=False, cache=cache, warmup=False)
    try:
        return export_rigid(ex, config)
    finally:
        ex.close()


def _cache(watch):
    root = checked_root(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache')
    key = hashlib.sha256(os.fsencode(watch.directory)).hexdigest()
    directory = root / StabilityWatch.version / key
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def run(scene, tree, generation, scratch=None):
    if scratch:
        return _check(scene, tree, scratch, generation)
    watch = StabilityWatch.for_repo(SceneRepo.open(scene))
    record = watch.record(tree)
    with FileLock(str(record) + '.supervisor'):
        for _ in range(2):
            if record.exists() or watch.generation.read_text() != generation:
                return
            with tempfile.TemporaryDirectory(dir=_cache(watch)) as work, worker_group(
                    [sys.executable, '-m', 'ars', 'stability-watch', scene, tree, generation, work]) as proc:
                while watch.generation.read_text() == generation:
                    try:
                        code = proc.wait(timeout=.05)
                    except subprocess.TimeoutExpired:
                        continue
                    if not code:
                        return
                    print(f'Native stability worker exited {code}', flush=True)
                    break
                else:
                    return
        with watch.lock:
            if watch.generation.read_text() == generation:
                watch.defer(tree)


def _check(scene, tree, scratch, generation):
    repo = SceneRepo.open(scene)
    watch = StabilityWatch.for_repo(repo)
    record = watch.record(tree)
    cancelled = lambda: watch.generation.read_text() != generation
    with FileLock(str(record) + '.lock'):
        if cancelled() or record.exists():
            return
        started = monotonic()
        commit = repo.head()
        if repo.tree(commit) != tree:
            return
        thresholds = json.loads((RUBRIC_DIR / 'thresholds.json').read_text())
        raw = repo.scene(commit)
        if coupled_scene(raw):
            identity, hit = tree, False
            result = dict(failure=None, coupled=True)
        else:
            result, identity, hit = _rigid(repo, commit, raw, Path(scratch), _cache(watch), thresholds, cancelled)
            if result is None:
                return
        with watch.lock:
            if not cancelled() and repo.tree() == tree:
                temp = record.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(result, tree=tree, physical_identity=identity, model_reused=hit, total_wall=monotonic()-started)))
                os.replace(temp, record)


def _rigid(repo, commit, raw, folder, directory, thresholds, cancelled):
    from ars.base.project.bundle import canonical, evidence_identity, sha
    from ars.world.physics.probes import stability_cache
    from ars.world.robots.manager import RobotManager
    from ars.world.physics.probes.stability import simulate
    source = folder / 'source'
    topology, poses = stability_cache.split_poses(raw)
    files = repo.git('ls-tree', commit)
    files = [line for line in files.splitlines() if line.split('\t', 1)[1] != repo.scene_name]
    key = sha(canonical([files, topology]))
    index = directory / ('topology-' + key)
    if index.exists():
        closure = index.read_text()
    else:
        closure = evidence_identity(repo, commit, folder, robot_manager=RobotManager, prepared=source,
                                    scene_transform=lambda s: stability_cache.split_poses(s)[0])
    compiled = directory / ('model-' + closure)
    with FileLock(str(compiled) + '.lock'):
        hit = compiled.exists()
        if not hit:
            cache = Path(os.getenv('ARS_CACHE_ROOT') or directory/'cache')
            model, data, labels, info = _export(source/repo.scene_name, cache)
            stability_cache.save(folder/'model', model, data, labels, info, poses)
            (folder/'model').rename(compiled)
        if not index.exists():
            temp = folder/'topology'
            temp.write_text(closure)
            os.replace(temp, index)
    identity = sha(canonical([closure, poses]))
    cached = directory / ('physics-' + identity + '.json')
    if cached.exists():
        result = json.loads(cached.read_text())
    else:
        if cancelled():
            return None, identity, hit
        if hit:
            model, data, labels, info = stability_cache.load(compiled, poses)
        if missing := info.pop('unrepresented'):  # judged in ARS at seal (seal_start's coupled route)
            return dict(failure=None, coupled=True, unrepresented=missing), identity, hit
        result = simulate(model, data, labels, thresholds['PHY-02'], thresholds['PHY-01']['penetration_max_m'],
                          horizon=thresholds['PHY-02']['rest_s'], budget=thresholds['ARS-03']['wall_s'],
                          cancelled=cancelled, poses=poses, **info)
        if result is None:
            return None, identity, hit
        if result.get('incomplete'):  # says how loaded the machine was, not how the scene rests
            return result, identity, hit
        temp = folder/'result'
        temp.write_text(json.dumps(result))
        os.replace(temp, cached)
    return result, identity, hit


def sealed_coupled(scene, commit):
    from types import SimpleNamespace
    from ars.agent_workflows_verified.checks.ars import coupled_rest
    from ars.app.runtime.media.run import run as rollout
    from ars.base.records.artifacts import RunContext
    import logging
    raw = json.loads(scene.read_text())
    if coupled_scene(raw):
        from ars.front.cli.settle_start import bake
        result = bake(scene, [], commit)
        return dict(reason=result.get('reason'), measure={**result.get('measure', {}),
                    'initial_checkpoint': json.loads(scene.read_bytes()).get('initial_checkpoint')})
    limits = json.loads((RUBRIC_DIR / 'thresholds.json').read_text())
    device = 'cuda:0' if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1', None) else 'cpu'
    steps = limits['ARS-03']['fba_steps'][device] if raw.get('fba') else limits['ARS-03']['steps']

    def attempt(device, steps):
        context = RunContext.create(task_id='seal-rest', candidate_commit=commit)
        try:
            rollout(scene, context, device=device, steps=steps, use_cuda_graph=False)
        except Exception as error:
            logging.getLogger(__name__).warning('Seal rest rollout: %s', error)
            return False, None, '', str(error), None
        return True, {'artifact_path': context.path}, '', '', None

    ok, parsed, _, error, _ = attempt(device, steps)
    runs = {f'run{steps}:{device}': dict(ok=ok, artifact=(parsed or {}).get('artifact_path'), error=error)}
    from ars.world.physics.probes.settled_pose import settled_pose
    from ars.world.physics.core.particles.seeding import liquid_spacings
    return coupled_rest(SimpleNamespace(scene=raw, thresholds=limits), runs, {device: steps}, attempt, settled_pose,
                        liquids=liquid_spacings(raw.get('particles', [])))

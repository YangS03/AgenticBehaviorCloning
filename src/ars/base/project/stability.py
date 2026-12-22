"""Baked rigid starts for versioned scene loads and seal."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ars.base.project.scene_repo import SceneRepo


def apply_settled(scene, poses):
    for collection in ('objects', 'bodies'):
        for item in scene.get(collection, ()):
            if item['name'] in poses:
                item.update(poses[item['name']])


def loaded_start(path):
    """A previously settled clean revision can start directly from its baked roots."""
    from ars.base.process.stability import StabilityWatch
    path = Path(path)
    dotgit = path.parent/'.git'
    if path.name != 'scene.json' or not (dotgit.is_file() or (dotgit/'checks'/StabilityWatch.version/'current').is_file()):
        return {}
    repo = SceneRepo.open(path)
    record = repo.git_dir/'checks'/StabilityWatch.version/f'{repo.tree()}.json'
    if record.exists():
        frozen = repo.git_dir/'sealed-tree'
        if frozen.is_file() and frozen.read_text() == repo.tree():
            return {}
        if not repo.dirty():
            return json.loads(record.read_text())
    return {}


def rest_record(repo, commit, work):
    """The rest check of `commit` over the fixed horizon; the reader decides what its verdict means."""
    from ars.base.process.stability import StabilityWatch
    if commit != repo.head():
        repo = SceneRepo.open(repo.materialise(commit, work / 'stability-revisions'))
    result = StabilityWatch.for_repo(repo).wait()
    if result['tree'] != repo.tree(commit):
        raise ValueError('The scene changed during the stability check.')
    return result


def _valid(row):
    from ars.base.process.stability import rest_answer
    rest = rest_answer(row)
    if rest['verdict'] == 'invalid':
        raise ValueError(f"The scene's physics diverges at rest: {rest['reason']}")
    return rest


def seal_start(repo, commit, work, path, data):
    """Write the settled start into the sealed `data`: (changed, rest answer). A rest finding or an incomplete check is
    part of the answer and never stops the seal; physics that diverged raises."""
    from ars.base.process.stability import StabilityWatch
    status = rest_record(repo, commit, work)
    rest = _valid(status)
    if status.get('initial_checkpoint') and not data.get('initial_checkpoint'):
        from ars.base.records.checkpoint.packaged import copy_settled_store
        data['initial_checkpoint'] = copy_settled_store(status['initial_checkpoint'], path.parent)
        return True, rest
    if status.get('coupled'):
        from ars.base.project.bundle import _source_repositories
        copy, result = work/'coupled-rest', work/'coupled-rest.json'
        shutil.copytree(path.parent, copy, ignore=shutil.ignore_patterns('.git'))
        _source_repositories(copy, data)  # a robot of an upstream checkout loads only from a Git repository
        log = StabilityWatch.for_repo(repo).directory/(status['tree'] + '.log')
        with log.open('ab') as stream:
            cmd = [sys.executable, '-m', 'ars', 'stability-coupled', str(copy/path.name), commit, str(result)]
            for _ in range(2):
                if not subprocess.run(cmd, stdout=stream, stderr=stream).returncode:
                    row = json.loads(result.read_bytes())
                    rest = _valid(row)
                    status['settled'] = (row.get('measure') or {}).get('settled', {})
                    reference = (row.get('measure') or {}).get('initial_checkpoint')
                    if rest['verdict'] == 'pass' and reference:
                        store = Path(*Path(reference).parts[:2])
                        shutil.copytree(copy/store, path.parent/store, dirs_exist_ok=True)
                        data['initial_checkpoint'] = reference
                        return True, rest
                    break
        if rest['verdict'] == 'incomplete':  # the log goes with a temporary repository: quote its last line
            rest['reason'] += ': ' + next(iter(log.read_text(errors='replace').strip().splitlines()[::-1]), f'see {log}')
    poses = status.get('settled')
    if poses:
        apply_settled(data, poses)
    return bool(poses), rest


def apply_recorded_start(data, recorded, directory):
    """Freeze the roots the trial worker loaded, including any rest correction in effect at launch."""
    for collection in ('objects', 'bodies'):
        roots = {item['name']: item for item in recorded.get(collection, ())}
        for item in data.get(collection, ()):
            for field in ('position', 'quaternion'):
                if field in roots[item['name']]:
                    item[field] = roots[item['name']][field]
                else:
                    item.pop(field, None)
    data.pop('initial_checkpoint', None)
    if recorded.get('initial_checkpoint'):
        from ars.base.records.checkpoint.packaged import copy_settled_store
        from ars.base.records.checkpoint.store import read_scene_checkpoint
        import hashlib
        source = Path(recorded['initial_checkpoint'])
        read_scene_checkpoint(source)
        with source.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        data['initial_checkpoint'] = copy_settled_store({'path': source, 'sha256': digest}, directory)

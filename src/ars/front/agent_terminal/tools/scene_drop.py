"""Move or drop selected scene items through the versioned scene writer."""
import json
from pathlib import Path
import shutil
import tempfile

from ars.base.contracts.scene.repo import resolve_reference, scene_references
from ..session.common import ToolError, normalized, rounded


async def move(self, name, position=None, quaternion=None):
    if position is None and quaternion is None:
        raise ToolError('give position and/or quaternion')
    pose = {}
    if position is not None:
        pose['position'] = [float(v) for v in position]
    if quaternion is not None:
        pose['quaternion'] = normalized([float(v) for v in quaternion])

    async def prepare(repo):
        _, item = self._object(repo, name)
        return {k: item.get(k) for k in pose}

    def apply(repo, context):
        scene, item = self._object(repo, name)
        item.update(pose)
        self._write_scene(repo, scene)

    detail = json.dumps({k: rounded(v, 4) for k, v in pose.items()}, ensure_ascii=False)
    return await self._scene_write('ars_scene_move_object', f'Move object {name} → {rounded(pose.get("position", []), 3)}', detail,
                                   prepare, apply, f'ars: move object {name}', checked='object exists')


async def drop(self, names, release_height=None):
    label = ', '.join(names)
    with tempfile.TemporaryDirectory() as directory:
        outcome = {}

        async def prepare(repo):
            commit = repo.head()
            path = repo.materialise_tree(repo.tree(commit), Path(directory)/'scene')
            raw = json.loads(path.read_bytes())
            from ars.base.project.stability import loaded_start
            from ars.base.records.checkpoint.packaged import copy_settled_store
            if not raw.get('initial_checkpoint') and (saved := loaded_start(repo.scene_json).get('initial_checkpoint')):
                raw['initial_checkpoint'] = copy_settled_store(saved, path.parent)
            authored = {}
            for where, value, kind, owner in scene_references(raw):
                if kind in ('pack', 'source_root'):
                    field = kind
                elif 'root' in owner and 'path' in owner:
                    field = 'root'
                else:
                    continue
                authored[where] = field, owner[field]
                owner[field] = str(resolve_reference(repo.root, owner[field]))
            path.write_text(json.dumps(raw))
            options = dict(release_height=release_height, device=str(self.bridge.startup.device))
            result, _ = await self._ars('settle-start', path, commit, json.dumps(names), json.dumps(options))
            outcome.update(result)
            return path, result, authored

        def apply(repo, context):
            path, result, authored = context
            if not result['stable']:
                return
            raw = json.loads(path.read_bytes())
            for where, _, _, owner in scene_references(raw):
                if where in authored:
                    field, original = authored[where]
                    owner[field] = original
            if raw != repo.scene():
                if ref := raw.get('initial_checkpoint'):
                    folder = Path(ref).parent.parent
                    shutil.copytree(path.parent/folder, repo.root/folder, dirs_exist_ok=True)
                self._write_scene(repo, raw)

        receipt = await self._scene_write('ars_scene_drop', 'Drop '+label, label, prepare, apply,
                                          'ars: settle '+label, unchanged_ok=True)
        return {**receipt, **outcome, 'positions': {
            name: [round(v, 5) for v in pos] for name, pos in outcome['positions'].items()}}

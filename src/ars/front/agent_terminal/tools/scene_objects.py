"""Plan object removals on a scene snapshot, then delete owned files at commit time."""
import json
from pathlib import Path
import shutil

from ..session.common import ToolError
from . import scene_behavior


def _owned_files(repo, scene, item):
    """Paths (repo-relative) only this object uses: its pack folder, model folder, sidecar, look file and Blender script."""
    pack = Path(item['pack']).parent.as_posix()
    try:
        entry = json.loads((repo.root / item['pack']).read_text(encoding='utf-8'))['entry']
        model = Path(entry).parts[0]
    except (OSError, ValueError, KeyError, IndexError):
        model = None
    others = [i for i in scene.get('objects', []) if i is not item]
    shared = {Path(i.get('pack', '')).parent.as_posix() for i in others}
    owned = [] if pack in shared else [pack]
    if model and item.get('source_root') in ('.', './', '') and not any(
            Path(i.get('pack', '')).parent.as_posix() == pack for i in others):
        owned.append(model)
    for relative in (f'evidence/{item["name"]}.json', f'evidence/look/{item["name"]}.json', f'evidence/blender/{item["name"]}.py'):
        if (repo.root / relative).is_file():
            owned.append(relative)
    return [p for p in owned if p not in ('', '.', 'packs', 'evidence') and (repo.root / p).exists()]


def plan_removals(repo, scene, names):
    owned = []
    for name in names:
        collection = 'bodies' if any(b.get('name') == name for b in scene.get('bodies', [])) else 'objects'
        items = scene.get(collection, [])
        item = next((i for i in items if i.get('name') == name), None)
        if item is None:
            raise ToolError(f'no scene object {name!r}; objects: {[i.get("name") for i in items]}', 'structure')
        files = _owned_files(repo, scene, item) if collection == 'objects' else []
        owned.extend(scene_behavior.check_removal(repo.root, scene.get('behavior'), files, name))
        items.remove(item)
    return owned


def delete_files(repo, owned):
    for relative in owned:
        path = repo.root / relative
        shutil.rmtree(path) if path.is_dir() else path.unlink()

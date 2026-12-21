"""expected_head on scene-repository writes (SceneTools._scene_write): a write built on a stale scene HEAD answers
CONFLICT and writes nothing, instead of last-writer-wins. Object writes depend on their own objects only."""
import json

from ..session.common import ToolError

HEAD_RULE = """- Every scene write accepts the optional top-level expected_head (the scene HEAD your edit builds on): when HEAD
  moved over what the write touches, it answers CONFLICT and writes nothing."""


def object_targets(tool, arguments):
    """The object names an object write changes (its expected_head check is per object), or None (whole repository)."""
    a = arguments or {}
    if tool == 'ars_scene_add_object':
        names = [a['name']] if a.get('name') else [r.get('name') for r in a.get('objects') or () if isinstance(r, dict)]
    elif tool in {'ars_scene_move_object', 'ars_scene_set_params'}:
        names = [a.get('name')]
    elif tool == 'ars_scene_remove_object':
        names = [a['name']] if a.get('name') else list(a.get('names') or ())
    elif tool == 'ars_scene_set_look' and 'looks' in a:
        names = [row.get('object') for row in a['looks'] if isinstance(row, dict)]
    elif tool == 'ars_scene_set_look' or (tool == 'ars_scene_write_evidence' and a.get('scope', 'object') == 'object'):
        names = [a.get('object')]
    else:
        return None
    return [n for n in names if isinstance(n, str) and n] or None


def _look_texture_targets(repo, expected, base, targets, arguments):
    """Actual texture paths a look write touches: uploaded destinations, referenced textures, and textures the object's
    look cited at `expected` or `base` (which this edit may prune)."""
    from ars.base.contracts.render.look import LOOK_DIR, norm_scene_rel, texture_paths
    from ars.base.project.scene_repo import SceneRepoError
    paths = set()
    args = arguments or {}
    if isinstance(args.get('files'), dict):
        for dest in args['files']:
            if norm := norm_scene_rel(dest):
                paths.add(norm)
    if isinstance(args.get('look'), dict):
        for rel in texture_paths(args['look']):
            if norm := norm_scene_rel(rel):
                paths.add(norm)
    for n in targets:
        look_file = f'{LOOK_DIR.as_posix()}/{n}.json'
        for rev in (expected, base):
            try:
                raw = json.loads(repo.show(rev, look_file))
            except (SceneRepoError, ValueError):
                continue
            for rel in texture_paths(raw):
                if norm := norm_scene_rel(rel):
                    paths.add(norm)
    return paths


def head_conflict(repo, expected, base, targets, *, tool=None, arguments=None):
    """What moved between `expected` (the caller's expected_head) and HEAD `base` that this write depends on, or
    None. Object writes (`targets`: their object names) depend on those objects' scene entries and files only, so
    a concurrent write to another object is no conflict; every other write depends on the whole repository."""
    from ars.base.project.scene_repo import SceneRepoError, scene_entities
    if expected == base:
        return None
    try:
        if repo.git('merge-base', '--is-ancestor', expected, base, check=False, quiet=True) != 0:
            return ['expected_head is not an ancestor of HEAD (unknown commit, or an undo rewound it)']
        changed = repo.git('diff', '--name-only', '--no-renames', expected, base).splitlines()
        if targets is None:
            return changed or None
        prefixes = tuple(p.casefold() for n in targets for p in (f'{n}/', f'packs/{n}/', f'evidence/look/tex/{n}/'))
        files = {f for n in targets for f in (f'evidence/{n}.json', f'evidence/look/{n}.json')}
        if tool == 'ars_scene_set_look':
            for row in (arguments or {}).get('looks', [arguments]):
                files |= _look_texture_targets(repo, expected, base, targets, row)
        files_fold = {f.casefold() for f in files}
        hits = [path for path in changed if path.casefold().startswith(prefixes) or path.casefold() in files_fold]
        if repo.scene_name in changed:
            before_scene, after_scene = repo.scene(expected), repo.scene(base)
            before, after = scene_entities(before_scene), scene_entities(after_scene)
            hits += [f'{repo.scene_name}#{n}' for n in targets if before.get(n) != after.get(n)]
            if 'ground' in targets and before_scene.get('implicit_ground', True) != after_scene.get('implicit_ground', True):
                hits.append(f'{repo.scene_name}#implicit_ground')
    except SceneRepoError as exc:
        return [f'expected_head: {exc}']
    return hits or None


def conflict(expected, base, changed):
    """The CONFLICT answer of a write whose expected_head is stale; `changed`: what moved (head_conflict)."""
    return ToolError(json.dumps(dict(status='CONFLICT', conflict=True, expected_head=expected, head=base,
                                     changed=changed[:20], note='another session changed what this write depends '
                                     'on; nothing was written. Re-read the scene, then retry with expected_head=head'),
                                ensure_ascii=False))

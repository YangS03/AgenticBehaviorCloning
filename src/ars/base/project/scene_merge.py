"""Semantic 3-way merge of scene repositories using `git read-tree -m -i --aggressive` into a temporary index.

Nothing touches the working tree or `.git/config`. Clean files stay at stage 0; unmerged entries (stages 1/2/3) are
resolved in Python:
- `scene.json`: 3-way merge per named entity in lists (`objects`, `robots`, `cameras`, etc.) and recursively per key in
  dicts (`lighting`, `camera_rig`, `solver`, etc.), preserving order (`mine` order, then new entries from `theirs`).
- `log.md`: positional append-only union of lines added on `theirs` relative to `base` (never conflicts).
- `evidence/*.json` and `evidence/look/*.json`: recursive dict 3-way merge, attributing conflicts to the entity name.
- All other conflicting paths (meshes, MJCF, textures, etc.): resolved via `resolve` (by exact path or entity name), or
  reported as structured conflicts.
- An entity named in `resolve` that both sides changed is taken whole from the chosen side: its scene.json entry and
  every file of it alone (`_entity_files`: pack and model directories, evidence, look, textures), never a union; the
  other side's edits of that entity are dropped.
"""
import copy
import difflib
from fnmatch import fnmatch
import json
import math
import os
from pathlib import Path
import posixpath
import tempfile

from ars.base.contracts.scene.repo import FRAMEWORK, resolve_reference, scene_references

_MISSING = object()
_ZERO_SHA = '0' * 40
_PARENT_ONLY_FILES = ('evidence/video.json', 'evidence/task-card.json', 'evidence/inventory.json')
_PARENT_ONLY_PREFIXES = ('evidence/final/',)
_SCENE_WIDE_EVIDENCE = ('video.json', 'task-card.json', 'inventory.json', 'exceptions.json')
_SCENE_WIDE_DIRS = ('behaviors', '.agent', '.recon', 'dependencies', 'sensors', 'evidence')


def _list_key(items):
    """Key field ('name' or 'id') when every element of a non-empty list is a dict carrying unique string keys, else None."""
    if not isinstance(items, list) or not items or not all(isinstance(x, dict) for x in items):
        return None
    for field in ('name', 'id'):
        keys = [x.get(field) for x in items]
        if all(isinstance(k, str) and k for k in keys) and len(set(keys)) == len(keys):
            return field
    return None


def _pick_resolution(resolve, *candidates):
    if not resolve:
        return None
    for key in candidates:
        if key and key in resolve:
            side = resolve[key]
            if side in ('mine', 'theirs'):
                return side
    return None


def _path_entity(path):
    """Best-effort entity name for a scene repository path, or None for shared/whole-scene files."""
    parts = Path(path).parts
    if not parts:
        return None
    if parts[0] == 'packs' and len(parts) >= 2:
        return parts[1]
    if parts[0] == 'evidence':
        if len(parts) == 2 and parts[1].endswith('.json') and parts[1] not in _SCENE_WIDE_EVIDENCE:
            return Path(parts[1]).stem
        if len(parts) == 3 and parts[1] == 'look' and parts[2].endswith('.json'):
            return Path(parts[2]).stem
        if len(parts) == 3 and parts[1] == 'blender' and parts[2].endswith('.py'):
            return Path(parts[2]).stem
        if len(parts) >= 4 and parts[1:3] == ('look', 'tex'):
            return parts[3]
        return None
    if len(parts) >= 2 and parts[0] not in _SCENE_WIDE_DIRS:
        return parts[0]
    return None


def _tree_blobs(repo, rev, env=None):
    """{path: (mode, sha)} of every file in commit `rev`."""
    out = {}
    for entry in repo.git('ls-tree', '-r', '-z', rev, env=env).split('\0'):
        if entry:
            meta, path = entry.split('\t', 1)
            mode, _kind, sha = meta.split(' ')
            out[path] = (mode, sha)
    return out


def _loads(text):
    try:
        return json.loads(text) if text is not None else None
    except ValueError:
        return None


def _entity_files(repo, names, shas, trees, scenes):
    """{name: paths} of the files in any of the three trees that belong to entity `name` alone: everything under its
    pack and model directories (read from scene.json and the pack manifests; a directory shared with or nested in
    another entity's is skipped), plus evidence/<name>.json, evidence/look/<name>.json, evidence/blender/<name>.py and
    evidence/look/tex/<name>/, minus textures another entity's look cites."""
    from ars.base.contracts.render.look import texture_paths
    from ars.base.project.scene_repo import scene_entities
    entries = [scene_entities(sc) if isinstance(sc, dict) else {} for sc in scenes]
    dirs = {}

    def add(name, path):
        path = posixpath.normpath(path)
        top = path.split('/')[0]
        if path not in ('.', 'packs') and top != '..' and not path.startswith('/') and top not in _SCENE_WIDE_DIRS:
            dirs.setdefault(name, set()).add(path)

    for name in set().union(*entries):
        add(name, f'packs/{name}')
        add(name, name)
    packs = [(sha, name, item['pack']) for sha, side in zip(shas, entries) for name, (_c, item) in side.items()
             if isinstance(item.get('pack'), str) and item.get('source_root') in ('.', './', '')]
    looks = [(sha, path) for sha, tree in zip(shas[1:], trees[1:]) for path in tree
             if path.startswith('evidence/look/') and path.count('/') == 2 and path.endswith('.json')]
    texts = repo.show_many([(sha, pack) for sha, _n, pack in packs] + looks)
    for (_sha, name, pack), text in zip(packs, texts):
        add(name, posixpath.dirname(pack))
        doc = _loads(text)
        entry = doc.get('entry') if isinstance(doc, dict) else None
        if isinstance(entry, str) and '/' in posixpath.normpath(entry):
            add(name, posixpath.normpath(entry).split('/')[0])
    cited = {}  # texture path -> entities whose look (mine or theirs) cites it
    for (_sha, path), text in zip(looks, texts[len(packs):]):
        for tex in texture_paths(_loads(text)):
            cited.setdefault(posixpath.normpath(tex), set()).add(Path(path).stem)

    def nested(a, b):
        return a == b or a.startswith(b + '/') or b.startswith(a + '/')

    all_paths = set().union(*trees)
    out = {}
    for name in names:
        others = [d for other, ds in dirs.items() if other != name for d in ds]
        own = [d for d in dirs.get(name, ()) if not any(nested(d, o) for o in others)]
        mine_only = {f'evidence/look/{name}.json', f'evidence/blender/{name}.py'}
        if f'{name}.json' not in _SCENE_WIDE_EVIDENCE:
            mine_only.add(f'evidence/{name}.json')
        out[name] = {p for p in all_paths
                     if (p in mine_only or p.startswith(f'evidence/look/tex/{name}/') or any(p.startswith(d + '/') for d in own))
                     and not cited.get(p, set()) - {name}}
    return out


def _whole_entity_sides(repo, resolve, shas, trees, scenes):
    """{entity: 'mine'|'theirs'} for resolved entities that both sides changed (scene.json entry or any of its files),
    with the files of each: such an entity is taken whole from the chosen side, never as a union of the two (T31:
    grey_sack=theirs kept the HEAD's Bag meshes and look material beside the line's canvas/braid ones)."""
    from ars.base.project.scene_repo import scene_entities
    names = [name for name, side in resolve.items() if side in ('mine', 'theirs')]
    files = _entity_files(repo, names, shas, trees, scenes)
    entries = [scene_entities(sc) if isinstance(sc, dict) else {} for sc in scenes]

    def touched(name, i):
        return (entries[0].get(name) != entries[i].get(name)
                or any(trees[0].get(p) != trees[i].get(p) for p in files[name]))

    whole = {name: resolve[name] for name in names if touched(name, 1) and touched(name, 2)}
    return whole, files


def _set_entity_entry(scene, name, source):
    """Make `scene`'s entry `name` equal to the one in `source` (removed when `source` has none), in place: the entry
    is taken out of every top-level list (it may have moved collections) and put back where `source` has it."""
    from ars.base.project.scene_repo import scene_entities
    want = scene_entities(source).get(name)
    index = None
    for key, items in scene.items():
        if isinstance(items, list):
            at = [i for i, x in enumerate(items) if isinstance(x, dict) and x.get('name') == name]
            if want is not None and key == want[0] and at:
                index = at[0]
            for i in reversed(at):
                del items[i]
    if want is not None:
        items = scene.setdefault(want[0], [])
        items.insert(len(items) if index is None else index, copy.deepcopy(want[1]))


def _merge_named_list(base_l, mine_l, theirs_l, key_field, prefix, resolve, conflicts):
    base_l = base_l if isinstance(base_l, list) else []
    mine_l = mine_l if isinstance(mine_l, list) else []
    theirs_l = theirs_l if isinstance(theirs_l, list) else []
    bmap = {x[key_field]: x for x in base_l}
    mmap = {x[key_field]: x for x in mine_l}
    tmap = {x[key_field]: x for x in theirs_l}
    # Deterministic order: mine's order, then entries newly added by theirs in theirs's order.
    order = [x[key_field] for x in mine_l]
    seen = set(order)
    for x in theirs_l:
        k = x[key_field]
        if k not in seen:
            order.append(k)
            seen.add(k)
    # Also consider entries in base deleted on mine and edited on theirs (not in mine_l, already in theirs_l above),
    # and entries in base deleted on theirs and edited on mine (already in mine_l above).
    out = []
    for k in order:
        b = bmap.get(k, _MISSING)
        m = mmap.get(k, _MISSING)
        t = tmap.get(k, _MISSING)
        if m == t:
            if m is not _MISSING:
                out.append(m)
            continue
        if m == b:
            if t is not _MISSING:
                out.append(t)
            continue
        if t == b:
            if m is not _MISSING:
                out.append(m)
            continue
        # Conflict: both sides changed k differently (edit_conflict or delete_vs_edit).
        path = f'{prefix}#{k}'
        choice = _pick_resolution(resolve, k, path)
        if choice == 'mine':
            if m is not _MISSING:
                out.append(m)
            continue
        if choice == 'theirs':
            if t is not _MISSING:
                out.append(t)
            continue
        kind = 'delete_vs_edit' if (m is _MISSING or t is _MISSING) else 'edit_conflict'
        conflicts.append(dict(entity=k, path=path, kind=kind,
                              base=None if b is _MISSING else b,
                              mine=None if m is _MISSING else m,
                              theirs=None if t is _MISSING else t))
        if m is not _MISSING:
            out.append(m)
    return out


def merge_json_dicts(base, mine, theirs, *, resolve=None, prefix='', entity_fallback=None):
    """Recursive 3-way merge of JSON objects with named-entity list merging. Returns (merged, conflicts)."""
    conflicts = []
    merged = _merge_dict(base if isinstance(base, dict) else {},
                         mine if isinstance(mine, dict) else {},
                         theirs if isinstance(theirs, dict) else {},
                         prefix=prefix, resolve=resolve or {}, conflicts=conflicts, entity_fallback=entity_fallback)
    return merged, conflicts


def _merge_dict(base, mine, theirs, *, prefix, resolve, conflicts, entity_fallback=None):
    order = list(mine.keys())
    seen = set(order)
    for k in theirs.keys():
        if k not in seen:
            order.append(k)
            seen.add(k)
    for k in base.keys():
        if k not in seen:
            order.append(k)
            seen.add(k)
    out = {}
    for k in order:
        b = base.get(k, _MISSING)
        m = mine.get(k, _MISSING)
        t = theirs.get(k, _MISSING)
        path = f'{prefix}.{k}' if prefix else k
        if m == t:
            if m is not _MISSING:
                out[k] = m
            continue
        if m == b:
            if t is not _MISSING:
                out[k] = t
            continue
        if t == b:
            if m is not _MISSING:
                out[k] = m
            continue
        # Both sides modified k differently.
        if isinstance(m, dict) and isinstance(t, dict) and (b is _MISSING or isinstance(b, dict)):
            out[k] = _merge_dict(b if isinstance(b, dict) else {}, m, t, prefix=path, resolve=resolve,
                                 conflicts=conflicts, entity_fallback=entity_fallback)
            continue
        if isinstance(m, list) and isinstance(t, list) and (b is _MISSING or isinstance(b, list)):
            key_field = _list_key(m) or _list_key(t) or (_list_key(b) if isinstance(b, list) else None)
            if key_field is not None:
                out[k] = _merge_named_list(b if isinstance(b, list) else [], m, t, key_field, path, resolve, conflicts)
                continue
        entity = entity_fallback or path
        choice = _pick_resolution(resolve, path, entity, k)
        if choice == 'mine':
            if m is not _MISSING:
                out[k] = m
            continue
        if choice == 'theirs':
            if t is not _MISSING:
                out[k] = t
            continue
        kind = 'delete_vs_edit' if (m is _MISSING or t is _MISSING) else 'edit_conflict'
        conflicts.append(dict(entity=entity, path=path, kind=kind,
                              base=None if b is _MISSING else b,
                              mine=None if m is _MISSING else m,
                              theirs=None if t is _MISSING else t))
        if m is not _MISSING:
            out[k] = m
    return out


def merge_scene_json(base, mine, theirs, resolve=None):
    """3-way semantic merge of two `scene.json` documents from `base`. Returns (merged_dict, conflicts)."""
    return merge_json_dicts(base, mine, theirs, resolve=resolve, prefix='')


def merge_log_md(base_bytes, mine_bytes, theirs_bytes):
    """3-way positional union append for `log.md`: keeps `mine` and appends lines added on `theirs` relative to `base`."""
    if mine_bytes == theirs_bytes:
        return mine_bytes
    if mine_bytes == base_bytes:
        return theirs_bytes
    if theirs_bytes == base_bytes:
        return mine_bytes
    b_lines = (base_bytes or b'').decode('utf-8', errors='replace').splitlines()
    m_lines = (mine_bytes or b'').decode('utf-8', errors='replace').splitlines()
    t_lines = (theirs_bytes or b'').decode('utf-8', errors='replace').splitlines()
    added = []
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, b_lines, t_lines, autojunk=False).get_opcodes():
        if tag in ('insert', 'replace'):
            added.extend(t_lines[j1:j2])
    if not added:
        return mine_bytes
    body = '\n'.join(m_lines)
    if body and not body.endswith('\n'):
        body += '\n'
    return (body + '\n'.join(added) + '\n').encode('utf-8')


def _parse_ls_files_u(raw):
    """Parse `git ls-files -u -z` output -> {path: {stage: (mode, sha)}}."""
    unmerged = {}
    for entry in raw.split('\0'):
        if not entry:
            continue
        meta, path = entry.split('\t', 1)
        mode, sha, stage = meta.split(' ')
        unmerged.setdefault(path, {})[int(stage)] = (mode, sha)
    return unmerged


def _hash_blob(repo, data, env):
    return repo.git('hash-object', '-w', '--stdin', stdin=data, binary=True, env=env).decode('ascii').strip()


def _cat_blob(repo, sha, env):
    return repo.git('cat-file', '-p', sha, binary=True, env=env)


def _replace_index_entry(repo, path, mode, sha, env):
    """Clear all stages (1/2/3) of `path` in GIT_INDEX_FILE and optionally write stage 0."""
    lines = [f'0 {_ZERO_SHA}\t{path}']
    if mode is not None and sha is not None:
        lines.append(f'{mode} {sha} 0\t{path}')
    repo.git('update-index', '--index-info', stdin='\n'.join(lines) + '\n', env=env)


def _in_scope_name(name, patterns):
    if not patterns:
        return True
    return any(fnmatch(name, pat) for pat in patterns)


def _entity_pos(entry):
    pos = entry.get('position') if isinstance(entry, dict) else None
    if isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, (int, float)) for v in pos):
        return [float(v) for v in pos]
    return None


def _in_region(pos, region):
    if pos is None or not region or len(region) != 6:
        return True
    x0, y0, z0, x1, y1, z1 = [float(v) for v in region]
    lo = (min(x0, x1), min(y0, y1), min(z0, z1))
    hi = (max(x0, x1), max(y0, y1), max(z0, z1))
    return all(lo[i] <= pos[i] <= hi[i] for i in range(3))


def outside_scope_edits(diff, candidate_scene, scope):
    """List edits outside the worker's advisory `scope` ({names?: [str], region?: [6]}), plus whole-scene/parent files."""
    if not scope:
        scope = {}
    patterns = list(scope.get('names') or ())
    region = scope.get('region')
    out = []
    seen = set()

    def add(kind, target, reason):
        key = (kind, target, reason)
        if key not in seen:
            seen.add(key)
            out.append(dict(kind=kind, target=target, reason=reason))

    from ars.base.project.scene_repo import scene_entities
    entities = scene_entities(candidate_scene) if isinstance(candidate_scene, dict) else {}
    touched_entities = set()
    for row in diff.get('added') or ():
        touched_entities.add(row['name'])
    for row in diff.get('removed') or ():
        touched_entities.add(row['name'])
    for row in diff.get('moved') or ():
        touched_entities.add(row['name'])
    for row in diff.get('changed') or ():
        touched_entities.add(row['name'])
    for row in diff.get('params') or ():
        touched_entities.add(row['entity'])

    for name in sorted(touched_entities):
        if patterns and not _in_scope_name(name, patterns):
            add('entity', name, 'outside scope.names')
        if region and name in entities:
            pos = _entity_pos(entities[name][1])
            if pos is not None and not _in_region(pos, region):
                add('entity', name, f'position {pos} outside scope.region')

    for frow in diff.get('files') or ():
        path = frow['path']
        if path in _PARENT_ONLY_FILES or any(path.startswith(p) for p in _PARENT_ONLY_PREFIXES):
            add('file', path, 'parent-owned file')
            continue
        ent = _path_entity(path)
        if ent and patterns and not _in_scope_name(ent, patterns):
            add('file', path, f'entity {ent} outside scope.names')
    return out


def compute_neighbours_changed(repo, base_rev, mine_rev, diff, candidate_scene, radius_m=0.5):
    """Objects changed on `mine` since `base_rev` that lie within `radius_m` of any object changed by the line."""
    if base_rev == mine_rev:
        return []
    from ars.base.project.scene_repo import scene_entities
    mine_diff = repo.diff(base_rev, mine_rev)
    mine_touched = ({r['name'] for r in mine_diff.get('added') or ()}
                    | {r['name'] for r in mine_diff.get('moved') or ()}
                    | {r['name'] for r in mine_diff.get('changed') or ()}
                    | {r['entity'] for r in mine_diff.get('params') or ()})
    line_touched = ({r['name'] for r in diff.get('added') or ()}
                    | {r['name'] for r in diff.get('moved') or ()}
                    | {r['name'] for r in diff.get('changed') or ()}
                    | {r['entity'] for r in diff.get('params') or ()})
    if not mine_touched or not line_touched:
        return []
    entities = scene_entities(candidate_scene) if isinstance(candidate_scene, dict) else {}
    out = []
    for m_name in sorted(mine_touched - line_touched):
        m_pos = _entity_pos(entities[m_name][1]) if m_name in entities else None
        if m_pos is None:
            continue
        near = []
        for l_name in sorted(line_touched):
            l_pos = _entity_pos(entities[l_name][1]) if l_name in entities else None
            if l_pos is None:
                continue
            dist = math.dist(m_pos, l_pos)
            if dist <= radius_m:
                near.append(dict(entity=l_name, distance_m=round(dist, 4)))
        if near:
            out.append(dict(neighbour=m_name, near=near))
    return out


def diff_trees(repo, from_rev, to_tree_or_rev, candidate_scene=None):
    """Structured diff between `from_rev` (commit) and `to_tree_or_rev` (commit or tree SHA), matching SceneRepo.diff."""
    from ars.base.project.scene_repo import POSE_KEYS, SceneRepoError, scene_entities
    try:
        before = scene_entities(repo.scene(from_rev))
    except (SceneRepoError, ValueError):
        before = {}
    if candidate_scene is None:
        candidate_scene = json.loads(repo.show(to_tree_or_rev, repo.scene_name))
    after = scene_entities(candidate_scene)
    result = dict(schema='ars.scene-diff.v1', **{'from': from_rev, 'to': to_tree_or_rev},
                  added=[], removed=[], moved=[], changed=[], params=[])
    for name in sorted(after.keys() - before.keys()):
        result['added'].append(dict(name=name, collection=after[name][0],
                                    **{k: after[name][1].get(k) for k in POSE_KEYS if k in after[name][1]}))
    for name in sorted(before.keys() - after.keys()):
        result['removed'].append(dict(name=name, collection=before[name][0]))
    for name in sorted(before.keys() & after.keys()):
        old, new = before[name][1], after[name][1]
        if old == new:
            continue
        rest = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
        if rest <= set(POSE_KEYS):
            result['moved'].append(dict(name=name, before={k: old.get(k) for k in POSE_KEYS},
                                        after={k: new.get(k) for k in POSE_KEYS}))
        else:
            result['changed'].append(dict(name=name, fields=sorted(rest)))
    result['params'] = repo.entity_params(from_rev, to_tree_or_rev, before, after)
    files = repo.git('diff-tree', '-r', '--name-status', '--no-renames', from_rev, to_tree_or_rev)
    result['files'] = [dict(status=line.split('\t')[0], path=line.split('\t')[-1])
                       for line in files.splitlines() if line.strip()]
    return result


def preview_summary(preview, physical_ok=True):
    """One line of counts for a merge preview (the full lists stay in the preview)."""
    diff = preview.get('diff') or {}
    parts = [f"{len(diff[k])} {k}" for k in ('added', 'removed', 'moved', 'changed') if diff.get(k)]
    parts += [f"{len(preview[k])} {k.replace('_', ' ')}" for k in ('outside_scope', 'neighbours_changed') if preview.get(k)]
    parts.append('physical preview ' + ('ok' if physical_ok else 'NOT ok (see physical)'))
    return ', '.join(parts) + '; no conflicts'


def merge_trees(repo, mine_rev, theirs_rev, *, resolve=None, scope=None, base=None):
    """3-way merge of `mine_rev` and `theirs_rev` in a temporary Git index (no working-tree changes). `base` replaces
    their merge base: after a merge was reverted the line is already an ancestor of HEAD, and the base from before
    that merge applies the line again (session/delegate.py `reapply_base`).

    Returns {base, mine, theirs, tree, diff, conflicts, outside_scope, neighbours_changed, errors, nothing_to_merge,
    whole_resolved ({entity: side} taken whole from one side), request ({resolve, scope, base} as given: what
    SceneRepo.merge_commit compares before it reuses a preview)}.
    """
    request = dict(resolve=dict(resolve or {}), scope=scope, base=base)
    mine_sha = repo.git('rev-parse', '--verify', f'{mine_rev}^{{commit}}')
    theirs_sha = repo.git('rev-parse', '--verify', f'{theirs_rev}^{{commit}}')
    base_sha = (repo.git('rev-parse', '--verify', f'{base}^{{commit}}') if base is not None
                else repo.git('merge-base', mine_sha, theirs_sha))
    resolve = dict(resolve or {})
    conflicts = []
    errors = []

    with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP') or None) as td:
        index_path = Path(td) / 'merge.index'
        ienv = {**os.environ, 'GIT_INDEX_FILE': str(index_path)}
        repo.git('read-tree', '-m', '-i', '--aggressive', base_sha, mine_sha, theirs_sha, env=ienv)
        raw_u = repo.git('ls-files', '-u', '-z', env=ienv)
        unmerged = _parse_ls_files_u(raw_u)

        whole, scene_blobs = {}, {}  # scene.json blob sha -> parsed document
        if resolve:
            shas = (base_sha, mine_sha, theirs_sha)
            trees = tuple(_tree_blobs(repo, sha, ienv) for sha in shas)
            texts = repo.show_many([(sha, repo.scene_name) for sha in shas])
            docs = [_loads(text) for text in texts]
            scenes = [doc if isinstance(doc, dict) else {} for doc in docs]
            scene_blobs = {t[repo.scene_name][1]: doc for t, doc in zip(trees, docs)
                           if repo.scene_name in t and isinstance(doc, dict)}
            whole, files = _whole_entity_sides(repo, resolve, shas, trees, scenes)
            removals, additions = [], []
            for name, side in whole.items():
                for path in sorted(files[name]):
                    pick = trees[1 if side == 'mine' else 2].get(path)
                    removals.append(f'0 {_ZERO_SHA}\t{path}')
                    if pick:
                        additions.append(f'{pick[0]} {pick[1]} 0\t{path}')
                    unmerged.pop(path, None)
            if removals:  # one update-index for all of them; every removal first (a file may become a directory)
                repo.git('update-index', '--index-info', stdin='\n'.join(removals + additions) + '\n', env=ienv)

        def scene_stage(stages, n):
            if n not in stages:
                return {}
            sha = stages[n][1]
            if sha in scene_blobs:
                return copy.deepcopy(scene_blobs[sha])
            return json.loads(_cat_blob(repo, sha, ienv).decode('utf-8'))

        for path, stages in sorted(unmerged.items()):
            mode_default = (stages.get(2) or stages.get(3) or stages.get(1))[0]
            if path == repo.scene_name:
                b_obj, m_obj, t_obj = (scene_stage(stages, n) for n in (1, 2, 3))
                merged_scene, json_conflicts = merge_scene_json(b_obj, m_obj, t_obj, resolve=resolve)
                conflicts.extend(json_conflicts)
                data = (json.dumps(merged_scene, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
                blob = _hash_blob(repo, data, ienv)
                _replace_index_entry(repo, path, mode_default, blob, ienv)
                continue

            if path == 'log.md':
                b_bytes = _cat_blob(repo, stages[1][1], ienv) if 1 in stages else b''
                m_bytes = _cat_blob(repo, stages[2][1], ienv) if 2 in stages else b''
                t_bytes = _cat_blob(repo, stages[3][1], ienv) if 3 in stages else b''
                merged_log = merge_log_md(b_bytes, m_bytes, t_bytes)
                blob = _hash_blob(repo, merged_log, ienv)
                _replace_index_entry(repo, path, mode_default, blob, ienv)
                continue

            entity = _path_entity(path)
            if path.startswith('evidence/') and path.endswith('.json') and 2 in stages and 3 in stages:
                try:
                    b_obj = json.loads(_cat_blob(repo, stages[1][1], ienv).decode('utf-8')) if 1 in stages else {}
                    m_obj = json.loads(_cat_blob(repo, stages[2][1], ienv).decode('utf-8'))
                    t_obj = json.loads(_cat_blob(repo, stages[3][1], ienv).decode('utf-8'))
                    if isinstance(m_obj, dict) and isinstance(t_obj, dict):
                        merged_ev, ev_conflicts = merge_json_dicts(b_obj, m_obj, t_obj, resolve=resolve,
                                                                   prefix=path, entity_fallback=entity)
                        conflicts.extend(ev_conflicts)
                        data = (json.dumps(merged_ev, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
                        blob = _hash_blob(repo, data, ienv)
                        _replace_index_entry(repo, path, mode_default, blob, ienv)
                        continue
                except ValueError:
                    pass

            choice = _pick_resolution(resolve, path, entity)
            if choice == 'mine':
                if 2 in stages:
                    _replace_index_entry(repo, path, stages[2][0], stages[2][1], ienv)
                else:
                    _replace_index_entry(repo, path, None, None, ienv)
                continue
            if choice == 'theirs':
                if 3 in stages:
                    _replace_index_entry(repo, path, stages[3][0], stages[3][1], ienv)
                else:
                    _replace_index_entry(repo, path, None, None, ienv)
                continue

            kind = 'delete_vs_edit' if (2 not in stages or 3 not in stages) else 'file_conflict'
            conflicts.append(dict(entity=entity or path, path=path, kind=kind,
                                  mine=stages[2][1][:12] if 2 in stages else None,
                                  theirs=stages[3][1][:12] if 3 in stages else None))
            # Keep mine (or theirs if mine deleted) in tentative preview tree; accept refuses while conflicts exist.
            keep = stages.get(2) or stages.get(3)
            if keep:
                _replace_index_entry(repo, path, keep[0], keep[1], ienv)
            else:
                _replace_index_entry(repo, path, None, None, ienv)

        if whole:  # the scene.json entries of whole-taken entities come from the same side as their files
            mode, sha = repo.git('ls-files', '-s', repo.scene_name, env=ienv).split()[:2]
            raw = _cat_blob(repo, sha, ienv)
            before = json.loads(raw.decode('utf-8'))
            merged_scene = copy.deepcopy(before)
            for name, side in whole.items():
                _set_entity_entry(merged_scene, name, scenes[1 if side == 'mine' else 2])
            if merged_scene != before:
                data = (json.dumps(merged_scene, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
                _replace_index_entry(repo, repo.scene_name, mode, _hash_blob(repo, data, ienv), ienv)

        tree_sha = repo.git('write-tree', env=ienv)

    candidate_scene = json.loads(repo.show(tree_sha, repo.scene_name))
    diff = diff_trees(repo, mine_sha, tree_sha, candidate_scene=candidate_scene)
    out_of_scope = outside_scope_edits(diff, candidate_scene, scope)
    neighbours = compute_neighbours_changed(repo, base_sha, mine_sha, diff, candidate_scene)

    # Validate candidate references directly against the candidate tree with exact paths (non-mutating).
    errors.extend(_tree_reference_errors(repo, tree_sha, candidate_scene))
    changed_paths = [f['path'] for f in diff['files'] if f['status'] != 'D']
    for p in changed_paths:
        if p.startswith('.agent/') or p == '.agent':
            errors.append(f'refused .agent/ path in merge: {p}')

    mine_tree = repo.git('rev-parse', f'{mine_sha}^{{tree}}')
    is_ancestor = base is None and repo.git('merge-base', '--is-ancestor', theirs_sha, mine_sha, check=False, quiet=True) == 0
    nothing_to_merge = bool(is_ancestor or (not conflicts and tree_sha == mine_tree))

    return dict(base=base_sha, mine=mine_sha, theirs=theirs_sha, tree=tree_sha, diff=diff, conflicts=conflicts,
                outside_scope=out_of_scope, neighbours_changed=neighbours, errors=errors,
                nothing_to_merge=nothing_to_merge, whole_resolved=whole, request=request)


def _tree_reference_errors(repo, tree_sha, candidate_scene):
    """Validate `candidate_scene` references against `tree_sha` using exact normalized repo-relative paths."""
    root = repo.root.resolve()
    raw = repo.git('ls-tree', '-r', '--name-only', '-z', tree_sha)
    tree_files = {p for p in raw.split('\0') if p}
    tree_dirs = {'.'}
    for rel in tree_files:
        parts = rel.split('/')
        for i in range(1, len(parts)):
            tree_dirs.add('/'.join(parts[:i]))

    errors = []
    for where, value, kind, _owner in scene_references(candidate_scene):
        parts = Path(value).parts
        if parts and parts[0] == FRAMEWORK:
            try:
                path = resolve_reference(root, value)
            except ValueError as exc:
                errors.append(f'{where} {exc}')
                continue
            if not path.exists():
                errors.append(f'{where} {value!r} does not exist')
            continue
        try:
            path = resolve_reference(root, value)
        except ValueError as exc:
            errors.append(f'{where} {exc}')
            continue
        if path.is_relative_to(root):
            rel = path.relative_to(root).as_posix()
            if rel == '.agent' or rel.startswith('.agent/'):
                errors.append(f'{where} {value!r} is inside .agent/ (git-ignored)')
                continue
            if kind == 'source_root':
                if rel not in tree_dirs and rel not in tree_files:
                    errors.append(f'{where} {value!r} does not exist')
            else:
                if rel not in tree_files and rel not in tree_dirs:
                    errors.append(f'{where} {value!r} does not exist')
        else:
            if not path.exists():
                errors.append(f'{where} {value!r} does not exist')

    # Check behavior script path against candidate tree.
    bval = candidate_scene.get('behavior')
    base_dir, b_where, b_obj = root, 'behavior.script.path', None
    if isinstance(bval, str):
        try:
            bpath = resolve_reference(root, bval)
        except ValueError:
            bpath = None
        if bpath is not None and bpath.is_relative_to(root):
            brel = bpath.relative_to(root).as_posix()
            if brel in tree_files:
                try:
                    b_obj = json.loads(repo.show(tree_sha, brel))
                    base_dir, b_where = bpath.parent, f'{bval}: script.path'
                except Exception:
                    b_obj = None
    elif isinstance(bval, dict):
        b_obj = bval
    script = b_obj.get('script') if isinstance(b_obj, dict) else None
    if isinstance(script, dict) and isinstance(script.get('path'), str) and script['path']:
        sval = script['path']
        try:
            spath = resolve_reference(base_dir, sval)
        except ValueError as exc:
            errors.append(f'{b_where} {exc}')
        else:
            if not spath.is_relative_to(root):
                errors.append(f'{b_where} {sval!r} is outside the scene repository {root}')
            else:
                srel = spath.relative_to(root).as_posix()
                if srel == '.agent' or srel.startswith('.agent/'):
                    errors.append(f'{b_where} {sval!r} is inside .agent/ (git-ignored)')
                elif srel not in tree_files:
                    errors.append(f'{b_where} {sval!r} does not exist')
    return errors

"""Per-object render looks for ars_scene_set_look: validate scene-recon.look.v2 via normalize_look, copy texture files
into evidence/look/tex/<object>/, remove unreferenced render-only look textures on update or null removal, and refuse
look payloads in ars_scene_write_evidence."""
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile

from ars.base.contracts.render.appearance import TEXTURE_SLOTS
from ars.base.contracts.render.look import (
    LOOK_DIR, LOOK_SCHEMA, TEXTURE_SUFFIXES, look_texture_paths, model_asset_paths, normalize_look, render_only_paths,
    scene_path,
)
from ars.base.contracts.validate import identifier
from ars.base.project.scene_repo import is_link_or_reparse

from ..session.common import CALL_ACCESS, ToolError, obj

LOOK_TEX_DIR = f"{LOOK_DIR.as_posix()}/tex/"
LOOK_FIELDS = {"object": {"type": "string"}, "look": {"type": ["object", "null"]},
               "files": {"type": "object", "additionalProperties": {"type": "string"}}}
TOOL_SPEC = (
    "write",
    "Set or remove one object's (or 'ground' when implicit_ground is true) render look (evidence/look/<object>.json, "
    "render-only, scene-recon.look.v2) and copy textures into evidence/look/tex/<object>/. null removes the look file. Pass looks for an atomic batch.",
    obj({**LOOK_FIELDS, "looks": {"type": "array", "minItems": 1,
                                  "items": obj(LOOK_FIELDS, ("object", "look"))}}),
)


def tool_tag(write_fields):
    return ("scene-edit", {**write_fields, "object": "meta", "look": "structure", "files": "meta",
                           "shared_textures": "structure", "model_textures": "structure"})


def _tree_render_only(repo, rev, scene):
    raw_names = repo.git("ls-tree", "-r", "--name-only", "-z", rev, binary=True).decode("utf-8", errors="surrogateescape")
    names = {n for n in raw_names.split("\0") if n}
    cache = {}

    def read(name):
        if name not in cache:
            cache[name] = repo.git("show", f"{rev}:{name}", binary=True)
        return cache[name]

    return names, render_only_paths(names, read, scene=scene)


def render_only(repo, base, commit, changed):
    """Whether every worker-read file changed from `base` to `commit` feeds only renderers (shared `render_only_paths`
    rule with `bundle.evidence_identity`): scene.json differing only in RENDER_FIELDS, look files, textures referenced
    only by look files (not by any MJCF/URDF model), and the lighting environment map."""
    from ars.base.contracts.scene.config import RENDER_FIELDS
    from ars.base.contracts.scene.repo import worker_unread
    from ars.base.project.scene_repo import SceneRepoError
    rest = [name for name in changed if not worker_unread(name)]
    if not rest:
        return False
    scenes, raw_scenes = [], []
    for revision in (base, commit):
        try:
            scene = json.loads(repo.git("show", f"{revision}:scene.json"))
        except (SceneRepoError, ValueError):
            return False
        raw_scenes.append(scene)
        scenes.append({k: v for k, v in scene.items() if k not in RENDER_FIELDS})
    if rest == ["scene.json"]:
        return scenes[0] == scenes[1]
    try:
        names_base, ro_base = _tree_render_only(repo, base, raw_scenes[0])
        names_commit, ro_commit = (names_base, ro_base) if commit == base else _tree_render_only(repo, commit, raw_scenes[1])
    except SceneRepoError:
        return False
    look_prefix = LOOK_DIR.as_posix() + "/"

    def allowed(name):
        if name == "scene.json":
            return scenes[0] == scenes[1]
        if name.startswith(look_prefix) and name.endswith(".json"):
            return True
        if name not in names_base and name not in names_commit:
            return False
        return (name not in names_base or name in ro_base) and (name not in names_commit or name in ro_commit)

    return all(allowed(name) for name in rest)


def _is_look_payload(payload):
    if not isinstance(payload, dict):
        return False
    if payload.get("schema") == LOOK_SCHEMA:
        return True
    materials, assign = payload.get("materials"), payload.get("assign")
    return (isinstance(materials, dict) and bool(materials)
            and all(isinstance(k, str) and isinstance(v, dict) for k, v in materials.items())
            and isinstance(assign, list) and bool(assign)
            and all(isinstance(row, dict) and isinstance(row.get("geoms"), str)
                    and isinstance(row.get("material"), str) and row["material"] in materials
                    for row in assign))


def check_evidence_not_look(entity, kind, payload):
    """Refuse look fields in ars_scene_write_evidence: looks live in evidence/look/<object>.json, not object sidecars."""
    if kind in {"look", "looks"} or _is_look_payload(payload):
        raise ToolError(f"look materials belong in evidence/look/{entity}.json, not an evidence sidecar; "
                        "use ars_scene_set_look instead", "structure")


def _confine_dest(root, relative, base_rel):
    """Verify `relative` (scene-relative POSIX path) traverses no symlinks, Windows directory junctions, or NTFS reparse
    points, and resolves strictly inside the literal `<root>/<base_rel>/` under `<root>/evidence/look`. Returns target."""
    root = Path(root).resolve()
    base_pure = PurePosixPath(base_rel)
    base_parts = [p for p in base_pure.parts if p not in ("", ".")]
    pure = PurePosixPath(relative)
    parts = [p for p in pure.parts if p not in ("", ".")]
    if (not base_parts or base_pure.is_absolute() or "\\" in base_rel or any(p == ".." for p in base_parts)
            or not parts or pure.is_absolute() or "\\" in relative or any(p == ".." for p in parts)):
        raise ToolError(f"look: destination {relative!r} must stay under {base_rel}/", "structure")
    for check_parts in (base_parts, parts):
        cur = root
        for seg in check_parts:
            cur = cur / seg
            if is_link_or_reparse(cur):
                raise ToolError(
                    f"look: destination {relative!r} traverses a symlink or reparse point at "
                    f"{cur.relative_to(root).as_posix()!r}", "structure")
    expected_look_root = root.joinpath(*LOOK_DIR.parts)
    expected_base = root.joinpath(*base_parts)
    if (not expected_base.is_relative_to(expected_look_root)
            or expected_base.resolve() != expected_base):
        raise ToolError(f"look: destination {relative!r} resolves outside {base_rel}/", "structure")
    target = cur.resolve()
    if not target.is_relative_to(expected_base) or target == expected_base:
        raise ToolError(f"look: destination {relative!r} resolves outside {base_rel}/", "structure")
    return target


def _atomic_write_bytes(path, data):
    """Write `data` to a new temporary file in `path.parent` and `os.replace` onto `path`, severing any hard link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _disk_tree(root):
    """Scene-relative POSIX paths (skipping .git, .agent, and linked/reparse directories) and a byte reader over `root`."""
    root = Path(root)
    names = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", ".agent") and not is_link_or_reparse(Path(dirpath) / d)]
        rel_dir = Path(dirpath).relative_to(root)
        for fname in filenames:
            names.add((rel_dir / fname).as_posix() if rel_dir != Path(".") else fname)
    return names, lambda name: (root / name).read_bytes()


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _prune_empty(folder, stop):
    stop = Path(stop).resolve()
    cur = Path(folder)
    while not is_link_or_reparse(cur):
        resolved = cur.resolve()
        if resolved == stop or not resolved.is_relative_to(stop):
            break
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def _check_orphan_targets(root, obj_name, new_used, before_names, read):
    """Check confinement (no links/reparse points, under evidence/look/tex/) on any texture this edit would prune."""
    look_rel = f"{LOOK_DIR.as_posix()}/{obj_name}.json"
    if look_rel not in before_names:
        return
    old_cited = look_texture_paths({look_rel}, read)
    look_prefix = LOOK_DIR.as_posix() + "/"
    other_looks = {n for n in before_names if n != look_rel and n.startswith(look_prefix) and n.endswith(".json")}
    kept = look_texture_paths(other_looks, read) | model_asset_paths(before_names, read) | set(new_used)
    kept_fold = {p.casefold() for p in kept}
    for rel in sorted(old_cited):
        if rel.startswith(LOOK_TEX_DIR) and rel not in kept and rel.casefold() not in kept_fold:
            _confine_dest(root, rel, LOOK_TEX_DIR.rstrip("/"))


def _shared_overwrites(root, obj_name, copies, before_names, read):
    """Map `{dest: [other_object, ...]}` for each uploaded texture in `copies` that overwrites a texture cited by
    another object's look (matched case-insensitively or by filesystem identity)."""
    if not copies:
        return {}
    look_rel = f"{LOOK_DIR.as_posix()}/{obj_name}.json"
    look_prefix = LOOK_DIR.as_posix() + "/"
    other_looks = sorted(n for n in before_names if n != look_rel and n.startswith(look_prefix) and n.endswith(".json"))
    if not other_looks:
        return {}
    shared = {}
    for other_rel in other_looks:
        other_obj = PurePosixPath(other_rel).stem
        other_cited = look_texture_paths({other_rel}, read)
        if not other_cited:
            continue
        cited_by_fold = {p.casefold(): p for p in other_cited}
        for dest, raw in sorted(copies.items()):
            matched = cited_by_fold.get(dest.casefold())
            dest_path = root / dest
            if matched is None and dest_path.exists():
                for cited in other_cited:
                    if (root / cited).exists() and _same_file(dest_path, root / cited):
                        matched = cited
                        break
            if matched is None:
                continue
            existing = root / matched
            if existing.is_file():
                try:
                    if existing.read_bytes() == raw:
                        continue
                except OSError:
                    pass
            shared.setdefault(dest, []).append(other_obj)
    return {dest: sorted(set(objs)) for dest, objs in sorted(shared.items())}


def _model_overwrites(root, copies, before_names, read):
    """Sorted list of uploaded texture destinations in `copies` that overwrite a physical texture referenced by any
    MJCF/URDF model (`model_asset_paths`, matched case-insensitively or by filesystem identity)."""
    if not copies:
        return []
    model_refs = model_asset_paths(before_names, read)
    if not model_refs:
        return []
    refs_by_fold = {}
    for ref in sorted(model_refs):
        refs_by_fold.setdefault(ref.casefold(), []).append(ref)
    hits = []
    for dest, raw in sorted(copies.items()):
        matched = list(refs_by_fold.get(dest.casefold(), ()))
        dest_path = root / dest
        if not matched and dest_path.exists():
            for ref in sorted(model_refs):
                if (root / ref).exists() and _same_file(dest_path, root / ref):
                    matched.append(ref)
                    break
        if not matched:
            continue
        existing = dest_path if dest_path.is_file() else (root / matched[0])
        if existing.is_file():
            try:
                if existing.read_bytes() == raw:
                    continue
            except OSError:
                pass
        hits.append(dest)
    return hits


def _prepare(repo, obj_name, look, files, resolve_source, limit, part_re):
    root = repo.root.resolve()
    look_rel = f"{LOOK_DIR.as_posix()}/{obj_name}.json"
    _confine_dest(root, look_rel, LOOK_DIR.as_posix())
    before_names, read = _disk_tree(root)
    if look is None:
        if files:
            raise ToolError("look: null removes the look file and does not accept files", "structure")
        _check_orphan_targets(root, obj_name, (), before_names, read)
        return None, {}, {}, []
    if not isinstance(look, dict):
        raise ToolError("look must be a scene-recon.look.v2 object or null", "structure")
    obj_tex_dir = f"{LOOK_TEX_DIR}{obj_name}/"
    if files is not None and not isinstance(files, dict):
        raise ToolError(f"files must map {obj_tex_dir}<name> destinations to source paths", "structure")
    if repo.ignored(look_rel):
        raise ToolError(f"look: destination {look_rel!r} is git-ignored and would not be committed", "structure")
    copies = {}
    for dest_raw, src_raw in (files or {}).items():
        try:
            dest = scene_path(dest_raw, f"files[{dest_raw!r}]")
        except ValueError as exc:
            raise ToolError(f"look: {exc}", "structure") from None
        if not dest.startswith(obj_tex_dir):
            raise ToolError(f"look: files destination {dest_raw!r} must be under {obj_tex_dir}", "structure")
        tail = dest.removeprefix(obj_tex_dir).split("/")
        if any(not part_re.fullmatch(seg) for seg in tail):
            raise ToolError(f"look: files destination {dest_raw!r} has invalid path segments", "structure")
        _confine_dest(root, dest, obj_tex_dir.rstrip("/"))
        if repo.ignored(dest):
            raise ToolError(f"look: destination {dest!r} is git-ignored and would not be committed", "structure")
        if dest in copies:
            raise ToolError(f"look: duplicate files destination {dest!r}", "structure")
        source = resolve_source(repo, src_raw)
        if source.stat().st_size > limit:
            raise ToolError(f"look: {src_raw} exceeds {limit // 1024 ** 2} MiB", "structure")
        copies[dest] = source.read_bytes()
    try:
        normalized = normalize_look(look, obj_name, scene_root=None)
    except ValueError as exc:
        raise ToolError(f"look: {exc}", "structure") from None
    stored = copy.deepcopy(look)
    used = set()
    for mat_name, fields in normalized["materials"].items():
        for slot in TEXTURE_SLOTS:
            if slot not in fields:
                continue
            rel = fields[slot]["path"]
            stored["materials"][mat_name][slot]["path"] = rel
            used.add(rel)
            if rel in copies:
                continue
            try:
                scene_path(rel, f"evidence/look/{obj_name}.json.materials.{mat_name}.{slot}.path", scene_root=root)
            except ValueError as exc:
                raise ToolError(f"look: {exc}", "structure") from None
            if rel.startswith(".git/") or repo.ignored(rel):
                raise ToolError(f"look: texture {rel!r} is git-ignored; copy it in via "
                                f'files={{"{obj_tex_dir}<name>": "<source>"}}', "structure")
    unused = sorted(set(copies) - used)
    if unused:
        raise ToolError(f"look: files {unused} are not referenced by any texture slot in look", "structure")
    shared = _shared_overwrites(root, obj_name, copies, before_names, read)
    model_overwrites = _model_overwrites(root, copies, before_names, read)
    access = CALL_ACCESS.get()
    if access is not None and access.items is not None:
        if model_overwrites:
            raise ToolError(
                f"look: overwriting model-referenced physical texture(s) {model_overwrites} is not allowed; "
                "a delegated worker may never overwrite model-referenced textures", "structure")
        if shared:
            outside = {dest: [o for o in objs if o not in access.items] for dest, objs in shared.items()}
            outside = {dest: objs for dest, objs in outside.items() if objs}
            if outside:
                raise ToolError(
                    f"look: overwriting shared texture(s) {outside} would change another object's look; "
                    "a delegated worker may not overwrite textures cited by other objects", "structure")
    _check_orphan_targets(root, obj_name, used, before_names, read)
    return stored, copies, shared, model_overwrites


def _apply(repo, obj_name, stored, copies, serialize):
    before_names, read = _disk_tree(repo.root)
    before_tex = {p for p in render_only_paths(before_names, read)
                  if p.startswith(LOOK_TEX_DIR) and p.lower().endswith(TEXTURE_SUFFIXES)}
    look_rel = f"{LOOK_DIR.as_posix()}/{obj_name}.json"
    look_path = _confine_dest(repo.root, look_rel, LOOK_DIR.as_posix())
    if stored is None:
        look_path.unlink(missing_ok=True)
    else:
        _atomic_write_bytes(look_path, serialize(stored))
        obj_tex_base = f"{LOOK_TEX_DIR}{obj_name}"
        for dest, raw in copies.items():
            target = _confine_dest(repo.root, dest, obj_tex_base)
            _atomic_write_bytes(target, raw)
    after_names, read = _disk_tree(repo.root)
    kept = look_texture_paths(after_names, read) | model_asset_paths(after_names, read)
    kept_fold = {p.casefold() for p in kept}
    kept_paths = [repo.root / p for p in kept if (repo.root / p).exists()]
    for orphan in sorted(before_tex):
        if orphan in kept or orphan.casefold() in kept_fold:
            continue
        target = _confine_dest(repo.root, orphan, LOOK_TEX_DIR.rstrip("/"))
        if target.exists() and any(_same_file(target, kp) for kp in kept_paths):
            continue
        target.unlink(missing_ok=True)
        _prune_empty(target.parent, repo.root / "evidence")
    if stored is None:
        _prune_empty(look_path.parent, repo.root / "evidence")


def _prepare_object(tools, repo, obj_name, look, files, resolve_source, limit, part_re):
    if obj_name == "ground":
        if look is not None and not repo.scene().get("implicit_ground", True):
            raise ToolError(
                "ground look requires implicit_ground=true; this scene has implicit_ground=false "
                "(style a modelled floor object instead, or enable implicit_ground via ars_scene_set_ground; "
                "look=null still removes a leftover ground look)",
                "structure")
    else:
        tools._object(repo, obj_name)
    tools._check_replay_write(repo.root / LOOK_DIR / f"{obj_name}.json")
    return _prepare(repo, obj_name, look, files, resolve_source, limit, part_re)


async def set_batch(tools, looks, *, serialize, limit, part_re, resolve_source):
    if not isinstance(looks, list) or not looks or any(not isinstance(row, dict) or
            not {"object", "look"} <= row.keys() <= LOOK_FIELDS.keys() for row in looks):
        raise ToolError("looks must be a nonempty list of object/look rows with optional files")
    names = [row["object"] for row in looks]
    for name in names:
        identifier(name)

    async def prepare(repo):
        return looks

    def apply(repo, rows):
        for row in rows:
            name = row["object"]
            stored, copies, _, _ = _prepare_object(tools, repo, name, row["look"], row.get("files"),
                                                   resolve_source, limit, part_re)
            _apply(repo, name, stored, copies, serialize)

    return await tools._scene_write("ars_scene_set_look", "Set appearance", json.dumps(looks), prepare, apply,
                                    "ars: look " + ", ".join(names), unchanged_ok=True, checked="looks validated")


async def set_look(tools, obj_name, look, files, *, serialize, limit, part_re, resolve_source):
    """Execute ars_scene_set_look through tools._scene_write."""
    try:
        identifier(obj_name)
    except ValueError as exc:
        raise ToolError(str(exc), "structure") from None
    out = {"stored": None, "hashes": {}, "shared": {}, "model_textures": []}

    async def prepare(repo):
        stored, copies, shared, model_overwrites = _prepare_object(tools, repo, obj_name, look, files,
                                                                 resolve_source, limit, part_re)
        out["stored"] = stored
        out["hashes"] = {dest: hashlib.sha256(raw).hexdigest()[:12] for dest, raw in sorted(copies.items())}
        out["shared"] = shared
        out["model_textures"] = model_overwrites
        return stored, copies

    def apply(repo, context):
        _apply(repo, obj_name, context[0], context[1], serialize)

    detail = json.dumps({"object": obj_name, "look": look, **({"files": sorted(files)} if files else {})}, ensure_ascii=False)
    receipt = await tools._scene_write("ars_scene_set_look", f"Set appearance {obj_name}", detail, prepare, apply,
                                       f"ars: look {obj_name}" + (" (remove)" if look is None else ""),
                                       unchanged_ok=True, checked="look validated")
    return dict(receipt, object=obj_name, look=out["stored"], files=out["hashes"],
                **({"shared_textures": out["shared"]} if out["shared"] else {}),
                **({"model_textures": out["model_textures"]} if out["model_textures"] else {}))

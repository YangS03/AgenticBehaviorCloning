"""Per-object look files ``evidence/look/<object>.json``, schema ``scene-recon.look.v2``: named materials assigned
to an object's geoms by glob, so appearance changes without touching the MJCF (or the physics it compiles to).

Written by the asset importer (ars.world.assets.build.gltf_import) and by agents; read by the real2sim renderers
(agent_workflows_verified/scene_tools/rendering/looks.py) and turned into ARS render-appearance
rules by ``appearance_rules`` (asset import) and ``scene_rules`` (every ARS renderer of the scene). Materials use
the renderer-neutral v2 fields of ``ars.render-appearance.v2`` (base/contracts/render/appearance.py ``material_fields``) plus ``source`` (where the values come from) and ``note``.
Texture paths are POSIX paths relative to the scene root and must stay inside it. Pure: no numpy, no images.
"""
import json
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
import posixpath
import warnings
import xml.etree.ElementTree as ET

from ars.base.contracts.render.appearance import TEXTURE_SLOTS, material_fields

LOOK_SCHEMA = 'scene-recon.look.v2'
LOOK_DIR = PurePosixPath('evidence') / 'look'
TEXTURE_SUFFIXES = ('.png', '.jpg', '.jpeg')
_TOP = {'schema', 'object', 'materials', 'assign', 'note'}
_ASSIGN = {'geoms', 'material', 'note'}


def scene_path(path, where, scene_root=None):
    """``path`` checked as a POSIX path relative to the scene root (no drive, no absolute path, no '..' leaving the
    root); returns it normalized. With ``scene_root`` the file must exist inside the root (symlinks resolved)."""
    if not isinstance(path, str) or not path or '\\' in path:
        raise ValueError(f"{where}: expected a POSIX path relative to the scene root (e.g. 'chair/textures/wood.png')")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ':' in pure.parts[0]:
        raise ValueError(f'{where}: {path!r} must be relative to the scene root')
    parts = []
    for part in pure.parts:
        if part == '..':
            if not parts:
                raise ValueError(f'{where}: {path!r} leaves the scene root')
            parts.pop()
        elif part != '.':
            parts.append(part)
    if not parts:
        raise ValueError(f'{where}: {path!r} names no file')
    if PurePosixPath(parts[-1]).suffix.lower() not in TEXTURE_SUFFIXES:
        raise ValueError(f'{where}: {path!r} must be one of {list(TEXTURE_SUFFIXES)}')
    relative = '/'.join(parts)
    if scene_root is not None:
        root = Path(scene_root).resolve()
        file = (root / relative).resolve()
        if not file.is_relative_to(root):
            raise ValueError(f'{where}: {path!r} resolves outside the scene root')
        if not file.is_file():
            raise ValueError(f'{where}: file not found: {file}')
    return relative


def normalize_look(raw, stem, where=None, scene_root=None):
    """The v2 look checked: {"object", "file", "materials": {name: fields}, "assign": [{geoms, material}]}.

    Material fields are the v2 appearance fields (tuples for vectors) plus ``source``/``note``; every texture slot
    keeps ``path`` (scene-root relative, as written) and, with ``scene_root``, gains ``file`` (absolute)."""
    where = where or (LOOK_DIR / f'{stem}.json').as_posix()
    if not isinstance(raw, dict):
        raise ValueError(f'{where}: expected an object')
    unknown = set(raw) - _TOP
    if unknown:
        raise ValueError(f'{where}: unknown fields {sorted(unknown)}')
    if raw.get('schema') != LOOK_SCHEMA:
        raise ValueError(f'{where}: schema must be {LOOK_SCHEMA!r}')
    if raw.get('object') != stem:
        raise ValueError(f'{where}: object must equal the file name stem {stem!r}')
    if not isinstance(raw.get('materials'), dict) or not raw['materials']:
        raise ValueError(f'{where}.materials: expected a non-empty object of named materials')
    materials = {}
    for name, value in raw['materials'].items():
        at = f'{where}.materials.{name}'
        if not name.strip():
            raise ValueError(f'{where}.materials: empty material name')
        if not isinstance(value, dict):
            raise ValueError(f'{at}: expected an object')
        if not isinstance(value.get('source'), str) or not value['source'].strip():
            raise ValueError(f"{at}.source: say where the values come from (e.g. 'glTF material 0 \"Wood\"')")
        fields = material_fields(value, lambda path, name: scene_path(path, name, scene_root), at,
                                 required={'source'}, extra={'source', 'note'})
        if not set(fields) - {'source', 'note'}:
            raise ValueError(f'{at}: give at least one material field')
        if scene_root is not None:
            for slot in TEXTURE_SLOTS:
                if slot in fields:
                    fields[slot] = dict(fields[slot], file=str((Path(scene_root).resolve() / fields[slot]['path']).resolve()))
        materials[name] = fields
    if not isinstance(raw.get('assign'), list) or not raw['assign']:
        raise ValueError(f'{where}.assign: expected a non-empty list of {{geoms, material}}')
    assign = []
    for i, row in enumerate(raw['assign']):
        at = f'{where}.assign[{i}]'
        if not isinstance(row, dict) or set(row) - _ASSIGN:
            raise ValueError(f'{at}: expected an object with {sorted(_ASSIGN)}')
        if not isinstance(row.get('geoms'), str) or not row['geoms']:
            raise ValueError(f"{at}.geoms: expected a glob over the object's geom names")
        if row.get('material') not in materials:
            raise ValueError(f"{at}.material: unknown material {row.get('material')!r}")
        assign.append({'geoms': row['geoms'], 'material': row['material']})
    unused = sorted(set(materials) - {a['material'] for a in assign})
    if unused:
        raise ValueError(f'{where}: materials not assigned to any geoms: {unused}')
    return {'object': stem, 'file': where, 'materials': materials, 'assign': assign}


def texture_paths(raw):
    """Scene-root-relative texture paths a v2 look file names (no validation; for commit checks)."""
    materials = raw.get('materials') if isinstance(raw, dict) else None
    if not isinstance(materials, dict):
        return []
    return [m[slot]['path'] for m in materials.values() if isinstance(m, dict)
            for slot in TEXTURE_SLOTS if isinstance(m.get(slot), dict) and isinstance(m[slot].get('path'), str)]


def _glob_literal(text):
    return ''.join(f'[{c}]' if c in '*?[' else c for c in text)


def appearance_rules(look, label_prefix, scene_root):
    """``ars.render-appearance.v2`` material rules for one normalized look (``normalize_look``), in look order.

    ``label_prefix`` is the Newton shape label up to the geom name (taken literally), e.g.
    ``'chair/chair/worldbody/chair/'``; each assignment's geom glob is appended. Appearance rules and look
    assignments both apply the first match, so the rules reproduce the look exactly; put them before broader
    rules of a profile. Texture paths become absolute (resolved against ``scene_root``)."""
    prefix = _glob_literal(label_prefix)
    root = Path(scene_root).resolve()

    def body(material):
        out = {k: v for k, v in material.items() if k not in ('source', 'note')}
        for slot in TEXTURE_SLOTS:
            if slot in out:
                out[slot] = {k: v for k, v in out[slot].items() if k != 'file'}
                out[slot]['path'] = str((root / material[slot]['path']).resolve())
        return out

    return [{'shapes': prefix + row['geoms'], **body(look['materials'][row['material']])} for row in look['assign']]


def read_scene_looks(scene_root, objects):
    """{object: normalized look} of the v2 look files of ``objects`` under ``scene_root`` (texture ``file`` paths
    absolute). Left out: objects without a look file, and invalid files with
    a warning that names the file and the fault, so a look never stops a scene from loading."""
    root, looks = Path(scene_root), {}
    for name in objects:
        path = root / LOOK_DIR / f'{name}.json'
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            looks[name] = normalize_look(raw, name, scene_root=root)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            warnings.warn(f"look file {path} ignored, {name!r} keeps its default material: {exc}", stacklevel=2)
    return looks


def scene_rules(looks, labels):
    """Appearance material rules that give each Newton shape label (``<object>/.../<geom>`` or bare ``ground``) the
    material its look (read_scene_looks) assigns to its geom name, first matching assignment wins: one ``<object>/*``
    rule when every listed shape of the object is prefixed and gets the same material, else one exact rule per shape."""
    by_object = {}
    for label in labels:
        name, sep, rest = label.partition('/')
        look = looks.get(name)
        if look is None or not (sep or label == 'ground'):  # bare labels: only the implicit ground
            continue
        geom = rest.rsplit('/', 1)[-1] if sep else name
        row = next((r for r in look['assign'] if fnmatchcase(geom, r['geoms'])), None)
        by_object.setdefault(name, []).append((label, row and row['material']))
    rules = []
    for name, rows in by_object.items():
        look = looks[name]

        def body(material):
            fields = look['materials'][material]
            out = {k: v for k, v in fields.items() if k not in ('source', 'note')}
            for slot in TEXTURE_SLOTS:
                if slot in out:
                    out[slot] = dict({k: v for k, v in out[slot].items() if k != 'file'}, path=fields[slot]['file'])
            return out
        materials = {material for _, material in rows}
        if len(materials) == 1 and None not in materials and all('/' in label for label, _ in rows):
            rules.append({'shapes': _glob_literal(name) + '/*', **body(materials.pop())})
            continue
        rules += [{'shapes': _glob_literal(label), **body(material)} for label, material in rows if material is not None]
    return rules


_MODEL_FILE_ATTRS = ('file', 'filename', 'filefront', 'fileback', 'fileright', 'fileleft', 'fileup', 'filedown')
_MESH_TAGS = frozenset({'mesh', 'hfield', 'skin'})


def norm_scene_rel(path):
    """Normalize a scene-relative POSIX path, or return None if empty, absolute, external, or escaping."""
    if not isinstance(path, str):
        return None
    raw = path.strip().replace('\\', '/')
    if not raw or raw.startswith(('/', '~/', '$', '%')) or '://' in raw or (len(raw) >= 2 and raw[1] == ':'):
        return None
    norm = posixpath.normpath(raw)
    return None if not norm or norm in ('.', '..') or norm.startswith(('../', '/')) else norm


def _is_external_ref(raw):
    return raw.startswith(('/', '~/', '$', '%')) or '://' in raw or (len(raw) >= 2 and raw[1] == ':')


def _compiler_dir(options, tag):
    """MuJoCo `<compiler>` directory for `tag`: `meshdir`/`texturedir` take precedence over `assetdir` (even when '')."""
    if tag in _MESH_TAGS:
        return options['meshdir'] if 'meshdir' in options else options.get('assetdir', '')
    if tag == 'texture':
        return options['texturedir'] if 'texturedir' in options else options.get('assetdir', '')
    return ''


def model_asset_paths(names, read):
    """Scene-relative POSIX paths referenced by MJCF/URDF models (`.xml`/`.urdf`) and any `<include file=...>` fragments
    they transitively include (regardless of extension, e.g. `.inc`, `.xml`) in `names`:
    - MJCF `<compiler>` `meshdir`/`texturedir`/`assetdir`/`strippath` and `<include>` elements are processed in exact
      document order across nested `<include>` trees of any depth (preserving each root model's options when a fragment
      is included by multiple parents) and resolve strictly per MuJoCo XML compiler rules.
    - URDF `package://`, `$(find ...)`, and `file:///` references resolve through the shared `PackageIndex` resolver.
    Any image in this set (for example an MJCF `<hfield>` PNG) is physical, not render-only."""
    from ars.base.contracts.robots.packages import PackageIndex, package_reference
    name_set = set(names)
    sorted_names = sorted(name_set)
    name_by_fold = {}
    for name in sorted_names:
        name_by_fold.setdefault(name.casefold(), name)
    parsed = {}

    def resolve_member(rel):
        if not rel:
            return None
        if rel in name_set:
            return rel
        return name_by_fold.get(rel.casefold())

    def parse_xml(name):
        if name not in parsed:
            try:
                parsed[name] = ET.fromstring(read(name))
            except (ET.ParseError, OSError, UnicodeError):
                parsed[name] = None
        return parsed[name]

    model_files = [name for name in sorted_names if name.lower().endswith(('.xml', '.urdf')) and parse_xml(name) is not None]
    included_by = set()
    queue = list(model_files)
    scanned = set(queue)
    while queue:
        curr = queue.pop()
        root = parse_xml(curr)
        if root is None:
            continue
        xml_dir = posixpath.dirname(curr)
        for node in root.iter('include'):
            inc = node.attrib.get('file')
            if inc and inc.strip():
                resolved = norm_scene_rel(posixpath.join(xml_dir, inc.strip().replace('\\', '/')))
                target = resolve_member(resolved)
                if target is not None and parse_xml(target) is not None:
                    included_by.add(target)
                    if target not in scanned:
                        scanned.add(target)
                        queue.append(target)

    def collect_tree(start):
        """DFS in document order over `start` and its nested `<include>`s (any extension), applying `<compiler>`
        elements and `<include>` expansions in XML document order."""
        chain, options, visited = [], {}, set()

        def walk_elem(curr, elem):
            xml_dir = posixpath.dirname(curr)
            for child in elem:
                if child.tag == 'compiler':
                    options.update(child.attrib)
                elif child.tag == 'include':
                    inc = child.attrib.get('file')
                    if inc and inc.strip():
                        resolved = norm_scene_rel(posixpath.join(xml_dir, inc.strip().replace('\\', '/')))
                        target = resolve_member(resolved)
                        if target is not None:
                            walk_file(target)
                else:
                    walk_elem(curr, child)

        def walk_file(curr):
            if curr in visited:
                return
            root = parse_xml(curr)
            if root is None:
                return
            visited.add(curr)
            chain.append((curr, root))
            walk_elem(curr, root)

        walk_file(start)
        return chain, options

    roots = [name for name in model_files if name not in included_by]
    covered = set()
    for r in roots:
        chain, _ = collect_tree(r)
        covered.update(name for name, _ in chain)
    for name in model_files:
        if name not in covered:
            roots.append(name)

    pkg_index = None
    refs = set()
    for root_name in roots:
        chain, options = collect_tree(root_name)
        root_dir = posixpath.dirname(root_name)
        is_mjcf = parsed[root_name].tag == 'mujoco'
        strip = is_mjcf and options.get('strippath', '').strip().lower() == 'true'
        for file_name, xml_root in chain:
            file_dir = posixpath.dirname(file_name)
            for node in xml_root.iter():
                if node.tag == 'include':
                    continue
                sub = _compiler_dir(options, node.tag).strip().replace('\\', '/')
                for attr in _MODEL_FILE_ATTRS:
                    val = node.attrib.get(attr)
                    if not val or not val.strip():
                        continue
                    raw = val.strip().replace('\\', '/')
                    pkg_ref = package_reference(raw)
                    if pkg_ref is not None or raw.startswith('file:///'):
                        if pkg_index is None:
                            pkg_index = PackageIndex.from_reader(name_set, read)
                        query = pkg_ref if pkg_ref is not None else 'package://host-path/' + raw[8:]
                        try:
                            resolved = pkg_index.resolve_name(query)
                        except ValueError:
                            continue
                        if norm := norm_scene_rel(resolved):
                            refs.add(norm)
                        continue
                    if _is_external_ref(raw):
                        continue
                    if strip and (node.tag in _MESH_TAGS or node.tag == 'texture'):
                        raw = posixpath.basename(raw)
                    if sub:
                        if _is_external_ref(sub):
                            continue
                        candidate = posixpath.join(root_dir, sub, raw)
                    else:
                        candidate = posixpath.join(root_dir, raw)
                        if file_dir != root_dir:
                            cand_norm = norm_scene_rel(candidate)
                            local_cand = posixpath.join(file_dir, raw)
                            local_norm = norm_scene_rel(local_cand)
                            if (not cand_norm or cand_norm not in name_set) and local_norm in name_set:
                                candidate = local_cand
                    if norm := norm_scene_rel(candidate):
                        refs.add(norm)
    return refs


def look_texture_paths(names, read):
    """Normalized scene-relative POSIX texture paths cited by any `evidence/look/*.json` file in `names`."""
    prefix = LOOK_DIR.as_posix() + '/'
    cited = set()
    for name in sorted(names):
        if not (name.startswith(prefix) and name.endswith('.json')):
            continue
        try:
            raw = json.loads(read(name).decode('utf-8', errors='replace'))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        rels = list(texture_paths(raw))
        materials = raw.get('materials')
        if isinstance(materials, dict):
            for mat in materials.values():
                if isinstance(mat, dict) and isinstance(mat.get('texture'), str):
                    rels.append(mat['texture'])
        for rel in rels:
            if norm := norm_scene_rel(rel):
                cited.add(norm)
    return cited


def render_only_paths(names, read, scene=None):
    """Names in `names` that only rendering reads: look JSONs (`evidence/look/*.json`), textures cited by look files
    that no MJCF/URDF model references (`model_asset_paths`), and the scene lighting's environment map. Shared by
    `base.project.bundle.evidence_identity`, render-only reload decisions, and look texture pruning."""
    name_set = set(names)
    prefix = LOOK_DIR.as_posix() + '/'
    looks = {name for name in name_set if name.startswith(prefix) and name.endswith('.json')}
    hdr = (((scene or {}).get('lighting') or {}).get('environment') or {}).get('hdr')
    hdr = norm_scene_rel(hdr) if isinstance(hdr, str) else None
    cited = look_texture_paths(name_set, read)
    model_refs_fold = {p.casefold() for p in model_asset_paths(name_set, read)}
    look_images = {name for name in name_set if name.lower().endswith(TEXTURE_SUFFIXES)
                   and name in cited and name.casefold() not in model_refs_fold}
    return looks | ({hdr} & name_set if hdr else set()) | look_images

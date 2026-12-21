"""The checks of an object build that read only the call and its input files, run before the build queues (a mixin of
SceneTools: needs `_inside_agent` and `_agent_dir`). The build runs as an `ars assets pack --check` subprocess under a
per-name lock, a build slot and the GPU slots that renders share, and on a worker line after the line's other writes; a
bad spec waited there for its error (T31: 113-326 s). These checks raise the build's own errors in well under a
second: the name and spec, the .agent/ paths, the library record (LIBRARY_STATUS), pack.preflight (primitive counts and
geom names, mesh and import options, the input folders) and, for ars_scene_add_object on an authored MJCF, the asset
contract's static rules (AC-01..05, AC-11; e.g. duplicate geom names)."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import uuid

from ..session.common import CALL_RUN, ToolError

BUILD_DIR = 'build'
LIBRARY_KEYS = {'kind', 'id', 'scale', 'format', 'free', 'density'}
CONTRACT_REFUSAL = 'the object does not pass the asset contract; fix it (ars_asset_check)'


def contract_refusal(summary):
    """The ToolError text of an object that fails the asset contract (`summary`: ok, errors, warnings, stats)."""
    return ToolError(json.dumps(dict(error=CONTRACT_REFUSAL, **summary), ensure_ascii=False)[:6000])


def static_contract(name, folder, entry, scratch):
    """contract.check's rules before the compile (files and XML, no MuJoCo: the editor server imports no physics) on an
    authored MJCF folder laid out as the build lays it out (<name>/<entry>, hard links in `scratch`), so the messages
    are the build's. Their report when they fail, else None; the build's worker check adds the compiled rules."""
    from ars.app.evaluation.assets import contract
    scratch.mkdir(parents=True, exist_ok=True)
    root = (scratch / f'.preflight-{uuid.uuid4().hex[:8]}').resolve()
    try:
        try:
            shutil.copytree(folder, root / name, copy_function=os.link)
        except OSError:
            shutil.rmtree(root / name, ignore_errors=True)
            shutil.copytree(folder, root / name)
        report, entry = contract.Report(), f'{name}/{Path(entry).as_posix()}'
        contract.check_files(root, name, report)
        contract.check_mjcf(root, entry, report)
        return report.to_dict() if report.errors else None
    finally:
        shutil.rmtree(root, ignore_errors=True)


def library_row(spec):
    """kind "library": the catalogue record of spec["id"] after the checks of its keys, the record's status and the
    import format (ars.world.assets.library.records.choose)."""
    from ars.world.assets.library import records as library
    if not set(spec) <= LIBRARY_KEYS or not isinstance(spec.get('id'), str) or not spec['id']:
        raise ToolError(f'kind library: required id (asset_id from the retrieve search), optional scale, format, free, density; got {sorted(spec)}')
    scale = spec.get('scale', 1)
    if type(scale) not in (int, float) or not scale > 0:
        raise ToolError('scale must be a positive number')
    if 'free' in spec and not isinstance(spec['free'], bool):
        raise ToolError('free must be a boolean')
    try:
        row = library.record(library.settings(), spec['id'])
        kind = library.choose(row, spec.get('format'))[0]
    except library.LibraryError as exc:
        raise ToolError(str(exc)) from None
    if kind == 'mjcf' and (scale != 1 or 'density' in spec):
        raise ToolError('this record imports as its MJCF pack, which keeps its authored dimensions and '
                        'masses; omit scale and density')
    return row


class ScenePreflight:
    async def _build(self, repo, name, spec, checked=None):
        """Build + check `spec` into .agent/build/<name>-<key>/ (reused when inputs and spec are unchanged). checked: the
        _preflight answer when the caller ran it (its cheap checks run first, before any lock or slot)."""
        checked = await self._preflight(repo, name, spec) if checked is None else checked
        locks = self.__dict__.setdefault('_building', {})
        if spec.get('kind') != 'library':
            return await self._build_spec(repo, name, spec, None, locks)
        async with locks.setdefault(name, asyncio.Lock()):  # one library copy per name: .agent/library/<name>/ is replaced
            spec, source = await self._library_spec(repo, name, spec, checked.get('row'))
            return await self._build_spec(repo, name, spec, source, locks)

    @staticmethod
    def _check_summary(result):
        check = result.get('check') or result
        return {k: check.get(k) for k in ('ok', 'errors', 'warnings', 'stats') if k in check}

    async def ars_asset_check(self, name=None, spec=None, drop_probe=None, objects=None):
        if objects is not None:
            if name is not None or spec is not None or drop_probe is not None:
                raise ToolError('use objects or name/spec/drop_probe')
            if not isinstance(objects, list) or not objects:
                raise ToolError('objects must be a nonempty list of name/spec rows')
            progress = dict(done=0, total=len(objects))
            if (run := CALL_RUN.get()) is not None:
                run['progress'] = progress.copy
            async def check(index, row):
                try:
                    if not isinstance(row, dict) or set(row) != {'name', 'spec'}:
                        return dict(index=index, ok=False, errors=['expected name and spec'])
                    result = await self.ars_asset_check(row['name'], row['spec'])
                    return dict(index=index, name=row['name'], ok=result['ok'], errors=result.get('errors', []))
                except ToolError as exc:
                    return dict(index=index, name=row['name'], ok=False, errors=[str(exc)])
                finally:
                    progress['done'] += 1
            return dict(results=await asyncio.gather(*(check(i, row) for i, row in enumerate(objects))))
        repo = self._repo()
        out, result, _ = await self._build(repo, name, spec)
        from ars.world.assets.build.pack import collision_guidance
        summary = self._check_summary(result)
        if drop_probe and result.get('ok'):
            points = [arg for point in drop_probe['points'] for arg in ('--point', *point)]
            samples = await self._assets('drop-probe', out / result['entry'], '--radius', drop_probe['radius'], *points)
            summary['samples'] = samples['samples']
        return dict(name=name, build=str(out.relative_to(repo.root).as_posix()), entry=result.get('entry'),
                    collision=collision_guidance(result.get('collision')), files=result.get('files'), **{**summary, 'ok': bool(result.get('ok'))},
                    **({'library': result['library']} if 'library' in result else {}))

    async def _preflight(self, repo, name, spec, *, contract=False):
        """The build's cheap checks of `name` and `spec` (raise ToolError as the build does); returns what the build
        reuses: {"row": the library record} for kind library, else {}.
        contract: also the asset contract's static rules on an authored MJCF (ars_scene_add_object's refusal)."""
        from ars.world.assets.build import pack
        from ars.world.assets.limits import NAME
        if not isinstance(name, str) or not NAME.fullmatch(name) or len(name) > 40:
            raise ToolError('name must be an identifier [A-Za-z][A-Za-z0-9_]* of at most 40 characters')
        if name == 'ground':
            raise ToolError('name ground is reserved for the implicit ground (ars_scene_set_look styles it); use floor')
        if not isinstance(spec, dict):
            raise ToolError('spec must be an object')
        if spec.get('kind') == 'library':
            return {'row': await asyncio.to_thread(library_row, spec)}
        resolved = dict(spec)
        for key in ('dir', 'file', 'blender', 'pieces'):
            if key in spec:
                resolved[key] = str(self._inside_agent(repo, spec[key]))

        def check():
            try:
                pack.preflight(name, resolved)
            except Exception as exc:  # as `ars assets` reports the build's error and _ars passes it on
                raise ToolError(f'assets operation refused: {type(exc).__name__}: {exc}', tag='structure') from None
            if contract and resolved['kind'] == 'mjcf':
                report = static_contract(name, resolved['dir'], resolved['entry'], self._agent_dir(repo) / BUILD_DIR)
                if report is not None:
                    if 'blender' not in resolved:  # the warning the build adds (pack.build)
                        report['warnings'] += pack.provenance_warnings(resolved['dir'])
                    raise contract_refusal({k: report[k] for k in ('ok', 'errors', 'warnings', 'stats')})
        await asyncio.to_thread(check)
        return {}


def apply_mjcf_free(entry_path, name, free):
    """Ensure a library MJCF pack's root body has (free=True) or lacks (free=False) a freejoint."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(entry_path)
    root = tree.getroot()
    worldbody = root.find('worldbody')
    if worldbody is None:
        raise ToolError('library MJCF has no worldbody')
    root_bodies = [el for el in worldbody if el.tag == 'body']
    if free:
        for body in root_bodies:
            for child in body:
                if child.tag == 'freejoint' or (child.tag == 'joint' and child.attrib.get('type') == 'free'):
                    return
        if len(root_bodies) != 1:
            raise ToolError(f'library MJCF has {len(root_bodies)} root bodies; cannot apply free: true')
        existing = {el.attrib.get('name') for el in root.iter() if el.tag in ('joint', 'freejoint')}
        jname = f'{name}_free'
        if jname in existing:
            i = 1
            while f'{name}_free_{i}' in existing:
                i += 1
            jname = f'{name}_free_{i}'
        root_bodies[0].insert(0, ET.Element('freejoint', {'name': jname}))
        tree.write(entry_path, encoding='utf-8')
    else:
        changed = False
        for body in root_bodies:
            for child in list(body):
                if child.tag == 'freejoint' or (child.tag == 'joint' and child.attrib.get('type') == 'free'):
                    body.remove(child)
                    changed = True
        if changed:
            tree.write(entry_path, encoding='utf-8')


def pack_has_freejoint(root, pack_rel):
    """Quick check whether a built pack's entry MJCF declares a free joint."""
    try:
        manifest = json.loads((root / pack_rel).read_text(encoding='utf-8'))
        xml_text = (root / manifest['entry']).read_text(encoding='utf-8', errors='ignore')
        return '<freejoint' in xml_text or 'type="free"' in xml_text or "type='free'" in xml_text
    except Exception:
        return False


def strip_settle_specs(objects, default_settle):
    """Validate object rows and extract optional boolean `spec.settle`; return (cleaned_objects, rows, details)."""
    from ..session.common import normalized, rounded
    if not isinstance(default_settle, bool):
        raise ToolError('settle must be a boolean')
    cleaned, rows, details = [], [], []
    for row in objects:
        if not row.get('name') or row.get('spec') is None or row.get('position') is None:
            raise ToolError('give name, spec and position for each object')
        pos = [float(v) for v in row['position']]
        quat = normalized([float(v) for v in (row.get('quaternion') or [0, 0, 0, 1])])
        spec = row['spec']
        flag = default_settle
        if isinstance(spec, dict) and 'settle' in spec:
            if not isinstance(spec['settle'], bool):
                raise ToolError('spec.settle must be a boolean')
            flag = spec['settle']
            spec = {k: v for k, v in spec.items() if k != 'settle'}
        cleaned.append({**row, 'spec': spec})
        rows.append(dict(name=row['name'], position=pos, quaternion=quat, settle=flag))
        kind = spec.get('kind') if isinstance(spec, dict) else None
        details.append(dict(name=row['name'], kind=kind, position=rounded(pos, 4), quaternion=rounded(quat, 4)))
    return cleaned, rows, details


def settle_added(repo, scene, collection, rows, builds, write_scene):
    free_names = [r['name'] for r, (_, res, _) in zip(rows, builds)
                  if r['settle'] and pack_has_freejoint(repo.root, res['pack'])]
    return _settle_free_names(repo, scene, collection, free_names, write_scene)


def _settle_free_names(repo, scene, collection, free_names, write_scene):
    """Settle-bake newly added free-root objects in place; return the settled map or {}."""
    if not free_names:
        return {}
    from .line_sim import settle_objects
    try:
        report = settle_objects(repo.scene_json, free_names)
    except Exception:
        return {}
    settled = (report or {}).get('settled') or {}
    if settled:
        for item in scene.get(collection) or ():
            srow = settled.get(item.get('name'))
            if srow is not None:
                item['position'], item['quaternion'] = srow['position'], srow['quaternion']
        write_scene(repo, scene)
    return settled

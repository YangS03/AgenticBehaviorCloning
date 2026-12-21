"""Build-tier robot capabilities; generated packs remain in the scene's .agent directory."""
from copy import deepcopy
import json
from pathlib import Path, PureWindowsPath
import uuid
import time

from ars.world.assets.sources import contained
from ..session.common import ToolError, obj
from .grasp import GRASP_TOOLS, GraspTools
from .lidar import LIDAR_TOOLS, LidarTools  # noqa: F401  (registered with the robot tools: core.TOOLS)
from .scene import SCENE_WRITE_FIELDS

PART_QUERY = obj({
    'schema': {'type': 'string', 'enum': ['ars.robot-part-query.v1']},
    'class': {'type': ['string', 'null']}, 'product': {'type': ['string', 'null']},
    'where': {'type': 'array', 'items': obj({'facet': {'type': 'string'},
        'op': {'type': 'string', 'enum': ['=', '!=', '<', '<=', '>', '>=', 'in', 'under', 'exists', 'missing']},
        'value': {}}, ['facet', 'op'])},
    'ars:class': {'type': 'string'}, 'drive': {'type': 'string'},
    'properties.payload_kg': {'type': 'number', 'minimum': 0}, 'base.modes': {'type': 'string'},
    'mounts_on': {'type': 'string'},
    'related': {'type': 'array', 'items': obj({'type': {'type': 'string'}, 'to': {'type': 'string'},
        'direction': {'type': 'string', 'enum': ['in', 'out']}, 'transitive': {'type': 'boolean'}}, ['type', 'to'])},
    'levels': {'type': 'array', 'items': {'type': 'string'}},
    'include_unknown': {'type': 'boolean'}, 'fields': {'type': 'array', 'items': {'type': 'string'}},
    'sort': {'type': 'string'}, 'limit': {'type': 'integer', 'minimum': 0, 'maximum': 100},
    'scope': {'type': 'string', 'enum': ['parts', 'space', 'all']},
})

# name -> (description, schema); the usage (spec shape, refusals, warnings, check rows) is in
# docs/specs/agent-tools.md, linked from capability-tree node 4.2.1.
ROBOT_TOOLS = {
    'ars_robot_parts_search': ('Query the committed part registries by facet; at most 100 rows.',
                               obj({'query': PART_QUERY}, ['query'])),
    'ars_robot_part_families': ('Fixture families, parameter ranges and required inputs.', obj()),
    'ars_robot_design_fixture': ('Generate a fixture part into .agent/; out-of-family parameters are refused.',
                                obj({'kind': {'type': 'string'}, 'parameters': {'type': 'object'}, 'name': {'type': 'string'}}, ['kind', 'parameters', 'name'])),
    'ars_robot_compose': ('Compose a robot (ars.robot-composition.v1) from parts; invalid assemblies are refused, other '
                         'problems are `warnings`. Ready pack example: {"schema":"ars.robot-composition.v1","name":"panda","root":"content/robots/arms/franka-panda","edges":[]}.',
                         obj({'spec': {'type': 'object'}}, ['spec'])),
    'ars_robot_check': ('Quick static rows of a robot manifest (reach, torque, lift, clearance, coverage): '
                       'feasibility info; the trial proves the robot.',
                       obj({'manifest': {'type': 'string'}, 'seed': {'type': 'integer'}}, ['manifest'])),
}
VECTOR = lambda n: {'type': 'array', 'items': {'type': 'number'}, 'minItems': n, 'maxItems': n}
SENSOR_POSE = obj({'position': VECTOR(3), 'quaternion': VECTOR(4), 'frame': {'type': 'string', 'enum': ['mount', 'optical']},
                   'relative_to': {'type': 'string', 'enum': ['body', 'tcp', 'flange']}, 'source': {'type': 'string'},
                   'level': {'type': 'string', 'enum': ['measured', 'datasheet', 'cad', 'inferred', 'designed']}},
                  ['position', 'quaternion', 'source', 'level'])
ROBOT_TOOLS.update({
    'ars_robot_bind_sensor': (
        'Fix a camera or LiDAR sensor on a robot body at `pose` (xyzw, m) unless a clearance sweep fails; one '
        'scene revision.',
        obj({'robot': {'type': 'string'}, 'sensor': {'type': 'string'}, 'id': {'type': 'string'},
             'mode': {'type': 'string', 'enum': ['end_effector', 'any']}, 'body': {'type': 'string'}, 'pose': SENSOR_POSE,
             'stream': {'type': 'string'},
             'range': obj({k: VECTOR(2) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}), 'joint_ranges': {'type': 'object'},
             'designate': obj({'streams': {'type': 'array', 'items': {'type': 'string'}}, 'mode': VECTOR(2)})},
            ['robot', 'sensor', 'id', 'mode', 'pose'])),
    'ars_robot_unbind_sensor': ('Remove a sensor binding and its camera_rig rows; one scene revision.',
                                obj({'robot': {'type': 'string'}, 'id': {'type': 'string'}}, ['robot', 'id'])),
})
# Scene-repository writes among the robot tools (registered as auto-approved writes, like the ars_scene_set_* tools).
ROBOT_SCENE_WRITES = frozenset({'ars_robot_bind_sensor', 'ars_robot_unbind_sensor'})
SENSOR_FIELDS = {**SCENE_WRITE_FIELDS, 'binding': 'structure', 'checks': 'structure', 'view': 'structure', 'rig': 'structure',
                 'warnings': 'structure',
                 'removed': 'structure', 'debug': 'debug'}
ROBOT_FIELDS = {'status': 'meta', 'manifest': 'structure', 'source_root': 'structure', 'checks': 'structure', 'collision_coverage': 'structure',
                'families': 'structure', 'assembly_id': 'structure', 'ports': 'structure', 'part': 'structure',
                'pack_sha256': 'structure', 'debug': 'debug', 'parts': 'structure', 'unknown': 'structure',
                'tree': 'structure', 'edges': 'structure', 'edges_considered': 'structure', 'total': 'meta',
                'truncated': 'meta', 'unknown_count': 'meta', 'scope_unavailable': 'meta', 'index_sha256': 'debug', 'elapsed_s': 'debug',
                'warnings': 'structure', 'records': 'structure',
                'controller_mode': 'structure', 'has_end_effector': 'structure', 'end_effectors': 'structure'}


def _mode_field(folder):
    """{'controller_mode': the mode ars_scene_set_robots writes for this pack}, or {}."""
    from ars.world.robots.library.provision import with_mode
    return with_mode({}, folder)


COMPOSITION_SHAPE = ('a composition is {schema: "ars.robot-composition.v1", name, root: {instance, part: {pack}}, edges: '
                     '[{parent, port, child: {instance, part: {pack}}, child_port}]}; a ready robot pack alone is '
                     '{schema, name, root: {part: {pack}}, edges: []}')
BARE_ARM_NOTE = 'no end effector (bare flange): attach a gripper or hand for manipulation; bare arms remain usable when intended'


def _pack_ee_info(manifest_path):
    """Plain end-effector info from a pack's semantics.json: (has_end_effector, end_effectors, has_arm), or None."""
    from ars.base.contracts.robots.pack import read_manifest
    from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES
    from ars.world.robots.validation import channel_kind
    try:
        _, semantics = read_manifest(manifest_path)
    except Exception:
        return None
    channels = semantics.get('channels', {})
    effectors = sorted(name for name, ch in channels.items()
                       if channel_kind(name, ch) in END_EFFECTOR_ROLES and ch.get('actuators'))
    has_ee = bool(effectors) or any(bool(f.get('gripper')) for f in (semantics.get('tcp_frames') or {}).values())
    has_arm = any(channel_kind(name, ch) == 'arm' and ch.get('actuators') for name, ch in channels.items())
    return has_ee, effectors, has_arm


def composition_node(node, where, instance=None):
    """One root or edge-child node in the composition's form, from the shapes agents write: a pack path string,
    {pack}, {part: <pack path>}, `id` for `instance`; `instance` (when given) fills a missing one."""
    if isinstance(node, str):
        node = {'part': {'pack': node}}
    if not isinstance(node, dict):
        raise ToolError(f'{where} must be an object; {COMPOSITION_SHAPE}', tag='structure')
    node = dict(node)
    if 'part' not in node and 'pack' in node:
        node['part'] = node.pop('pack')
    if isinstance(node.get('part'), str):
        node['part'] = {'pack': node['part']}
    if 'instance' not in node and 'id' in node:
        node['instance'] = node.pop('id')
    if 'instance' not in node and instance is not None:
        node['instance'] = instance
    if not isinstance(node.get('part'), dict) or not isinstance(node['part'].get('pack'), str):
        raise ToolError(f'{where}.part.pack must name a part pack directory; {COMPOSITION_SHAPE}', tag='structure')
    node['part'] = dict(node['part'], pack=node['part']['pack'].removesuffix('/manifest.json'))
    return node


class RobotTools(LidarTools, GraspTools):  # bound sensors are read by ars_lidar_scan (lidar.py)
    def _catalogue(self):
        catalogue = self.bridge.startup.catalogue
        if catalogue is None:
            raise ToolError('robot catalogue unavailable: the editor was started without ARS_CATALOGUE_ROOT')
        return catalogue

    def _robot_pack(self, value, argument='pack'):
        if not isinstance(value, str):
            raise ToolError(f'`{argument}` must be a string', tag='structure')
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ToolError(f'`{argument}` must be catalogue-relative or start with .agent/ (an ars_robot_* output); '
                            f'got the absolute path {value!r}', tag='structure')
        if value.startswith('.agent/'):
            return str(self._inside_agent(self._repo(), value[len('.agent/'):]))
        return value

    def _manifest_file(self, value, argument='manifest'):
        """The absolute manifest.json a robot manifest argument names: an ars_robot_compose `manifest` as returned
        (.agent/... or ${ARS_CATALOGUE_ROOT}/...), a catalogue-relative path, or its pack directory."""
        from ars.base.contracts.scene.repo import FRAMEWORK
        if isinstance(value, str) and value.startswith(FRAMEWORK + '/'):
            value = value[len(FRAMEWORK) + 1:]
        path = Path(self._robot_pack(value, argument))
        path = path if path.is_absolute() else contained(self._catalogue(), value)
        return (path if path.name == 'manifest.json' else path / 'manifest.json').resolve()

    def _robot_records(self):
        """{manifest file: {packs, check}} of the robots this session composed and checked (the draw candidates)."""
        return vars(self).setdefault('robot_records', {})

    def _agent_name(self, pack):
        """A pack as the agent names it: catalogue-relative as given, a pack in the scene's agent directory as
        .agent/<path> (never a host path: the robot draw record commits these names, GEN-06)."""
        if not Path(pack).is_absolute():
            return pack
        return '.agent/' + Path(pack).resolve().relative_to(self._agent_dir(self._repo()).resolve()).as_posix()

    def _record_composed(self, manifest, packs):
        self._robot_records()[self._manifest_file(manifest)] = dict(packs=[self._agent_name(pack) for pack in packs])

    @staticmethod
    def _draw_record(repo):
        """The run's robot draw record (the driver commits it when the run gives no robot), else None."""
        from ars.base.contracts.robots.draw import RECORD
        path = repo.root / RECORD
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None

    def _drawn_only(self, repo, instances):
        """Refuse scene robots other than the drawn one when the run draws its robot."""
        record = self._draw_record(repo)
        if record is None or not instances:
            return
        if not record['draws']:
            raise ToolError('this run draws its robot: compose and check the candidates, then call ars_scene_set_robots '
                            'with `draw` before setting robots', 'structure')
        import hashlib
        from ars.base.contracts.scene.repo import resolve_reference
        drawn = record['draws'][-1]
        wrong = [r['name'] for r in instances
                 if hashlib.sha256(resolve_reference(repo.root, r['pack']).read_bytes()).hexdigest() != drawn['pack_sha256']]
        if wrong:
            raise ToolError(f'robots {wrong} are not the drawn robot {drawn["manifest"]}; nothing was written', 'structure')

    def _candidate(self, index, record, manifest, pairs):
        """One draw candidate row, or the reason it is refused."""
        import hashlib
        from ars.world.robots.parts import draw as rules
        try:
            path = self._manifest_file(manifest)
        except ToolError as error:
            return str(error)
        seen = self._robot_records().get(path)
        if seen is None:
            return 'not composed in this session (ars_robot_compose)'
        pack_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = path.parent / 'provenance.json'
        problems = rules.home_problems(json.loads(provenance.read_bytes()) if provenance.is_file() else None)
        if problems:
            return 'parts penetrate each other at home: ' + '; '.join(problems)
        ident = rules.identity(index, seen['packs'])
        misses = rules.unmet(ident, record['requirements'])
        if misses:
            return 'misses the run requirements: ' + '; '.join(misses)
        key = repr(ident['pair'])
        if key in pairs:
            return f'same arm and end effector as {pairs[key]}'
        pairs[key] = manifest
        return dict(manifest=manifest, pack_sha256=pack_sha256, pair=ident['pair'],
                    packs=seen['packs'], identity=ident, **({'check': seen['check']} if seen.get('check') else {}))

    async def _robot_draw(self, draw):
        import asyncio
        from ars.base.contracts.validate import object_fields
        from ars.world.robots.parts import draw as rules
        from ars.world.robots.parts.index import build
        repo = self._repo()
        record = self._draw_record(repo)
        if record is None:
            raise ToolError('this run names its robots: a draw applies only when it gives none', 'structure')
        object_fields(draw, {'candidates', 'redraw_reason'}, 'draw')
        drawn = [d['manifest'] for d in record['draws']]
        if drawn:
            reason = draw.get('redraw_reason')
            if len(drawn) > 1:
                raise ToolError('the one redraw is used; keep the drawn robot', 'structure')
            if 'candidates' in draw or not isinstance(reason, str) or not reason.strip():
                raise ToolError('a redraw takes only redraw_reason: the measured check or trial the drawn robot failed and '
                                'its physical cause; it draws from the remaining candidates', 'structure')
            if len(record['candidates']) < 2:
                raise ToolError('no other candidate is left to draw', 'structure')
            chosen = rules.pick(record['seed'], record['candidates'], drawn)
            entry = dict(manifest=chosen['manifest'], pack_sha256=chosen['pack_sha256'], reason=reason.strip())
        else:
            candidates = draw.get('candidates')
            if 'redraw_reason' in draw or not isinstance(candidates, list) or not candidates:
                raise ToolError('the first draw takes candidates: the manifests ars_robot_compose returned', 'structure')
            index = await asyncio.to_thread(build, self._catalogue(), self.bridge.startup.context.cache)
            pairs = {}
            rows = [(m, self._candidate(index, record, m, pairs)) for m in candidates]
            refused = [f'{m}: {row}' for m, row in rows if isinstance(row, str)]
            if refused:
                raise ToolError('draw refused, nothing was drawn: ' + '; '.join(refused), 'structure')
            rows = [row for _, row in rows]
            available = rules.options(index, record['requirements'])
            if len(rows) < rules.needed(available):
                raise ToolError(f'{len(rows)} candidates; the catalogue offers {available} distinct arm and end effector '
                                f'pairs under the run requirements, so the draw needs {rules.needed(available)} with '
                                'different arms or end effectors', 'structure')
            record['candidates'] = rows
            chosen = rules.pick(record['seed'], rows)
            entry = dict(manifest=chosen['manifest'], pack_sha256=chosen['pack_sha256'], **({'unopposed': True} if len(rows) == 1 else {}))
        record['draws'].append(entry)

        async def prepare(repo):
            return None

        def apply(repo, context):
            (repo.root / rules.RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

        receipt = await self._scene_write('ars_scene_set_robots', 'ars_scene_set_robots', json.dumps(entry, ensure_ascii=False),
                                          prepare, apply, f'ars: robot draw {len(record["draws"])} ({entry["manifest"]})')
        chosen_row = next((c for c in record['candidates'] if c['manifest'] == entry['manifest']), {})
        bare = [c['manifest'] for c in record['candidates'] if not rules.has_end_effector(c)]
        info = dict(entry, candidates=len(record['candidates']),
                    has_end_effector=rules.has_end_effector(chosen_row),
                    end_effectors=[r['product'] for r in (chosen_row.get('identity') or {}).get('ee', ())],
                    **({'bare_candidates': bare} if bare else {}))
        return dict(receipt, draw=info)

    async def _robots(self, *arguments):
        return await self._ars('robots', *arguments, cwd=self._agent_dir(self._repo()))

    def _robot_output(self):
        root = self._agent_dir(self._repo())
        out = root / 'robots' / uuid.uuid4().hex
        out.mkdir(parents=True)
        return root, out

    async def ars_robot_part_families(self):
        result, debug = await self._robots('fixture', 'families')
        return dict(status='OK', families=result['families'], debug=debug)

    async def ars_robot_parts_search(self, query):
        from ars.world.robots.parts.index import build, query as search
        start = time.monotonic()
        try:
            index = build(self._catalogue(), self.bridge.startup.context.cache)
            result = search(index, query)
        except (ValueError, KeyError, TypeError) as error:
            raise ToolError(str(error), tag='structure') from error
        return dict(result, index_sha256=index['inputs_sha256'], elapsed_s=time.monotonic() - start)

    async def ars_robot_design_fixture(self, kind, parameters, name):
        root, out = self._robot_output()
        path = out / 'parameters.json'
        path.write_text(json.dumps(parameters), encoding='utf-8')
        result, debug = await self._robots('fixture', 'design', kind, '--parameters', path, '--out', out / 'pack', '--name', name)
        part = json.loads(Path(result['part']).read_text(encoding='utf-8'))
        part['pack'] = '.agent/' + (out / 'pack').relative_to(root).as_posix()
        return dict(status='OK', manifest=part['pack'] + '/manifest.json', part=part, debug=debug)

    async def ars_robot_compose(self, spec):
        from ars.base.contracts.robots.parts import validate_composition
        checkout = self._catalogue()
        if not isinstance(spec, dict) or not isinstance(spec.get('edges', []), list):
            raise ToolError(COMPOSITION_SHAPE, tag='structure')
        spec = dict(deepcopy(spec), edges=[dict(e) if isinstance(e, dict) else e for e in spec.get('edges', [])])
        spec['root'] = composition_node(spec.get('root'), 'root', 'robot')
        for index, edge in enumerate(spec['edges']):
            if not isinstance(edge, dict):
                raise ToolError(f'edge {index} must be an object; {COMPOSITION_SHAPE}', tag='structure')
            edge['child'] = composition_node(edge.get('child'), f'edge {index}.child')
        try:
            validate_composition(spec)
        except ValueError as error:
            raise ToolError(f'{error}; {COMPOSITION_SHAPE}', tag='structure') from None
        for node in [spec['root'], *(edge['child'] for edge in spec['edges'])]:
            node['part']['pack'] = self._robot_pack(node['part']['pack'])
        packs = [node['part']['pack'] for node in [spec['root'], *(edge['child'] for edge in spec['edges'])]]
        if not spec['edges']:
            result = self._ready_pack(packs[0])
            library = self._catalogue() / packs[0] / 'composition.json'
            if not Path(packs[0]).is_absolute() and library.is_file():  # a library robot: the parts it was composed from
                library = json.loads(library.read_text(encoding='utf-8'))
                packs = [n['part']['pack'] for n in [library['root'], *(e['child'] for e in library['edges'])]]
            self._record_composed(result['manifest'], packs)
            return result
        root, out = self._robot_output()
        path = out / 'composition.json'
        path.write_text(json.dumps(spec), encoding='utf-8')
        result, debug = await self._robots('compose-tree', path, '--repo', checkout, '--out', out / 'pack',
                                          '--source-root', checkout / 'third_party/mujoco_menagerie', '--cache-root', self.bridge.startup.context.cache)
        checks = dict(edges=[dict(parent=row['edge']['parent'], child=row['edge']['child']['instance'], checks=row['checks'])
                             for row in result['edges']])
        checks.update({key: result[key] for key in ('tree_load', 'home_contacts', 'support_checks') if key in result})
        manifest = '.agent/' + (out / 'pack/manifest.json').relative_to(root).as_posix()
        self._record_composed(manifest, packs)
        warnings = list(result.get('warnings', []))
        ee = _pack_ee_info(out / 'pack/manifest.json')
        ee_fields = {}
        if ee is not None:
            has_ee, effectors, has_arm = ee
            ee_fields = dict(has_end_effector=has_ee, end_effectors=effectors)
            if has_arm and not has_ee:
                warnings.append(BARE_ARM_NOTE)
        ee_fields.update(_mode_field(out / 'pack'))
        return dict(status='OK', manifest=manifest, assembly_id=result['assembly_id'], checks=checks, ports=[row['ports'] for row in result['edges']],
                    warnings=warnings, records=result.get('records', []), debug=debug, **ee_fields)

    def _ready_pack(self, pack):
        """A composition without edges: its root is a ready robot pack, used as it is (nothing is composed)."""
        from ars.base.contracts.scene.repo import FRAMEWORK
        from ars.world.robots.library.catalog import pack_source_root
        path = Path(pack) if Path(pack).is_absolute() else contained(self._catalogue(), pack)
        if not (path / 'manifest.json').is_file():
            from ars.world.robots.parts.spec import named_elsewhere
            raise ToolError(f'{pack!r} has no manifest.json' + (named_elsewhere(self._catalogue(), pack)
                                                                 or '; ars_robot_parts_search lists the packs'), tag='structure')
        if Path(pack).is_absolute():
            manifest = self._agent_name(path) + '/manifest.json'
        else:
            manifest = f'{FRAMEWORK}/{Path(pack).as_posix()}/manifest.json'
        warnings = ['a single ready pack is not composed: pass this manifest to ars_scene_set_robots as is']
        ee = _pack_ee_info(path / 'manifest.json')
        ee_fields = {}
        if ee is not None:
            has_ee, effectors, has_arm = ee
            ee_fields = dict(has_end_effector=has_ee, end_effectors=effectors)
            if has_arm and not has_ee:
                warnings.append(BARE_ARM_NOTE)
        ee_fields.update(_mode_field(path))
        source = pack_source_root(path / 'manifest.json', repo=self._catalogue())
        source_ref = Path(manifest).parent.as_posix() if source == path else f'{FRAMEWORK}/{source.relative_to(self._catalogue()).as_posix()}'
        return dict(status='OK', manifest=manifest, source_root=source_ref, checks={}, ports=[], records=[], warnings=warnings, **ee_fields)

    def _sensor_pack(self, value):
        """Absolute directory of a sensor pack named catalogue-relative or under .agent/."""
        path = Path(self._robot_pack(value, 'sensor'))
        if not path.is_absolute():
            path = contained(self._catalogue(), value)
        if path.name == 'manifest.json':
            path = path.parent
        if not (path / 'sensor.json').is_file() or not (path / 'manifest.json').is_file():
            raise ToolError(f'{value!r} is not a sensor pack (manifest.json + sensor.json)', tag='structure')
        return path

    @staticmethod
    def _scene_robot(scene, name):
        rows = [row for row in scene.get('robots') or [] if isinstance(row, dict) and row.get('name') == name]
        if len(rows) != 1:
            known = [r.get('name') for r in scene.get('robots') or [] if isinstance(r, dict)]
            raise ToolError(f'no scene robot {name!r}; robots: {known}', 'structure')
        if 'pack' not in rows[0] or 'source_root' not in rows[0]:
            raise ToolError('sensor bindings need a model-pack robot (pack + source_root)', 'structure')
        return rows[0]

    async def ars_robot_bind_sensor(self, robot, sensor, id, mode, pose, body=None, stream=None, range=None, designate=None,
                                    joint_ranges=None):
        import shutil
        from ars.world.robots.parts.sensors.binding import SOFT, stream_frame
        from ars.world.assets.sources import digest
        from ars.base.contracts.render.camera import CameraRig
        from ars.base.contracts.scene.repo import resolve_reference
        from ars.base.contracts.robots.sensor import BINDING_SCHEMA, binding_attachment, rig_rows, validate_binding
        from ars.world.robots.parts.sensors.pack import read_sensor_spec
        from .scene import _digest_tree
        pack = self._sensor_pack(sensor)
        try:
            spec = read_sensor_spec(pack)
        except (ValueError, KeyError, TypeError) as error:
            raise ToolError(f'sensor pack refused: {error}', 'structure') from None
        designated = []  # camera_rig rows; stream and mode names are refused here, before the robot model is built and swept
        try:
            stream_frame(spec, stream)
            if designate is not None:
                from ars.base.contracts.validate import object_fields
                object_fields(designate, {'mode', 'streams'}, 'designate')
                for name in designate.get('streams', [spec['default_stream']]):
                    if spec['streams'].get(name, {}).get('kind') == 'lidar':
                        raise ValueError(f'stream {name} is a LiDAR, not a camera row: bind it without designate; '
                                         'ars_lidar_scan reads it')
                    sensor_mode = designate.get('mode')
                    rig_rows(spec, robot=robot, binding=id, streams=[name], mode=sensor_mode)
                    designated.append(dict(id=f'{robot}_{id}_{name}', mount=dict(kind='sensor', instance=robot, sensor=id, stream=name),
                                           **({'mode': sensor_mode} if sensor_mode else {})))
        except (ValueError, KeyError, TypeError) as error:
            raise ToolError(f'{error}; nothing was checked or written', 'structure') from None
        stored = 'sensors/' + pack.name
        held = {}

        async def prepare(repo):
            scene, base = repo.scene(), repo.scene_json.parent
            row = self._scene_robot(scene, robot)
            if any(item.get('id') == id for item in row.get('sensors', [])) or any(a.get('name') == id for a in row.get('attachments', [])):
                raise ToolError(f'robot {robot!r} already has a binding or attachment named {id!r}', 'structure')
            copy = base / stored
            if copy.exists() and _digest_tree(copy) != _digest_tree(pack):
                raise ToolError(f'{stored} in the scene holds a different version of this pack; unbind its users first', 'structure')
            try:
                attachments = [{**a, 'pack': str(resolve_reference(base, a['pack']))} for a in row.get('attachments', [])]
                attachments += [binding_attachment(item, base) for item in row.get('sensors', [])]
            except (ValueError, KeyError, TypeError) as error:
                raise ToolError(f'existing robot attachments refused: {error}', 'structure') from None
            robot_pack = resolve_reference(base, row['pack'])
            request = dict(robot=dict(pack=str(robot_pack),
                                      source_root=str(resolve_reference(base, row['source_root'])), attachments=attachments),
                           sensor=dict(pack=str(pack / 'manifest.json'), pack_sha256=digest(pack / 'manifest.json'), source_root=str(pack)),
                           id=id, mode=mode, body=body, pose={k: pose[k] for k in ('position', 'quaternion', 'frame', 'relative_to') if k in pose},
                           stream=stream, range=range or {}, **({'joint_ranges': joint_ranges} if joint_ranges else {}))
            _, out = self._robot_output()
            path = out / 'bind-request.json'
            path.write_text(json.dumps(request), encoding='utf-8')
            result, debug = await self._robots('bind-check', path, '--cache-root', self.bridge.startup.context.cache)
            checks = [{k: r[k] for k in ('check', 'value', 'unit', 'threshold', 'passed', 'formula') if k in r} for r in result['rows']]
            if not result['passed']:
                failed = [r for r in checks if r['passed'] is False and r['check'] not in SOFT]
                reason = '; '.join(f"{r['check']} {r['value']:.4g} {r['unit']} ({r['formula']})" for r in failed)
                raise ToolError(json.dumps(dict(
                    status='REFUSED', reason=f'{reason}. The sensor body penetrates the robot there: move `pose` (or pick '
                    'another `body`) until the failed rows clear; nothing was written',
                    body=result['body'], failed=failed, checks=[r for r in checks if r not in failed]), ensure_ascii=False), 'structure')
            record = dict(schema=BINDING_SCHEMA, id=id, pack=stored + '/manifest.json', pack_sha256=request['sensor']['pack_sha256'],
                          source_root=stored, sensor_sha256=digest(pack / 'sensor.json'), mode=mode, body=result['body'],
                          position=result['position'], quaternion=result['quaternion'],
                          provenance=dict(source=pose['source'], level=pose['level']), **({'range': range} if range else {}))
            try:
                validate_binding(record)
                rows = designated
                cameras = list((scene.get('camera_rig') or {}).get('cameras', []))
                rig = CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=cameras + rows)).to_dict() if rows else None
            except (ValueError, KeyError, TypeError) as error:
                raise ToolError(str(error), 'structure') from None
            held.update(record=record, rig=rig, rows=rows, checks=checks, view=result.get('view'), debug=debug,
                        warnings=[f"{r['check']} {r['value']:.4g} {r['unit']}: {r['formula']}" for r in checks
                                  if r['check'] in SOFT and r['passed'] is False])
            return held

        def apply(repo, context):
            base = repo.scene_json.parent
            if not (base / stored).exists():
                shutil.copytree(pack, base / stored)
            scene = repo.scene()
            self._scene_robot(scene, robot).setdefault('sensors', []).append(context['record'])
            if context['rig'] is not None:
                scene['camera_rig'] = context['rig']
            self._write_scene(repo, scene)

        receipt = await self._scene_write('ars_robot_bind_sensor', 'ars_robot_bind_sensor',
                                          lambda c: json.dumps(dict(robot=robot, binding=c['record']), ensure_ascii=False),
                                          prepare, apply, f'ars: bind sensor {id} ({pack.name}) on {robot}')
        return dict(receipt, binding=held['record'], checks=held['checks'], view=held['view'], rig=held['rows'], debug=held['debug'],
                    **({'warnings': held['warnings']} if held['warnings'] else {}))

    async def ars_robot_unbind_sensor(self, robot, id):
        import shutil
        removed = {}

        async def prepare(repo):
            row = self._scene_robot(repo.scene(), robot)
            found = [item for item in row.get('sensors', []) if item.get('id') == id]
            if not found:
                raise ToolError(f'robot {robot!r} has no sensor binding {id!r}; bindings: {[i.get("id") for i in row.get("sensors", [])]}', 'structure')
            return found[0]

        def apply(repo, item):
            scene = repo.scene()
            row = self._scene_robot(scene, robot)
            row['sensors'] = [s for s in row['sensors'] if s.get('id') != id]
            if not row['sensors']:
                del row['sensors']
            rig = scene.get('camera_rig') or {}
            def mounted(camera):
                mount = camera['mount']
                return mount.get('instance') == robot and (
                    (mount['kind'] == 'sensor' and mount['sensor'] == id) or
                    (mount['kind'] == 'robot_site' and mount['site'].startswith(id + '__')))
            removed['cameras'] = [c['id'] for c in rig.get('cameras', []) if mounted(c)]
            if removed['cameras']:
                kept = [c for c in rig['cameras'] if not mounted(c)]
                scene['camera_rig'] = dict(rig, cameras=kept) if kept else None
            stored = item['source_root']
            users = sum(s.get('source_root') == stored for r in scene.get('robots') or [] if isinstance(r, dict) for s in r.get('sensors', []))
            if users == 0 and (repo.scene_json.parent / stored).is_dir():
                shutil.rmtree(repo.scene_json.parent / stored)
                removed['pack'] = stored
            self._write_scene(repo, scene)

        receipt = await self._scene_write('ars_robot_unbind_sensor', 'ars_robot_unbind_sensor', json.dumps(dict(robot=robot, id=id)),
                                          prepare, apply, f'ars: unbind sensor {id} from {robot}')
        return dict(receipt, removed=dict(binding=id, **removed))

    async def ars_robot_check(self, manifest, seed=0):
        path = self._manifest_file(manifest)
        static, debug = await self._robots('check', path, '--seed', seed, '--repo', self._catalogue())
        results = dict(status='OK', checks=static['checks'], pack_sha256=static['pack_sha256'], debug=dict(check=debug))
        pack = path.parent
        provenance_path = pack / 'provenance.json'
        provenance = json.loads(provenance_path.read_bytes()) if provenance_path.is_file() else {}
        if provenance.get('support'):
            results['checks'] += [dict(row, margin=row['threshold'] - row['value']) for row in provenance['tree_load']]
        import asyncio
        from ars.world.robots.parts.playtest.reports import pack_coverage
        results['collision_coverage'] = await asyncio.to_thread(pack_coverage, pack, self.bridge.startup.context.cache, repo=self._catalogue())
        from ars.world.robots.parts.checks import describe
        warnings = [describe(row) for row in results['checks'] if row.get('passed') is False]
        ee = _pack_ee_info(path)
        if ee is not None:
            has_ee, effectors, has_arm = ee
            results.update(has_end_effector=has_ee, end_effectors=effectors)
            if has_arm and not has_ee:
                warnings.append(BARE_ARM_NOTE)
        if warnings:
            results['warnings'] = warnings
        record = self._robot_records().get(path)
        if record is not None:  # a draw candidate: its check rows, as information (never a draw gate)
            import hashlib
            from ars.base.contracts.robots.draw import check_record
            record['check'] = check_record(hashlib.sha256(path.read_bytes()).hexdigest(), results['checks'])
        return results

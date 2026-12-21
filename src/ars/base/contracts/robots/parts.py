"""Robot part sidecars (`part.json`), the mechanical-standards registry and the port frame conventions.

A part is an existing robot pack plus a `part.json` sidecar (schema `ars.robot-part.v1`) that names its roles, its
mechanical ports, declared properties, exposed semantics and tags. Every numeric or textual fact is a *quantity*
`{"value", "source", "level"}` whose level is one of LEVELS; `derived` values are computed from the prepared model
(the derivation is the source), every other level needs a cited source. Values are never invented: an unknown fact is
absent, and an estimate is `inferred`. `listing` is a retail or marketplace listing (weakest cited evidence).

Ports connect parts. A `provides` port is a mating face that carries a child (an arm flange, a fixture top); an
`accepts` port is the face a part is mounted by (a gripper coupling, an arm base). Each port names a `standard`
resolved in `content/robots/standards.json` (schema `ars.robot-standards.v1`): two ports mate directly when their
standards are equal or one registry row lists the other in `mates`; otherwise an adapter bridges them.

Port frame convention (one definition, used by every composer): the frame origin is on the mating face; +Z points
away from the part through the face for a provider and into the part for an acceptor, so mated frames share origin
and +Z; +X points to the locating pin (ISO 9409-1) or the reference hole. A `provides` frame is `{"site": name}` or
`{"body": name, "position", "quaternion"}` in the part's model; an `accepts` frame defaults to the model root
(`{}`), the pose of the pack's worldbody origin, optionally offset by `position`/`quaternion` or placed in a `body`.
Quaternions are xyzw (ars.base.contracts.world_frame). Mating puts the acceptor frame onto the provider frame, turned
about +Z by (provider pin angle - acceptor pin angle + adapter yaw) and raised by the adapter thickness; a side
without a declared pin makes that yaw `inferred`.
"""
import hashlib
import json
import re
from ars.base.contracts.validate import object_fields, vector

PART_SCHEMA = 'ars.robot-part.v1'
STANDARDS_SCHEMA = 'ars.robot-standards.v1'
COMPOSITION_SCHEMA = 'ars.robot-composition.v1'
FACETS_SCHEMA = 'ars.robot-facets.v1'
COMPOSER = 'ars-compose-tree-2'
COMPOSERS = ('ars-compose-tree-1', COMPOSER)  # v1 specs are accepted and lowered by the current composer
INSTANCE = re.compile(r'^[A-Za-z][A-Za-z0-9_-]*(/[A-Za-z][A-Za-z0-9_-]*)*$')
# model: taken from the pack's own model (e.g. its flange-face site) without a separate citation.
LEVELS = ('measured', 'datasheet', 'model', 'inferred', 'designed', 'derived', 'listing')
DIRECTIONS = ('provides', 'accepts')
PORT_KINDS = ('mech.flange', 'mech.base_pattern', 'mech.fixture_top', 'mech.fixture_foot', 'mech.shoulder_socket',
              'mech.rail', 'mech.sensor_mount', 'elec.power', 'comm.bus')
# Open role vocabulary; unknown roles are allowed but these are the ones the composer and sampler recognise.
ROLES = ('arm', 'gripper', 'hand', 'suction', 'tool', 'wrist_adapter', 'tool_changer', 'spacer', 'torso', 'lifting_column',
         'pedestal', 'table_clamp', 'column', 'gantry', 'torso_frame', 'wall_mount', 'ceiling_mount', 'mobile_base',
         'mobile_base_adapter', 'legged_base', 'head', 'camera', 'sensor', 'whole_robot')
END_EFFECTOR_ROLES = frozenset({'gripper', 'hand', 'suction', 'tool'})
DRILLED = '*'  # provider standard of a designed plate drilled for the child: it adopts the acceptor's standard
TAG_KEY = re.compile(r'^(ars|x-[a-z0-9]+):[a-z0-9_.]+$')


def quantity(field, name, *, kind=None):
    """Validate a `{value, source, level}` quantity and return its value."""
    object_fields(field, {'value', 'source', 'level'}, name)
    if field.get('level') not in LEVELS:
        raise ValueError(f'{name}: level must be one of {LEVELS}')
    if not isinstance(field.get('source'), str) or not field['source'].strip():
        raise ValueError(f'{name}: a source is required')
    value = field.get('value')
    if kind is not None and not isinstance(value, kind):
        raise ValueError(f'{name}: unexpected value type')
    return value


def value(field):
    """The value of a quantity, or the bare field when it is not a quantity object."""
    return field['value'] if isinstance(field, dict) and 'value' in field else field


def _frame(frame, name, *, provider):
    object_fields(frame, {'site', 'body', 'position', 'quaternion'}, name)
    if 'site' in frame and ('body' in frame or 'position' in frame or 'quaternion' in frame):
        raise ValueError(f'{name}: a site frame takes no body or offset')
    if provider and 'site' not in frame and 'body' not in frame:
        raise ValueError(f'{name}: a provider frame names a site or a body')
    if 'position' in frame:
        vector(frame['position'], 3, name + '.position')
    if 'quaternion' in frame:
        q = vector(frame['quaternion'], 4, name + '.quaternion')
        if abs(sum(x * x for x in q) - 1) > 1e-6:
            raise ValueError(f'{name}.quaternion must be normalized (xyzw)')


def validate_part(part):
    object_fields(part, {'schema', 'pack', 'roles', 'ports', 'properties', 'exposes', 'tags', 'labels', 'controllers', 'actuator_limits', 'base'}, 'robot part')
    if part.get('schema') != PART_SCHEMA:
        raise ValueError('unsupported robot part schema')
    if not isinstance(part.get('pack'), str) or not part['pack']:
        raise ValueError('robot part: pack path required')
    roles = part.get('roles')
    if not isinstance(roles, list) or not roles or any(not isinstance(r, str) or not r for r in roles):
        raise ValueError('robot part: roles must be a nonempty list of strings')
    seen = set()
    for port in part.get('ports', []):
        object_fields(port, {'id', 'direction', 'kind', 'standard', 'frame', 'pin', 'load', 'pitch_circle_mm', 'provenance'}, 'port')
        name = f"port {port.get('id')}"
        if not isinstance(port.get('id'), str) or not port['id'] or port['id'] in seen:
            raise ValueError('port id must be a unique string')
        seen.add(port['id'])
        if port.get('direction') not in DIRECTIONS:
            raise ValueError(f'{name}: direction must be one of {DIRECTIONS}')
        if port.get('kind') not in PORT_KINDS:
            raise ValueError(f'{name}: kind must be one of {PORT_KINDS}')
        quantity(port.get('standard'), name + '.standard', kind=(str, type(None)))  # None: pattern unknown, never mates directly
        _frame(port.get('frame', {}), name + '.frame', provider=port['direction'] == 'provides')
        if 'pin' in port:
            object_fields(port['pin'], {'angle_deg'}, name + '.pin')
            quantity(port['pin']['angle_deg'], name + '.pin.angle_deg', kind=(int, float))
        for key, field in port.get('load', {}).items():
            if key not in {'payload_kg', 'moment_Nm', 'force_N'}:
                raise ValueError(f'{name}.load: unknown rating {key}')
            quantity(field, f'{name}.load.{key}', kind=(int, float))
        if 'pitch_circle_mm' in port and not quantity(port['pitch_circle_mm'], name + '.pitch_circle_mm', kind=(int, float)) > 0:
            raise ValueError(f'{name}.pitch_circle_mm must be positive')
        if 'provenance' in port:
            object_fields(port['provenance'], {'source', 'level'}, name + '.provenance')
            if port['provenance'].get('level') not in LEVELS:
                raise ValueError(f'{name}.provenance: invalid level')
    for key, field in part.get('properties', {}).items():
        quantity(field, f'property {key}')
    if 'verified_timestep_s' in part.get('properties', {}):
        step = part['properties']['verified_timestep_s']
        if step['level'] != 'measured' or isinstance(step['value'], bool) or not isinstance(step['value'], (int, float)) or not step['value'] > 0:
            raise ValueError('property verified_timestep_s: a positive measured step in seconds')
    for name, row in part.get('actuator_limits', {}).items():
        object_fields(row, {'joint', 'tendon', 'speed_unit', 'effort_unit', 'max_speed', 'max_effort', 'coordinate', 'stroke'},
                      'actuator ' + name)
        if ('joint' in row) == ('tendon' in row):
            raise ValueError('actuator limit must name one joint or tendon')
        if row.get('speed_unit') not in ('rad/s', 'm/s', 'mm/s') or row.get('effort_unit') not in ('N*m', 'N'):
            raise ValueError('actuator limit units required')
        # stroke: full travel of the coordinate the datasheet speed refers to, in the speed unit's length (e.g. a
        # gripper opening, mm), on a tendon or joint row; the control stack scales the datasheet speed onto the
        # actuator input range with it (a tendon row needs it).
        for key in ('max_speed', 'max_effort', 'stroke'):
            if key not in row and key == 'stroke':
                continue
            if not quantity(row[key], f'actuator {name}.{key}', kind=(int, float)) > 0:
                raise ValueError(f'actuator {name}.{key} must be positive')
    exposes = part.get('exposes', {})
    object_fields(exposes, {'channels', 'tcp_frames', 'home', 'mount_zones'}, 'exposes')
    for zone in exposes.get('mount_zones', []):
        object_fields(zone, {'id', 'body', 'site', 'position', 'quaternion', 'source', 'level'}, 'sensor mount zone')
        _frame({k: zone[k] for k in ('site', 'body', 'position', 'quaternion') if k in zone},
               'mount zone ' + zone['id'], provider=True)
    for frame in exposes.get('tcp_frames', []):
        object_fields(frame, {'id', 'site', 'body', 'position', 'quaternion', 'source', 'level'}, 'exposed TCP frame')
        if not isinstance(frame.get('id'), str) or not frame['id']:
            raise ValueError('exposed TCP frame needs an id')
        _frame({k: frame[k] for k in ('site', 'body', 'position', 'quaternion') if k in frame}, 'tcp frame ' + frame['id'], provider=True)
        if frame.get('level') not in LEVELS or not frame.get('source'):
            raise ValueError(f"tcp frame {frame['id']}: source and level required")
    for key, item in part.get('tags', {}).items():
        if not TAG_KEY.match(key):
            raise ValueError(f'tag key {key!r}: use ars:<name> or x-<namespace>:<name>')
        if isinstance(item, dict):
            quantity(item, 'tag ' + key)
    if any(not isinstance(label, str) for label in part.get('labels', [])):
        raise ValueError('labels must be strings')
    return part


def validate_standards(registry):
    object_fields(registry, {'schema', 'version', 'standards'}, 'standards registry')
    if registry.get('schema') != STANDARDS_SCHEMA:
        raise ValueError('unsupported standards registry schema')
    if type(registry.get('version')) is not int or registry['version'] < 1:
        raise ValueError('standards registry version must be a positive integer')
    rows = registry.get('standards')
    if not isinstance(rows, dict) or not rows:
        raise ValueError('standards registry is empty')
    for name, row in rows.items():
        object_fields(row, {'family', 'mates', 'pitch_circle_mm', 'holes', 'thread', 'pin_mm', 'pin_convention',
                            'thickness_mm', 'mass_kg', 'outer_diameter_mm', 'source', 'level', 'note'}, 'standard ' + name)
        if not row.get('family') or not row.get('source') or row.get('level') not in LEVELS:
            raise ValueError(f'standard {name}: family, source and level required')
        if 'outer_diameter_mm' in row and (isinstance(row['outer_diameter_mm'], bool) or not isinstance(row['outer_diameter_mm'], (int, float))
                                           or not row['outer_diameter_mm'] > 0):
            raise ValueError(f'standard {name}: outer_diameter_mm must be a positive number')
        for mate in row.get('mates', []):
            if mate not in rows:
                raise ValueError(f'standard {name}: unknown mate {mate}')
    return registry


def compatible(provider_standard, acceptor_standard, standards):
    """True when the two standards mate directly (equal, registered as mating, or a `*` provider drilled for the child);
    an unknown (None) child standard mates only with a drilled provider."""
    if provider_standard == DRILLED:
        return True
    if provider_standard is None or acceptor_standard is None:
        return False
    if provider_standard == acceptor_standard:
        return True
    rows = standards['standards']
    return (provider_standard in rows.get(acceptor_standard, {}).get('mates', [])
            or acceptor_standard in rows.get(provider_standard, {}).get('mates', []))


def ports_of(part, direction, kind=None):
    return [p for p in part.get('ports', []) if p['direction'] == direction and (kind is None or p['kind'] == kind)]


def _part_ref(ref, name):
    object_fields(ref, {'pack', 'sha256'}, name)
    if not isinstance(ref.get('pack'), str) or not ref['pack']:
        raise ValueError(f'{name}: pack path required')
    if 'sha256' in ref and not re.fullmatch(r'[0-9a-f]{64}', str(ref['sha256'])):
        raise ValueError(f'{name}: sha256 must be 64 hex digits')


def validate_composition(spec):
    """A rooted tree of part instances joined at named ports (`ars.robot-composition.v1`).

    `root.instance` and every edge `child.instance` are unique path-like names; each edge names a parent instance that
    was declared before it, so lowering is a sequence of pairwise attachments in edge order. Edge `params` (`offset_m`,
    `rpy_deg`: 3-vector quantities) turn the child about the provider face. `semantics.tcp_frames.<name>` is
    `{"frame": <merged TCP frame>, "through": [instances root -> tip]}`. Placement and base mode are scene data
    (the scene overlay `robots[i].placement` / `robots[i].base`), never part of a composition."""
    for key in ('placement', 'attach_to'):
        if key in spec or key in spec.get('root', {}):
            raise ValueError(f'composition {key}: placement is scene data; set it in the scene overlay robots[i].placement')
    object_fields(spec, {'schema', 'name', 'root', 'edges', 'semantics', 'checks', 'composer'}, 'robot composition')
    if spec.get('schema') != COMPOSITION_SCHEMA:
        raise ValueError('unsupported robot composition schema')
    if not isinstance(spec.get('name'), str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', spec['name']):
        raise ValueError('composition name must be a stable identifier')
    root = spec.get('root', {})
    object_fields(root, {'part', 'instance'}, 'root')
    _part_ref(root.get('part', {}), 'root.part')
    instances = []
    def declare(instance, where):
        if not isinstance(instance, str) or not INSTANCE.match(instance) or instance in instances:
            raise ValueError(f'{where}: instance must be a unique path-like identifier, got {instance!r}')
        instances.append(instance)
    declare(root.get('instance'), 'root')
    parents = {}
    edges = spec.get('edges', [])
    if not isinstance(edges, list):
        raise ValueError('edges must be a list')
    for index, edge in enumerate(edges):
        where = f'edge {index}'
        object_fields(edge, {'parent', 'port', 'child', 'child_port', 'adapter', 'yaw_offset_deg', 'params'}, where)
        if edge.get('parent') not in instances:
            raise ValueError(f'{where}: parent {edge.get("parent")!r} is not a declared instance')
        child = edge.get('child', {})
        object_fields(child, {'part', 'instance'}, where + '.child')
        _part_ref(child.get('part', {}), where + '.child.part')
        declare(child.get('instance'), where + '.child')
        parents[child['instance']] = edge['parent']
        for key in ('port', 'child_port'):
            if key in edge and (not isinstance(edge[key], str) or not edge[key]):
                raise ValueError(f'{where}: {key} must be a port id')
        if edge.get('adapter') is not None:  # reviewed adapter of the pair: {part?, params?: {name: number quantity}}
            object_fields(edge['adapter'], {'part', 'params'}, where + '.adapter')
            if 'part' in edge['adapter']:
                _part_ref(edge['adapter']['part'], where + '.adapter.part')
            if not isinstance(edge['adapter'].get('params', {}), dict):
                raise ValueError(f'{where}.adapter.params must be an object of named quantities')
            for key, field in edge['adapter'].get('params', {}).items():
                quantity(field, f'{where}.adapter.params.{key}', kind=(int, float))
        if 'yaw_offset_deg' in edge:
            quantity(edge['yaw_offset_deg'], where + '.yaw_offset_deg', kind=(int, float))
        params = edge.get('params', {})
        object_fields(params, {'offset_m', 'rpy_deg'}, where + '.params')
        for key, field in params.items():
            vector(quantity(field, f'{where}.params.{key}', kind=list), 3, f'{where}.params.{key}')
    _semantics(spec.get('semantics', {}), instances, parents)
    if spec.get('composer', COMPOSER) not in COMPOSERS:
        raise ValueError(f'composition composer must be one of {COMPOSERS}')
    return spec


def _semantics(semantics, instances, parents):
    if 'base' in semantics:
        raise ValueError('composition semantics.base: base mode is scene data; set it in the scene overlay robots[i].base')
    object_fields(semantics, {'tcp_frames'}, 'composition semantics')
    for name, frame in semantics.get('tcp_frames', {}).items():
        where = f'semantics.tcp_frames.{name}'
        object_fields(frame, {'frame', 'through'}, where)
        through = frame.get('through')
        if not isinstance(frame.get('frame'), str) or not frame['frame'] or not isinstance(through, list) or not through:
            raise ValueError(f'{where}: frame (a merged TCP frame name) and through (instances root -> tip) required')
        if any(i not in instances for i in through) or len(set(through)) != len(through):
            raise ValueError(f'{where}: through must list distinct declared instances')
        for upper, lower in zip(through, through[1:]):
            node = lower
            while node in parents and node != upper:
                node = parents[node]
            if node != upper:
                raise ValueError(f'{where}: {upper!r} is not above {lower!r} in the tree (through runs root -> tip)')


def canonical(spec):
    return json.dumps(spec, sort_keys=True, allow_nan=False, separators=(',', ':'), ensure_ascii=False)


def assembly_id(spec):
    """sha256 of the canonical composition spec as the current composer lowers it (its `composer` set to COMPOSER):
    equal spec, equal lowered model."""
    return hashlib.sha256(canonical({**validate_composition(spec), 'composer': COMPOSER}).encode('utf-8')).hexdigest()


def validate_facets(registry):
    """`content/robots/facets.json`: typed, namespaced tag facets with optional enum values or hierarchy."""
    object_fields(registry, {'schema', 'version', 'facets', 'aliases'}, 'facet registry')
    if registry.get('schema') != FACETS_SCHEMA:
        raise ValueError('unsupported facet registry schema')
    if type(registry.get('version')) is not int or registry['version'] < 1:
        raise ValueError('facet registry version must be a positive integer')
    for key, facet in registry.get('facets', {}).items():
        if not TAG_KEY.match(key) or not key.startswith('ars:'):
            raise ValueError(f'facet {key!r}: registry facets live in the ars: namespace')
        object_fields(facet, {'type', 'unit', 'values', 'hierarchy', 'open', 'derived', 'since', 'examples', 'deprecated'}, 'facet ' + key)
        if facet.get('type') not in {'string', 'integer', 'number', 'bool', 'enum', 'list<string>', 'list<enum>'}:
            raise ValueError(f'facet {key}: unknown type')
        for child, parent in facet.get('hierarchy', {}).items():
            if parent not in facet.get('hierarchy', {}) and parent not in facet.get('values', []) and '.' in child and not child.startswith(parent + '.'):
                raise ValueError(f'facet {key}: hierarchy child {child} does not extend its parent {parent}')
    for alias, target in registry.get('aliases', {}).items():
        if target not in registry.get('facets', {}):
            raise ValueError(f'alias {alias} names an unknown facet {target}')
    return registry


def facet_value_ok(facet, value):
    kind = facet['type']
    if kind == 'list<string>' or kind == 'list<enum>':
        return isinstance(value, list) and all(facet_value_ok({**facet, 'type': kind[5:-1]}, v) for v in value)
    if kind == 'string': return isinstance(value, str)
    if kind == 'integer': return type(value) is int
    if kind == 'number': return type(value) in (int, float)
    if kind == 'bool': return type(value) is bool
    known = set(facet.get('values', [])) | set(facet.get('hierarchy', {}))
    return isinstance(value, str) and (value in known or (facet.get('open', False) and any(value.startswith(k + '.') for k in known)))


def validate_tags(tags, registry, taxonomy=None):
    """Tags of a part against the facet registry: `ars:` keys must be registered and typed; `x-` keys are free."""
    facets = registry['facets']
    aliases = registry.get('aliases', {})
    for key, item in tags.items():
        if not key.startswith('ars:'):
            continue
        facet = facets.get(aliases.get(key, key))
        if facet is None:
            raise ValueError(f'tag {key} is not a registered facet')
        if not facet_value_ok(facet, value(item)):
            raise ValueError(f'tag {key}: value {value(item)!r} does not fit type {facet["type"]}')
        if facet.get('derived'):
            raise ValueError(f'tag {key} is derived; it may not be declared')
        if key in ('ars:class', 'ars:product'):
            tree = 'kind' if key == 'ars:class' else 'product'
            nodes = {node['id']: node for node in taxonomy[tree]}
            node = nodes.get(value(item))
            if node is None or (node.get('deprecated') and not node.get('alias_of')):
                raise ValueError(f'tag {key}: unknown or retired node {value(item)!r}')
    return tags


def validate_taxonomy(taxonomy):
    object_fields(taxonomy, {'schema', 'version', 'kind', 'product'}, 'taxonomy')
    if taxonomy.get('schema') != 'ars.robot-taxonomy.v1':
        raise ValueError('unsupported taxonomy schema')
    seen = set()
    for tree in ('kind', 'product'):
        nodes = {}
        for node in taxonomy[tree]:
            object_fields(node, {'id', 'parent', 'label', 'source', 'since', 'deprecated', 'alias_of'}, 'taxonomy node')
            identifier = node['id']
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError('taxonomy ids must be unique nonempty strings')
            seen.add(identifier)
            nodes[identifier] = node
        for identifier, node in nodes.items():
            parent = node['parent']
            if parent is not None and (parent not in nodes or not identifier.startswith(parent + '.')):
                raise ValueError(f'taxonomy {identifier}: id must extend an existing parent')
        for identifier, node in nodes.items():
            parent = node['parent']
            visited = {identifier}
            while parent is not None:
                if parent in visited:
                    raise ValueError(f'taxonomy {identifier}: cycle')
                visited.add(parent)
                parent = nodes[parent]['parent']
            alias = node.get('alias_of')
            if alias is not None and (alias not in nodes or nodes[alias].get('deprecated') or alias == identifier):
                raise ValueError(f'taxonomy {identifier}: alias_of must name a live node')
            if node.get('deprecated') and not alias and any(n['parent'] == identifier for n in nodes.values()):
                raise ValueError(f'taxonomy {identifier}: deprecated parent needs alias_of')
    return taxonomy


def validate_relations(relations, taxonomy):
    object_fields(relations, {'schema', 'version', 'edges'}, 'relations')
    if relations.get('schema') != 'ars.robot-relations.v1':
        raise ValueError('unsupported relations schema')
    products = {node['id'] for node in taxonomy['product']}
    for edge in relations['edges']:
        object_fields(edge, {'type', 'from', 'to', 'source', 'level'}, 'relation')
        if edge['type'] not in ('successor_of', 'replaces', 'same_optics_as', 'used_by', 'bundled_with') or (
                edge['type'] == 'used_by' and edge['to'].startswith('library:')):
            raise ValueError('relation type is derived or unknown')
        if not isinstance(edge.get('source'), str) or not edge['source'].strip():
            raise ValueError('relation source is required')
        if edge.get('level') not in LEVELS:
            raise ValueError('relation level is required')
        for key in ('from', 'to'):
            node = edge[key]
            if node in products:
                continue
            prefix, separator, identifier = node.partition(':')
            if not separator or prefix not in ('pack', 'dataset', 'library', 'standard') or not identifier or any(c.isspace() for c in identifier):
                raise ValueError(f'relation: invalid node {node!r}')
            if prefix == 'pack' and (identifier.startswith(('/', '\\')) or '\\' in identifier or ':' in identifier or '..' in identifier.split('/')):
                raise ValueError(f'relation: invalid pack node {node!r}')
    return relations

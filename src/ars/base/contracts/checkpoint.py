"""Immutable host-only checkpoint values; no engine imports."""
import hashlib
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Protocol

from ars.base.contracts import solvers


def _host_path(text):
    return PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()


def without_host_paths(value):
    """`value` with each {absolute path: digest} table as the sorted digests, and each absolute path of a file as its
    file name. An identity travels with its checkpoint and names no folder of the machine that wrote it."""
    if isinstance(value, dict):
        if value and all(map(_host_path, map(str, value))):
            return sorted(set(value.values()))
        return {k: without_host_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_host_paths(v) for v in value]
    if isinstance(value, str) and _host_path(value) and PureWindowsPath(value).suffix:
        return PureWindowsPath(value).name
    return value


CHECKPOINT_PROTOCOLS = ('operations', 'boundaries')


@dataclass(frozen=True)
class CheckpointMode:
    """enabled builds the whole-scene ledger owner. protocol 'operations' is the editor's ars.command.v2
    begin/ready barrier (every physical action inside a transaction with a C0, physical undo); 'boundaries'
    keeps ars.command.v1 commands unchanged and only captures or restores at a paused command boundary
    (checkpoint_save/checkpoint_restore), as segment trials need."""
    enabled: bool = False
    protocol: str = 'operations'

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('checkpoint mode must be boolean')
        if self.protocol not in CHECKPOINT_PROTOCOLS:
            raise ValueError('checkpoint protocol must be operations or boundaries')

    @classmethod
    def parse(cls, value):
        """False/True/'boundaries' (the CLI and process arguments) to a mode."""
        if value == 'boundaries':
            return cls(True, 'boundaries')
        return cls(value)

    @property
    def barrier(self):
        """Physical actions require an operation transaction's ready checkpoint."""
        return self.enabled and self.protocol == 'operations'

    @property
    def value(self):
        """The argument form parse() accepts."""
        return 'boundaries' if self.enabled and self.protocol == 'boundaries' else self.enabled


@dataclass(frozen=True)
class Field:
    """One named array. The name is namespaced: '<provider namespace>.<rest>'."""
    name: str
    shape: tuple[int, ...]
    dtype: str
    data: bytes

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or type(self.shape) is not tuple
                or any(type(n) is not int or n < 0 for n in self.shape)
                or type(self.dtype) is not str or not self.dtype or type(self.data) is not bytes):
            raise ValueError('checkpoint fields require immutable typed host values')

    @property
    def namespace(self):
        return self.name.split('.', 1)[0]


@dataclass(frozen=True)
class ProviderEntry:
    """A provider's part of a checkpoint: its namespace, field-layout version, guard digest (sha256 of its
    identity()) and the names of its fields that hold UTF-8 JSON in uint8."""
    namespace: str
    version: str
    guard_sha256: str
    json_fields: tuple[str, ...] = ()

    def __post_init__(self):
        if (type(self.namespace) is not str or not self.namespace or '.' in self.namespace
                or type(self.version) is not str or not self.version
                or type(self.guard_sha256) is not str or len(self.guard_sha256) != 64
                or type(self.json_fields) is not tuple
                or any(type(n) is not str or not n.startswith(self.namespace + '.') for n in self.json_fields)):
            raise ValueError('invalid checkpoint provider entry')


@dataclass(frozen=True)
class SceneCheckpoint:
    """Whole-scene state (format v3). identity is the canonical identity JSON; fields are grouped by provider in
    registration order and every field name starts with one of the providers' namespaces."""
    identity: str
    step: int
    fields: tuple[Field, ...]
    providers: tuple[ProviderEntry, ...]

    def __post_init__(self):
        if (type(self.identity) is not str or not self.identity or type(self.step) is not int or self.step < 0
                or type(self.fields) is not tuple or any(type(f) is not Field for f in self.fields)
                or len({f.name for f in self.fields}) != len(self.fields)
                or type(self.providers) is not tuple or any(type(p) is not ProviderEntry for p in self.providers)
                or len({p.namespace for p in self.providers}) != len(self.providers)):
            raise ValueError('invalid immutable scene checkpoint envelope')
        namespaces = {p.namespace for p in self.providers}
        stray = sorted({f.name for f in self.fields if f.namespace not in namespaces})
        if stray:
            raise ValueError('checkpoint fields outside every provider namespace: ' + ','.join(stray))

    @property
    def nbytes(self):
        return sum(len(field.data) for field in self.fields)

    @property
    def identity_sha256(self):
        return hashlib.sha256(self.identity.encode('utf-8')).hexdigest()

    def provider_fields(self, namespace):
        """{name: Field} of one provider."""
        return {f.name: f for f in self.fields if f.namespace == namespace}


class CheckpointProvider(Protocol):
    """One state owner of a whole-scene checkpoint (format v3).

    The composer calls them in registration order; restore order is that order. Every captured field name starts
    with f'{namespace}.'; names in json_fields hold UTF-8 JSON as uint8. identity() is the narrow guard (source
    pins, fixed parameters, layout): the composer hashes it into ProviderEntry.guard_sha256 and the checkpoint
    identity, so a checkpoint restores only into a provider with the same version and guard. Optional
    model_writes() -> {model field: rows}: model rows the scene rewrites at run time whose values this provider saves;
    the composer leaves them out of the fixed-model digest and refuses a declared run-time write no provider owns."""
    namespace: str
    version: str
    json_fields: frozenset

    def identity(self) -> dict: ...
    def check_live(self) -> None: ...
    def capture(self) -> tuple: ...                     # tuple[Field, ...]
    def validate(self, fields: dict, step: int) -> None: ...   # {name: Field} of this namespace; no mutation
    def restore(self, fields: dict, step: int) -> None: ...


class CheckpointLayoutError(ValueError):
    """The checkpoint's provider set, a provider version or a provider guard differs from the live scene."""


KEEP_MODES = ('none', 'referenced', 'all')


MAX_METADATA_BYTES = 1024 * 1024
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024
MAX_RETAINED_BYTES = 256 * 1024 * 1024
MAX_DISK_BYTES = 1024 * 1024 * 1024


# Capability admission is structural. Snapshot compatibility still uses digests.
CAPABILITY_SCHEMA = 'ars.checkpoint-capabilities.v1'


def _curved_rod(rod):
    if not rod.nodes:
        return False
    first, last = rod.nodes[0], rod.nodes[-1]
    axis = tuple(b-a for a,b in zip(first,last))
    length2 = sum(v*v for v in axis)
    if length2 == 0:
        return True
    for point in rod.nodes[1:-1]:
        delta = tuple(b-a for a,b in zip(first,point))
        projection = sum(a*b for a,b in zip(delta,axis)) / length2
        if sum((d-projection*a)**2 for d,a in zip(delta,axis)) > 1e-20 * length2:
            return True
    return False


def assess_configuration(config, *, device, use_cuda_graph, num_worlds):
    """Preflight only; a built owner must additionally close its actual ledger. Guards and blocked entries come from
    the solver rows (base.contracts.solvers checkpoint)."""
    issues = []
    required_guards = []
    def block(code, owner, field, reason):
        issues.append(dict(code=code, owner=owner, field=field, reason=reason))
    primary = solvers.primary(config)
    if config.particles:
        required_guards.append(solvers.PBF.checkpoint['guard'])
    device = str(device)
    # Preflight recognizes device syntax only; Warp resolves availability and
    # the built owner verifies the actual device, layout and graph.
    ordinal = device.removeprefix('cuda:')
    is_cuda = device == 'cuda' or (device.startswith('cuda:') and ordinal.isascii() and ordinal.isdecimal())
    if device != 'cpu' and not is_cuda:
        block('BLOCKED_MODE', 'execution', 'device', 'adapter requires CPU or a CUDA device')
    if use_cuda_graph and not is_cuda:
        block('BLOCKED_MODE', 'execution', 'graph', 'actual CUDA graph is required; CPU cannot satisfy graph')
    if num_worlds is not None:
        if (type(num_worlds) is not int or num_worlds < 1 or 'checkpoint_worlds' not in primary.features
                or config.model_robots or config.cloths or config.softs or config.rods
                or config.host or config.one_way or config.self_contact):
            block(*solvers.XPBD.checkpoint['worlds_blocked'])
        else:
            required_guards.append(primary.checkpoint['worlds_guard'])
    if primary is solvers.MUJOCO and (device != 'cpu' or use_cuda_graph):
        if is_cuda:
            # Configuration cannot certify live device state. The actual owner
            # must verify this guard before initial capture or ready publication.
            required_guards.append(primary.checkpoint['cuda_guard'])
        else:
            block(*primary.checkpoint['device_blocked'])
    one_way = solvers.ONE_WAY.checkpoint
    one_way_particles = bool(config.one_way and 'one_way' in primary.attaches
        and (config.cloths or config.softs) and not config.host and not config.rods and not config.self_contact)
    if config.one_way:
        if one_way_particles:
            required_guards.append(one_way['guard'])
        else:
            block(*one_way['blocked'])
    vbd = solvers.VBD.checkpoint
    pure_particles = (primary is solvers.VBD and not config.bodies and not config.robots
        and not config.model_robots and not config.rods)
    self_contact_particles = (pure_particles and not config.host and not config.one_way
        and bool(config.cloths or config.softs))
    if config.self_contact:
        if self_contact_particles:
            required_guards.append(vbd['self_contact_guard'])
        else:
            block(*vbd['self_contact_blocked'])
    if config.host:
        host, entries = config.host, solvers.HOST.checkpoint
        required_guards.append(entries['guard'])
        if 'host' not in primary.attaches or len(config.softs) != 1 or config.cloths or config.rods:
            block(*entries['actor_blocked'])
        if host.feedback in ('contact_points', 'contact_impulse') or host.exchange_substeps is not None:
            required_guards.append(entries['exchange_guard'])
        if use_cuda_graph and ((host.feedback == 'contact_impulse' and host.exchange_substeps is None)
                or (host.feedback != 'contact_impulse' and host.exchange_substeps is not None)):
            block(*entries['graph_blocked'])
        if host.threads != 1:
            block(*entries['threads_blocked'])
        if any(actor.fixed_sets for actor in config.softs):
            required_guards.append(entries['permanent_guard'])
    elif config.fba is not None:
        required_guards.append(solvers.FBA.checkpoint['guard'])
        if use_cuda_graph or num_worlds is not None:
            block(*solvers.FBA.checkpoint['blocked'])
    else:
        if 'checkpoint' not in primary.features:
            block(*primary.checkpoint.get('blocked', solvers.CHECKPOINT_BLOCKS['checkpoint']))
        if config.cloths or config.softs:
            if one_way_particles:
                required_guards.append(one_way['particles_guard'])
            elif pure_particles and (not config.self_contact or self_contact_particles):
                required_guards.append(primary.checkpoint['particles_guard'])
            else:
                block(*solvers.CHECKPOINT_BLOCKS['particles'])
    if config.cloth_coupling != 'one_way':
        block(*one_way['net_force_blocked'])
    iteration = solvers.ITERATIONS.get(config.vbd_backend)
    if iteration is not None and 'blocked' in iteration.checkpoint:
        block(*iteration.checkpoint['blocked'])
    if (primary is solvers.VBD and device.startswith('cuda')
            and any(_curved_rod(rod) for rod in config.rods)):
        block(*primary.checkpoint['curved_rod_cuda_blocked'])
    return dict(schema=CAPABILITY_SCHEMA, phase='configuration_preflight',
                component_contract='ars.fixed-scene.v2', issues=issues, required_guards=required_guards,
                complete=False, state='BLOCKED' if issues else 'REQUIRES_BUILT_LEDGER',
                mode=dict(device=device, requested_graph=bool(use_cuda_graph), actual_graph=None),
                limits=dict(worlds=1, checkpoint_bytes=MAX_CHECKPOINT_BYTES,
                            retained_bytes=MAX_RETAINED_BYTES, disk_bytes=MAX_DISK_BYTES),
                qualification=dict(status='NOT_EVALUATED', evidence=[],
                    unknown=['candidate-specific numerical stability', 'scale', 'performance', 'lifecycle', 'deployment']))


def validate_profile(config, *, device, use_cuda_graph, num_worlds):
    """Compatibility entry point for structural preflight, never a SHA allowlist."""
    result = assess_configuration(config, device=device, use_cuda_graph=use_cuda_graph, num_worlds=num_worlds)
    if result['issues']:
        raise ValueError('; '.join(f"{i['code']}: {i['owner']}.{i['field']}: {i['reason']}" for i in result['issues']))

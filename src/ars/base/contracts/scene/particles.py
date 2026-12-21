"""Particle (granular/liquid) entities of a MuJoCo scene: fills, options, surface fluids and excluded combinations."""
from dataclasses import dataclass, fields
from ars.base.contracts.validate import identifier, number, object_fields, vector
from ars.base.contracts import solvers


@dataclass(frozen=True)
class Emitter:
    pos: tuple
    radius_m: float
    flow_ml_s: float | None = None
    body: str | None = None
    quaternion: tuple = (0., 0., 0., 1.)
    joints: tuple = ()
    closed: float = 0.
    full: float = .005
    target: tuple | None = None
    target_body: str | None = None
    sink_at_target: bool = False
    granular_spout_half_angle_deg: float = 0.

    squeeze_shell: str | None = None
    capped: bool = False

    def __post_init__(self):
        number(self.radius_m, 'radius_m', positive=True)
        if not 0 <= number(self.granular_spout_half_angle_deg, 'granular_spout_half_angle_deg') < 90:
            raise ValueError('granular spout half-angle must be in [0, 90) degrees')
        if self.squeeze_shell is None:
            number(self.flow_ml_s, 'flow_ml_s', positive=True)
        elif self.flow_ml_s is not None or self.joints or self.body:
            raise ValueError('squeeze shell supplies nozzle pose and flow')
        object.__setattr__(self, 'pos', vector(self.pos, 3, 'pos'))
        q = vector(self.quaternion, 4, 'quaternion')
        if abs(sum(v*v for v in q)-1.) > 1.e-5:
            raise ValueError('emitter quaternion must have unit length')
        object.__setattr__(self, 'quaternion', q)
        if not isinstance(self.joints, (tuple, list)) or len(self.joints) > 2:
            raise ValueError('emitter accepts up to two pressure joints')
        object.__setattr__(self, 'joints', tuple(self.joints))
        if number(self.full, 'full') == number(self.closed, 'closed'):
            raise ValueError('emitter requires distinct closed and full travel')
        if type(self.sink_at_target) is not bool or (self.sink_at_target and self.target is None):
            raise ValueError('sink_at_target requires a boolean and a target box')
        if self.target is not None:
            lo, hi = (vector(v, 3, 'target') for v in self.target)
            if any(a >= b for a, b in zip(lo, hi)):
                raise ValueError('emitter target must have positive extent')
            object.__setattr__(self, 'target', (lo, hi))


@dataclass(frozen=True)
class ParticleFill:
    volume_ml: float
    container: str | None = None
    region: tuple | None = None
    emitter: Emitter | None = None
    parked: bool = False
    release_body: str | None = None

    @property
    def exact_volume(self):
        return self.release_body is not None

    @property
    def deferred(self):
        return self.emitter is not None or self.release_body is not None

    def __post_init__(self):
        number(self.volume_ml, 'volume_ml', positive=True)
        if sum(v is not None for v in (self.container, self.region, self.emitter)) + int(self.parked) != 1:
            raise ValueError('particle fill requires exactly one container, region, emitter or parked pool')
        if self.container is not None and (not isinstance(self.container, str) or not self.container):
            raise ValueError('particle container requires a body name')
        if self.release_body is not None and (not self.release_body or self.region is None):
            raise ValueError('release_body requires a body name and a body-local fill region')
        if self.region is not None:
            if len(self.region) != 2:
                raise ValueError('particle fill region requires two corners')
            lo, hi = (vector(v, 3, 'region') for v in self.region)
            if any(a >= b for a, b in zip(lo, hi)):
                raise ValueError('particle fill region must have positive extent')
            object.__setattr__(self, 'region', (lo, hi))


@dataclass(frozen=True)
class FilledShell:
    size: tuple
    position: tuple
    shell: str = "canvas"
    contents: str = "beads"
    shape: str = "chair"
    opening: str = "sealed"
    cells: int = 12
    proxy_stiffness: float = 18000.
    load_relaxation: float = .08
    power = property(lambda self: {"round": 2., "chair": 3., "sack": 5.}[self.shape])
    fill_fraction: float = 1.
    fabric: float = .6
    firmness: float | None = None
    bead_friction: float | None = None
    mass: float = 8.4
    container = None
    emitter = None
    exact_volume = False
    deferred = False
    release_body = None

    def __post_init__(self):
        if type(self.cells) is not int or self.cells < 4:
            raise ValueError("filled shell needs at least four cells per side")
        if self.shell not in ('canvas','nylon','cotton','jute','film','latex') or self.shape not in ('chair','sack','round'):
            raise ValueError('unknown shell fabric or shape')
        if self.opening != 'sealed' or self.contents not in ('beads','rice','beans','sand','flour'):
            raise ValueError('expected a sealed granular fill')
        for key in ('size', 'position'):
            object.__setattr__(self, key, vector(getattr(self, key), 3, key))
        for value in self.size:
            number(value, 'size', positive=True)
        for key in ('fill_fraction', 'fabric', 'firmness', 'bead_friction', 'mass'):
            if getattr(self, key) is not None:
                number(getattr(self, key), key, positive=True)
        number(self.proxy_stiffness, "proxy_stiffness", positive=True)
        number(self.load_relaxation, "load_relaxation", positive=True)
        if self.load_relaxation > 1:
            raise ValueError("load_relaxation exceeds one")
        if self.fill_fraction > 1:
            raise ValueError('fill_fraction exceeds capacity')

    @property
    def volume_ml(self):
        import math
        x, y, z = self.size
        p = self.power
        return 1e6*x*y*z*self.fill_fraction*math.gamma(1+1/p)**3/math.gamma(1+3/p)


@dataclass(frozen=True)
class WaterPhase:
    heat_w: float
    surface_m_s: float
    temperature_c: float = 20.

    def __post_init__(self):
        number(self.heat_w, 'heat_w', nonnegative=True)
        number(self.surface_m_s, 'surface_m_s', nonnegative=True)
        number(self.temperature_c, 'temperature_c')


@dataclass(frozen=True)
class ParticleEntity:
    """iterations: constraint (PBF) or stress (MPM) sweeps per particle substep instead of the material's own number;
    fewer are faster and let water compress a little more and a firm solid flow a little less exactly."""
    name: str
    material: str
    fill: ParticleFill | FilledShell
    color: tuple | None = None
    spacing_m: float | None = None
    max_age_s: float | None = None
    phase_change: WaterPhase | None = None
    iterations: int | None = None

    @property
    def uses_lifecycle_extension(self):
        return self.phase_change is not None

    def __post_init__(self):
        identifier(self.name)
        if self.material == "beanbag":
            object.__setattr__(self, "material", "filled_shell")
        if (self.material == "filled_shell") != isinstance(self.fill, FilledShell):
            raise ValueError('filled_shell requires a FilledShell fill')
        if self.spacing_m is not None:
            number(self.spacing_m, 'spacing_m', positive=True)
        if self.color is not None:
            object.__setattr__(self, 'color', vector(self.color, 3, 'color'))
        if self.phase_change is not None and self.material != 'water':
            raise ValueError('phase_change requires PBF water')
        if self.max_age_s is not None:
            number(self.max_age_s, 'max_age_s', positive=True)
        if self.iterations is not None and (type(self.iterations) is not int or not 1 <= self.iterations <= 2000):
            raise ValueError('iterations must be an integer in 1..2000')


SINK_KINDS = ('drain', 'absorb')


@dataclass(frozen=True)
class ParticleSink:
    """Region or body that consumes active liquid particles (drain, sponge, or cloth_uipc towel)."""
    name: str
    kind: str = 'drain'
    body: str | None = None
    region: tuple | None = None
    capacity_ml: float | None = None
    rate: float | None = None
    contact_radius_m: float | None = None
    materials: tuple = ()

    def __post_init__(self):
        identifier(self.name)
        if self.kind not in SINK_KINDS:
            raise ValueError(f"particle_sink.kind must be one of {', '.join(SINK_KINDS)}")
        if self.body is None and self.region is None:
            raise ValueError('particle_sink requires body and/or region')
        if self.body is not None and (not isinstance(self.body, str) or not self.body):
            raise ValueError('particle_sink.body requires a body or cloth name')
        if self.region is not None:
            if len(self.region) != 2:
                raise ValueError('particle_sink.region requires two corners')
            lo, hi = (vector(v, 3, 'region') for v in self.region)
            if any(a >= b for a, b in zip(lo, hi)):
                raise ValueError('particle_sink.region must have positive extent')
            object.__setattr__(self, 'region', (lo, hi))
        if self.capacity_ml is not None:
            number(self.capacity_ml, 'capacity_ml', positive=True)
        if self.rate is not None:
            number(self.rate, 'rate', positive=True)
        if self.contact_radius_m is not None:
            number(self.contact_radius_m, 'contact_radius_m', positive=True)
        if not isinstance(self.materials, (list, tuple)) or not all(isinstance(m, str) and m for m in self.materials):
            raise ValueError('particle_sink.materials requires material or entity names')
        object.__setattr__(self, 'materials', tuple(self.materials))


@dataclass(frozen=True)
class SurfaceFluid:
    """2D free-surface advection layer inside a container cavity that absorbs incoming PBF liquid particles.

    Models shallow surface transport (2D incompressible velocity with radial foam divergence + clamped MacCormack dye)
    and pour-height float-vs-submerge gating (logistic on downward impact speed around ``v_crit_mps``). Defaults match
    crema + steamed microfoam (linear RGB). A parked PBF spill_pool enables moving-cup slosh and rim outflow.
    """
    name: str
    container: str
    initial_ml: float = 60.0
    vel_n: int = 128
    dye_n: int = 256
    v_crit_mps: float = 0.96
    v_width_mps: float = 0.055
    base_color: tuple = (0.165, 0.068, 0.019)
    mixed_color: tuple = (0.210, 0.088, 0.025)
    rim_color: tuple = (0.055, 0.020, 0.006)
    surface_color: tuple = (0.960, 0.935, 0.885)
    spread_gain: float = 0.88
    sub_spread_gain: float = 0.14
    drag_rate: float = 1.65
    dep_gain: float = 2.60
    jet_radius_m: float = 0.0055
    layer_thickness_m: float = 0.0020
    sor_iterations: int = 40
    source_materials: tuple = ()
    base_materials: tuple = ()
    surface_materials: tuple = ()
    spill_pool: str | None = None

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.container, str) or not self.container:
            raise ValueError('surface_fluid.container requires a body name')
        number(self.initial_ml, 'initial_ml', nonnegative=True)
        if type(self.vel_n) is not int or not 16 <= self.vel_n <= 256:
            raise ValueError('surface_fluid.vel_n must be in 16..256')
        if type(self.dye_n) is not int or not 16 <= self.dye_n <= 512:
            raise ValueError('surface_fluid.dye_n must be in 16..512')
        number(self.v_crit_mps, 'v_crit_mps', positive=True)
        number(self.v_width_mps, 'v_width_mps', positive=True)
        for cname in ('base_color', 'mixed_color', 'rim_color', 'surface_color'):
            rgb = vector(getattr(self, cname), 3, cname)
            if any(c < 0.0 or c > 1.0 for c in rgb):
                raise ValueError(f'surface_fluid.{cname} components must be in [0, 1]')
            object.__setattr__(self, cname, rgb)
        number(self.spread_gain, 'spread_gain', nonnegative=True)
        number(self.sub_spread_gain, 'sub_spread_gain', nonnegative=True)
        number(self.drag_rate, 'drag_rate', nonnegative=True)
        number(self.dep_gain, 'dep_gain', nonnegative=True)
        number(self.jet_radius_m, 'jet_radius_m', positive=True)
        number(self.layer_thickness_m, 'layer_thickness_m', positive=True)
        if type(self.sor_iterations) is not int or not 1 <= self.sor_iterations <= 200:
            raise ValueError('surface_fluid.sor_iterations must be in 1..200')
        for fname in ('source_materials', 'base_materials', 'surface_materials'):
            val = getattr(self, fname)
            if not isinstance(val, (list, tuple)) or not all(isinstance(m, str) and m for m in val):
                raise ValueError(f'surface_fluid.{fname} requires material or entity names')
            object.__setattr__(self, fname, tuple(val))
        if set(self.base_materials) & set(self.surface_materials):
            raise ValueError('surface_fluid.base_materials and surface_materials must not overlap')


PARTICLE_COUPLINGS = ('one_way', 'two_way')


@dataclass(frozen=True)
class ParticleOptions:
    """coupling 'one_way' (default): rigid bodies move the particles, the particles never push back. 'two_way': the
    particle contact impulses of one rigid step return to the bodies as forces in the next one, so a cup feels its
    water and a box rests on sand. surface_fluids: optional 2D free-surface advection layers inside
    containers that absorb incoming PBF liquid particles."""
    containers: tuple = ()
    max_particles: int = 20000
    min_rtf: float = .3
    max_speed_mps: float | None = None
    coupling: str = 'one_way'
    surface_fluids: tuple = ()
    sinks: tuple = ()

    def __post_init__(self):
        if not isinstance(self.containers, (list, tuple)) or not all(isinstance(v, str) and v for v in self.containers):
            raise ValueError('particle_options.containers requires body names')
        object.__setattr__(self, 'containers', tuple(self.containers))
        if type(self.max_particles) is not int or not 1 <= self.max_particles <= 200000:
            raise ValueError('max_particles must be in 1..200000')
        number(self.min_rtf, 'min_rtf', positive=True)
        if self.max_speed_mps is not None:
            number(self.max_speed_mps, 'max_speed_mps', positive=True)
        if self.coupling not in PARTICLE_COUPLINGS:
            raise ValueError(f"particle_options.coupling must be one of {', '.join(PARTICLE_COUPLINGS)}")
        if not isinstance(self.surface_fluids, (list, tuple)) or not all(isinstance(s, SurfaceFluid) for s in self.surface_fluids):
            raise ValueError('particle_options.surface_fluids requires SurfaceFluid items')
        object.__setattr__(self, 'surface_fluids', tuple(self.surface_fluids))
        names = [s.name for s in self.surface_fluids]
        if len(names) != len(set(names)):
            raise ValueError('surface_fluids names must be unique')
        ctrs = [s.container for s in self.surface_fluids]
        if len(ctrs) != len(set(ctrs)):
            raise ValueError('surface_fluids containers must be unique')
        if not isinstance(self.sinks, (list, tuple)) or not all(isinstance(s, ParticleSink) for s in self.sinks):
            raise ValueError('particle_options.sinks requires ParticleSink items')
        object.__setattr__(self, 'sinks', tuple(self.sinks))
        sink_names = [s.name for s in self.sinks]
        if len(sink_names) != len(set(sink_names)):
            raise ValueError('particle_options.sinks names must be unique')


def check_particles(scene):
    if scene.particles:
        if not all(isinstance(entity, ParticleEntity) for entity in scene.particles):
            raise ValueError('invalid particles')
        object.__setattr__(scene, 'particles', tuple(scene.particles))
        for entity in scene.particles:
            nozzle = entity.fill.emitter
            if nozzle and nozzle.squeeze_shell:
                cloth = scene.cloth_uipc
                if not cloth or nozzle.squeeze_shell not in {c.name for c in cloth.cloths} or nozzle.squeeze_shell == cloth.liquid_shell:
                    raise ValueError('squeeze_shell must name a one-way cloth_uipc surface')
        solvers.check_pbf(scene)
        if scene.particle_options is None:
            object.__setattr__(scene, 'particle_options', ParticleOptions())
        elif not isinstance(scene.particle_options, ParticleOptions):
            raise ValueError('invalid particle_options')
        if scene.cuttables:
            from ars.base.contracts.scene.cloth_uipc import PBF_LIQUID_MATERIALS
            if any(e.material not in PBF_LIQUID_MATERIALS for e in scene.particles):
                raise ValueError('rigid cutting supports PBF water and milk; MPM contact history cannot span a split')
            hosts = set(scene.particle_options.containers)
            hosts.update(s.container for s in scene.particle_options.surface_fluids)
            for entity in scene.particles:
                hosts.add(entity.fill.container)
                if emitter := entity.fill.emitter:
                    hosts.update((emitter.body, emitter.target_body))
            if hosts.intersection(c.name for c in scene.cuttables):
                raise ValueError('a particle container or emitter attachment cannot itself be cut')
        pools = [s.spill_pool for s in scene.particle_options.surface_fluids if s.spill_pool]
        if sorted(pools) != sorted(e.name for e in scene.particles if getattr(e.fill, 'parked', False)):
            raise ValueError('each parked particle pool must belong to one surface fluid')
        if any(isinstance(e.fill, FilledShell) for e in scene.particles):
            if len(scene.particles) != 1 or scene.particle_options.coupling != 'two_way':
                raise ValueError('filled_shell requires a single two_way particle entity')
    elif scene.particle_options is not None:
        raise ValueError('particle_options requires particles')


def parse_particles(data):
    if 'particles' in data:
        if not isinstance(data['particles'], (list, tuple)):
            raise ValueError('particles must be a list')
        entities = []
        for row in data['particles']:
            object_fields(row, (f.name for f in fields(ParticleEntity)), 'particle entity')
            fill = row.get('fill')
            shape = FilledShell if row.get("material") in ("filled_shell", "beanbag") else ParticleFill
            object_fields(fill, (f.name for f in fields(shape)), 'particle fill')
            try:
                if shape is ParticleFill and fill.get('emitter') is not None:
                    nozzle = fill['emitter']
                    object_fields(nozzle, (f.name for f in fields(Emitter)), 'emitter')
                    fill = {**fill, 'emitter': Emitter(**nozzle)}
                if row.get('phase_change') is not None:
                    row = {**row, 'phase_change': WaterPhase(**row['phase_change'])}
                entities.append(ParticleEntity(**{**row, 'fill': shape(**fill)}))
            except TypeError as exc:
                raise ValueError(f'particle entity: {exc}') from exc
        data = {**data, 'particles': tuple(entities)}
    if data.get('particle_options') is not None:
        opts = data['particle_options']
        object_fields(opts, (f.name for f in fields(ParticleOptions)), 'particle_options')
        if opts.get('surface_fluids') is not None:
            raw_sf = opts['surface_fluids']
            if not isinstance(raw_sf, (list, tuple)):
                raise ValueError('particle_options.surface_fluids must be a list')
            sfs = []
            for row in raw_sf:
                object_fields(row, (f.name for f in fields(SurfaceFluid)), 'surface_fluid')
                try:
                    sfs.append(SurfaceFluid(**row))
                except TypeError as exc:
                    raise ValueError(f'surface_fluid: {exc}') from exc
            opts = {**opts, 'surface_fluids': tuple(sfs)}
        if opts.get('sinks') is not None:
            raw_sinks = opts['sinks']
            if not isinstance(raw_sinks, (list, tuple)):
                raise ValueError('particle_options.sinks must be a list')
            sinks = []
            for row in raw_sinks:
                object_fields(row, (f.name for f in fields(ParticleSink)), 'particle_sink')
                try:
                    sinks.append(ParticleSink(**row))
                except TypeError as exc:
                    raise ValueError(f'particle_sink: {exc}') from exc
            opts = {**opts, 'sinks': tuple(sinks)}
        data = {**data, 'particle_options': ParticleOptions(**opts)}
    return data

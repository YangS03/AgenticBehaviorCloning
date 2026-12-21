"""Solver settings of a scene (MuJoCo, Host, OneWay). The solver/coupler combinations it may declare are the rows of
ars.base.contracts.solvers."""
from dataclasses import dataclass, fields
from ars.base.contracts.scene.deformables import SelfContactConfig
from ars.base.contracts.validate import number, object_fields, vector


# MuJoCo angular friction coefficients are lengths in metres.
FREE_CONTACT_DIM = 6
FREE_ANGULAR_FRICTION = (.005, .0004)


@dataclass(frozen=True)
class HostConfig:
    substeps: int = 4
    feedback: str = "auto"
    torque_max: float | None = None
    exchange_substeps: int | None = None
    threads: int = 1
    alpha: float = .35
    dv_max: float = .5
    young: float | None = None
    poisson: float = .3
    thickness: float = .002
    stiffness_damping: float = .001
    contact_penalty: float = 8e7
    friction: float = .9
    contact_padding: float = .002
    friction_falloff: float | None = None
    stress_free: tuple[tuple[float,float,float],...] | str | None = None

    def __post_init__(self):
        if type(self.substeps) is not int or self.substeps<1:raise ValueError("host.substeps must be positive")
        if type(self.threads) is not int or self.threads<1:raise ValueError("host.threads must be positive")
        if self.feedback not in ("auto","off","contact_points","contact_impulse"):raise ValueError("invalid host.feedback")
        if self.feedback in ("contact_points","contact_impulse"):
            number(self.torque_max,"host.torque_max",positive=True)
        elif self.torque_max is not None:raise ValueError("host.torque_max requires point feedback")
        for key in ("alpha","dv_max","thickness","contact_penalty"):number(getattr(self,key),key,positive=True)
        if self.exchange_substeps is not None:
            if self.feedback!='contact_impulse' or type(self.exchange_substeps) is not int or self.exchange_substeps<1:
                raise ValueError('host.exchange_substeps requires contact_impulse and a positive integer')
            if self.alpha!=1.:raise ValueError('interval exchange requires explicit alpha=1; time-constant filtering is not qualified')
        if self.alpha>1:raise ValueError("host.alpha must be <=1")
        for key in ("stiffness_damping","friction","contact_padding"):number(getattr(self,key),key,nonnegative=True)
        if self.friction_falloff is not None:number(self.friction_falloff,"host.friction_falloff",positive=True)
        if self.young is not None:number(self.young,"host.young",positive=True)
        number(self.poisson,"host.poisson")
        if not -1<self.poisson<.5:raise ValueError("invalid host.poisson")
        if self.stress_free is not None and self.stress_free!="straight":
            if not isinstance(self.stress_free,(tuple,list)):raise ValueError("invalid host.stress_free")
            object.__setattr__(self,"stress_free",tuple(vector(p,3,"stress_free") for p in self.stress_free))


@dataclass(frozen=True)
class OneWayConfig:
    full_surface: bool = True
    soft_contact_margin: float = .01
    soft_iterations: int = 8

    def __post_init__(self):
        if type(self.full_surface) is not bool:raise ValueError("one_way.full_surface must be boolean")
        number(self.soft_contact_margin,"one_way.soft_contact_margin",nonnegative=True)
        if type(self.soft_iterations) is not int or self.soft_iterations<1:raise ValueError("one_way.soft_iterations must be positive integer")


# MuJoCo disable flags that keep state layout and contact ownership unchanged.
MUJOCO_DISABLE_FLAGS = ("eulerdamp", "filterparent", "midphase", "nativeccd", "refsafe", "warmstart")


# Friction cone and impedance ratio when a scene declares none, on both backends. With MuJoCo's pyramidal cone and
# impratio 1 a grasped object creeps out of a 70 N grip (1 kg box: ~1.8 mm/s); elliptic + impratio 10 holds it
# (1.1 mm over 10 s). Declared solver_options values win.
DEFAULT_MUJOCO_OPTIONS = {"cone": "elliptic", "impratio": 10.}


class UnsupportedSolverOption(ValueError):
    """A declared solver option the selected backend cannot run as declared (no silent fallback)."""
    def __init__(self, option, backend, reason):
        self.option, self.backend, self.reason = option, backend, reason
        super().__init__(f"solver_options.{option} is not supported on {backend}: {reason}")


@dataclass(frozen=True)
class SolverOptions:
    """Whitelisted solver settings. None keeps the backend default; nonfinite is the step policy."""
    cone: str | None = None
    impratio: float | None = None
    tolerance: float | None = None
    ls_tolerance: float | None = None
    noslip_iterations: int | None = None
    noslip_tolerance: float | None = None  # MuJoCo CPU only, with noslip_iterations; 0 runs every noslip iteration
    ls_iterations: int | None = None
    constraint_solver: str | None = None
    jacobian: str | None = None  # None: MuJoCo default "auto" (MuJoCo-Warp: sparse above 32 DOF, else dense)
    disable: tuple[str, ...] = ()
    multiccd: bool | None = None  # None: enabled (up to 4 convex contacts per pair); False: one contact per pair
    boxbox_ccd: bool | None = None  # MuJoCo-Warp only. None/False: box-box via the box-box collider (NATIVECCD off, as MuJoCo C); True: convex path
    speculative: bool | None = None  # MuJoCo C (cpu) only: mjENBL_SPECULATIVE; MuJoCo-Warp refuses (UnsupportedSolverOption)
    sleep: bool | None = None  # MuJoCo-Warp (cuda) only: resting trees sleep (mjENBL_SLEEP); MuJoCo C refuses (UnsupportedSolverOption)
    sleep_tolerance: float | None = None  # with sleep: velocity below which a tree may fall asleep (None: MuJoCo's 1e-3)
    # The medium of MuJoCo's fluid model (base.contracts.scene.fluid): drag and lift on every body, no buoyancy.
    density: float | None = None  # kg/m^3 (air 1.204)
    viscosity: float | None = None  # Pa s (air 1.8e-5)
    wind: tuple[float, float, float] | None = None  # medium velocity, world m/s
    nonfinite: str = "continue"
    deterministic: str = "off"

    def __post_init__(self):
        if self.cone not in (None, "pyramidal", "elliptic"):raise ValueError("solver_options.cone: pyramidal or elliptic")
        if self.constraint_solver not in (None, "cg", "newton"):raise ValueError("solver_options.constraint_solver: cg or newton")
        if self.jacobian not in (None, "dense", "sparse", "auto"):raise ValueError("solver_options.jacobian: dense, sparse or auto")
        for key in ("impratio", "tolerance", "ls_tolerance"):
            if getattr(self, key) is not None:object.__setattr__(self, key, number(getattr(self, key), "solver_options."+key, positive=True))
        if self.noslip_iterations is not None and (type(self.noslip_iterations) is not int or self.noslip_iterations < 0):
            raise ValueError("solver_options.noslip_iterations: nonnegative integer required")
        if self.noslip_tolerance is not None:
            object.__setattr__(self, "noslip_tolerance", number(self.noslip_tolerance, "solver_options.noslip_tolerance", nonnegative=True))
        if self.ls_iterations is not None and (type(self.ls_iterations) is not int or self.ls_iterations < 1):
            raise ValueError("solver_options.ls_iterations: positive integer required")
        if not isinstance(self.disable, (list, tuple)) or len(set(self.disable)) != len(self.disable) or any(x not in MUJOCO_DISABLE_FLAGS for x in self.disable):
            raise ValueError(f"solver_options.disable: unique names from {list(MUJOCO_DISABLE_FLAGS)}")
        object.__setattr__(self, "disable", tuple(sorted(self.disable)))
        if self.multiccd is not None and type(self.multiccd) is not bool:raise ValueError("solver_options.multiccd: boolean required")
        if self.boxbox_ccd is not None and type(self.boxbox_ccd) is not bool:raise ValueError("solver_options.boxbox_ccd: boolean required")
        if self.speculative is not None and type(self.speculative) is not bool:raise ValueError("solver_options.speculative: boolean required")
        if self.sleep is not None and type(self.sleep) is not bool:raise ValueError("solver_options.sleep: boolean required")
        if self.sleep_tolerance is not None:
            if not self.sleep:raise ValueError("solver_options.sleep_tolerance requires sleep=true")
            object.__setattr__(self, "sleep_tolerance", number(self.sleep_tolerance, "solver_options.sleep_tolerance", positive=True))
        for key in ("density", "viscosity"):
            if getattr(self, key) is not None:object.__setattr__(self, key, number(getattr(self, key), "solver_options."+key, nonnegative=True))
        if self.wind is not None:object.__setattr__(self, "wind", vector(self.wind, 3, "solver_options.wind"))
        if self.boxbox_ccd and "nativeccd" in self.disable:raise ValueError("solver_options: boxbox_ccd=true needs nativeccd enabled")
        if self.deterministic not in ("off", "run_to_run", "gpu_to_gpu"):
            raise ValueError("solver_options.deterministic: off, run_to_run or gpu_to_gpu")
        if self.nonfinite not in ("continue", "fault"):raise ValueError("solver_options.nonfinite: continue or fault")


# Declared-capacity defaults; a scene that keeps them gets capacities sized from its contents at compile time.
DEFAULT_CAPACITY = {"mujoco_njmax": 1024, "mujoco_nconmax": 256}


@dataclass(frozen=True)
class PhysicsStep:
    substeps: int
    reason: str
    source: str

    def __post_init__(self):
        if type(self.substeps) is not int or self.substeps < 2 or self.substeps % 2:
            raise ValueError('physics_step.substeps must be a positive even integer')
        for key in ('reason', 'source'):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError('physics_step requires a ' + key)

    @classmethod
    def from_dict(cls, value):
        object_fields(value, {'substeps', 'reason', 'source'}, 'physics_step')
        if not {'substeps', 'reason', 'source'} <= value.keys():
            raise ValueError('physics_step requires substeps, reason and source')
        return cls(**value)


def parse_couplers(data):
    self_contact=data.get("self_contact")
    if self_contact is not None:
        object_fields(self_contact,(f.name for f in fields(SelfContactConfig)),"self_contact")
        try:self_contact=SelfContactConfig(**self_contact)
        except TypeError as exc:raise ValueError(f"self_contact: {exc}") from exc
    host=data.get("host")
    if host is not None:
        object_fields(host,(f.name for f in fields(HostConfig)),"host")
        try:host=HostConfig(**host)
        except TypeError as exc:raise ValueError(f"host: {exc}") from exc
    one_way=data.get("one_way")
    if one_way is not None:
        object_fields(one_way,(f.name for f in fields(OneWayConfig)),"one_way")
        try:one_way=OneWayConfig(**one_way)
        except TypeError as exc:raise ValueError(f"one_way: {exc}") from exc
    return self_contact, host, one_way


def parse_solver_options(data):
    options = data.get("solver_options")
    if options is not None:
        object_fields(options, (f.name for f in fields(SolverOptions)), "solver_options")
        try:options = SolverOptions(**options)
        except TypeError as exc:raise ValueError(f"solver_options: {exc}") from exc
    return options

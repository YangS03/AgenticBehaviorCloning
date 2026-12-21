"""Object behaviour sidecar (build tier): named state, switchable equality constraints, joint drives, force-threshold fits,
a Python script and the look of state (material, visibility or light per state band; drawn by Nyx, world/render).

The sidecar (`ars.object-behavior.v1`) keeps object MJCF passive (asset contract AC-11): constraints and drives are
generated at compile time; the script runs once per control step (ars.world.physics.effects.common.scene_rules.behavior, ../physics/INTERFACES.md).
"""
import bisect
from dataclasses import asdict, dataclass, field
import math
import re

from ars.base.contracts.scene.layer_clutch import LayerClutch
from ars.base.contracts.scene.threads import HOLD_SOLIMP, SCREW_HOLD_FORCE, ThreadEnd, ThreadedEngagement

SCHEMA = 'ars.object-behavior.v1'
CONSTRAINT_TYPES = ('connect', 'weld', 'joint', 'screw', 'gear')  # MuJoCo equality types 0, 1, 2; screw and gear compile to 2
MECHANISM_TYPES = ('detent', 'ratchet', 'lock', 'friction_hold')
# Detent drive damping when none is given: kd = DETENT_DAMPING_S x ke (a 1 kg drawer with 5 N clicks 50 mm apart:
# damping ratio ~0.3 and 3 N of drag at 0.2 m/s; a 1e-5 kg m2 knob with 10 mN m clicks every 30 deg: ~1.2).
DETENT_DAMPING_S = 0.02


@dataclass(frozen=True)
class StateVariable:
    name: str
    initial: float = 0.
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import identifier, number
        identifier(self.name, 'state')
        object.__setattr__(self, 'initial', number(self.initial, 'state initial'))
        for key in ('lower', 'upper'):
            if getattr(self, key) is not None:object.__setattr__(self, key, number(getattr(self, key), 'state ' + key))
        if not (self.lower if self.lower is not None else self.initial) <= self.initial <= (self.upper if self.upper is not None else self.initial):
            raise ValueError(f'state {self.name}: initial outside [lower, upper]')


@dataclass(frozen=True)
class BehaviorConstraint:
    id: str
    type: str
    body1: str = 'world'
    body2: str = ''
    joint1: str = ''
    joint2: str = ''
    anchor: tuple = (0., 0., 0.)
    relpose: tuple | None = None
    polycoef: tuple = (0., 1., 0., 0., 0.)
    torquescale: float = 1.
    solref: tuple | None = None
    active: bool = True
    # type screw: a rotary driver (handwheel, crank) moves a slide by `lead` metres per driver revolution (sign =
    # direction). A self-locking screw holds axial loads on the driven part up to hold_force (N, default
    # SCREW_HOLD_FORCE); a back-drivable drive (rack and pinion) gives the force its driven part resists, or none.
    # type gear: driven = ratio x driver for any two hinges or slides (gear pair or train stage, belt, rack and pinion
    # with ratio = pinion radius in m/rad, telescopic stage). Back-drivable unless self_locking (a worm), which then
    # needs hold_force (N or N m on the driven joint).
    driver: str = ''
    driven: str = ''
    lead: float | None = None
    ratio: float | None = None
    self_locking: bool | None = None
    hold_force: float | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import identifier, number, vector
        identifier(self.id, 'constraint')
        if self.type not in CONSTRAINT_TYPES:raise ValueError(f'constraint {self.id}: type must be one of {CONSTRAINT_TYPES}')
        drive = (self.driver, self.driven, self.lead, self.ratio, self.self_locking, self.hold_force)
        if self.type in ('screw', 'gear'):
            if not self.driver or not self.driven or self.driver == self.driven or self.body2 or self.joint1 or self.joint2:
                raise ValueError(f'constraint {self.id}: {self.type} couples a driver joint to a distinct driven joint (no joint1/joint2, no bodies)')
            key, other = ('lead', 'ratio') if self.type == 'screw' else ('ratio', 'lead')
            if getattr(self, other) is not None:raise ValueError(f'constraint {self.id}: {other} does not belong to type {self.type}')
            if getattr(self, key) is None or number(getattr(self, key), 'constraint ' + key) == 0:
                raise ValueError(f'constraint {self.id}: {self.type} {key} must be nonzero')
            object.__setattr__(self, key, float(getattr(self, key)))
            locking = (self.type == 'screw') if self.self_locking is None else self.self_locking
            if type(locking) is not bool:raise ValueError('constraint self_locking must be a boolean')
            object.__setattr__(self, 'self_locking', locking)
            if self.hold_force is not None:
                object.__setattr__(self, 'hold_force', number(self.hold_force, 'constraint hold_force', nonnegative=True))
            elif locking and self.type == 'screw':
                object.__setattr__(self, 'hold_force', SCREW_HOLD_FORCE)
            elif locking:
                raise ValueError(f'constraint {self.id}: a self-locking gear (worm) needs hold_force on its driven joint (N or N m)')
        elif drive != ('', '', None, None, None, None):
            raise ValueError(f'constraint {self.id}: driver, driven, lead, ratio, self_locking and hold_force belong to types screw and gear')
        if self.type == 'joint':
            if not self.joint1 or not self.joint2 or self.body2:raise ValueError(f'constraint {self.id}: joint type couples joint1 to joint2, not bodies')
        elif self.type not in ('screw', 'gear') and (not self.body2 or self.joint1 or self.joint2 or self.body1 == self.body2):
            raise ValueError(f'constraint {self.id}: {self.type} joins two distinct bodies (body1 may be world)')
        if not all(isinstance(v, str) for v in (self.body1, self.body2, self.joint1, self.joint2, self.driver, self.driven)):
            raise ValueError('constraint names must be strings')
        object.__setattr__(self, 'anchor', vector(self.anchor, 3, 'constraint anchor'))
        object.__setattr__(self, 'polycoef', vector(self.polycoef, 5, 'constraint polycoef'))
        object.__setattr__(self, 'torquescale', number(self.torquescale, 'constraint torquescale', nonnegative=True))
        if self.relpose is not None:object.__setattr__(self, 'relpose', vector(self.relpose, 7, 'constraint relpose'))
        if self.solref is not None:object.__setattr__(self, 'solref', vector(self.solref, 2, 'constraint solref'))
        if type(self.active) is not bool:raise ValueError('constraint active must be a boolean')

    def coupling(self):
        """(joint1, joint2, polycoef) of the MuJoCo joint equality q1 = c0 + c1 q2 + ... for types joint and screw.

        A screw is written driver = driven / (lead / 2 pi), never driven = lead / 2 pi * driver: MuJoCo regularises a
        joint equality with the two joints' unscaled inverse weights (mj_diagApprox ignores polycoef), so a small ratio
        onto a light handwheel leaves the coupling ~1000x softer than its solref (lathe carriage: 18 N/m). A gear is
        written on whichever side keeps |c1| >= 1 for the same reason."""
        if self.type == 'screw':
            return self.driver, self.driven, (0., 2 * math.pi / self.lead, 0., 0., 0.)
        if self.type == 'gear':
            if abs(self.ratio) >= 1:
                return self.driven, self.driver, (0., self.ratio, 0., 0., 0.)
            return self.driver, self.driven, (0., 1 / self.ratio, 0., 0., 0.)
        return self.joint1, self.joint2, self.polycoef

    def drive_ratio(self):
        """Driven motion per unit of driver motion (screw: lead / 2 pi; gear: ratio), else None."""
        return self.lead / (2 * math.pi) if self.type == 'screw' else self.ratio if self.type == 'gear' else None


def _when(when, where):
    from ars.base.contracts.validate import number
    if when is not None:
        w = when
        if (not isinstance(w, dict) or set(w) - {'joint', 'state', 'above', 'below'}
                or len({'joint', 'state'} & set(w)) != 1 or len({'above', 'below'} & set(w)) != 1):
            raise ValueError(where + ': when is {"joint" | "state": name, "above" | "below": value}')
        kind = 'joint' if 'joint' in w else 'state'
        side = 'above' if 'above' in w else 'below'
        if not isinstance(w[kind], str) or not w[kind]:raise ValueError(f'{where}: when needs a {kind} name')
        return {kind: w[kind], side: number(w[side], where + ' when')}


@dataclass(frozen=True)
class Drive:
    joint: str
    ke: float
    kd: float = 0.
    mode = 'position'

    def __post_init__(self):
        from ars.base.contracts.validate import number
        if not isinstance(self.joint, str) or not self.joint:raise ValueError('drive joint required')
        object.__setattr__(self, 'ke', number(self.ke, 'drive ke', positive=True))
        object.__setattr__(self, 'kd', number(self.kd, 'drive kd', nonnegative=True))


@dataclass(frozen=True)
class VelocityDrive:
    joint: str
    speed: float
    kv: float
    force_limit: float
    when: dict | None = None
    mode: str = field(default='velocity', init=False)

    def __post_init__(self):
        from ars.base.contracts.validate import number
        if not isinstance(self.joint, str) or not self.joint:raise ValueError('drive joint required')
        for key in ('speed', 'kv', 'force_limit'):
            object.__setattr__(self, key, number(getattr(self, key), 'drive ' + key, positive=key != 'speed'))
        object.__setattr__(self, 'when', _when(self.when, 'velocity drive'))


def _drive(mode='position', **fields):
    if mode == 'position':return Drive(**fields)
    if mode == 'velocity':return VelocityDrive(**fields)
    raise ValueError('drive mode must be position or velocity')


@dataclass(frozen=True)
class Mechanism:
    """A rule on one hinge or slide (`joint`) that ars.base.contracts.physics.mechanisms runs once per control step. Forces are N on
    a slide and N m on a hinge; positions are in the joint's units (m or rad).

    detent: click positions (`positions`, or every `pitch` from `origin`). A position drive aims at the nearest one and
      never pushes harder than hold_force, so a push above hold_force clicks the joint on to the next position.
    ratchet: moves freely in `direction` (+1 or -1); a pawl stops it going back past the last tooth passed (teeth
      `pitch` apart from the initial position). When `when` is false the pawl is lifted.
    lock: the joint's dry friction is hold_force while `when` holds and its MJCF value otherwise (clamp, brake,
      quick-release, height lock).
    friction_hold: dry friction hold_force always (laptop lid, desk lamp, monitor arm: stays where it is put).
    `when` reads another joint or a state variable: {"joint" | "state": name, "above" | "below": value}."""
    id: str
    type: str
    joint: str
    hold_force: float | None = None
    positions: tuple | None = None
    pitch: float | None = None
    origin: float | None = None
    direction: int | None = None
    damping: float | None = None
    when: dict | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import identifier, number
        identifier(self.id, 'mechanism')
        where = f'mechanism {self.id}'
        if self.type not in MECHANISM_TYPES:raise ValueError(f'{where}: type must be one of {MECHANISM_TYPES}')
        if not isinstance(self.joint, str) or not self.joint:raise ValueError(f'{where}: joint required')
        allowed = dict(detent={'hold_force', 'positions', 'pitch', 'origin', 'damping'}, ratchet={'pitch', 'direction', 'when'},
                       lock={'hold_force', 'when'}, friction_hold={'hold_force'})[self.type]
        given = {k for k in ('hold_force', 'positions', 'pitch', 'origin', 'direction', 'damping', 'when') if getattr(self, k) is not None}
        if given - allowed:raise ValueError(f'{where}: {sorted(given - allowed)} do not belong to type {self.type}')
        if self.type != 'ratchet':
            if self.hold_force is None:raise ValueError(f'{where}: hold_force required')
            object.__setattr__(self, 'hold_force', number(self.hold_force, where + ' hold_force', positive=True))
        if self.pitch is not None:object.__setattr__(self, 'pitch', number(self.pitch, where + ' pitch', positive=True))
        if self.type == 'detent':
            if (self.positions is None) == (self.pitch is None):raise ValueError(f'{where}: give positions or pitch')
            if self.positions is not None:
                if not isinstance(self.positions, (list, tuple)) or len(self.positions) < 2:raise ValueError(f'{where}: at least two positions')
                values = tuple(number(v, where + ' positions') for v in self.positions)
                if any(a >= b for a, b in zip(values, values[1:])):raise ValueError(f'{where}: positions must ascend')
                if self.origin is not None:raise ValueError(f'{where}: origin goes with pitch')
                object.__setattr__(self, 'positions', values)
            if self.origin is not None:object.__setattr__(self, 'origin', number(self.origin, where + ' origin'))
            if self.damping is not None:object.__setattr__(self, 'damping', number(self.damping, where + ' damping', nonnegative=True))
        if self.type == 'ratchet' and (self.pitch is None or type(self.direction) is not int or self.direction not in (1, -1)):
            raise ValueError(f'{where}: ratchet needs pitch and direction +1 or -1')
        if self.type == 'lock' and self.when is None:raise ValueError(f'{where}: lock needs when')
        object.__setattr__(self, 'when', _when(self.when, where))

    def spacing(self):
        """Smallest gap between detent positions."""
        return self.pitch if self.pitch is not None else min(b - a for a, b in zip(self.positions, self.positions[1:]))

    def nearest(self, q):
        """Detent position nearest to q."""
        if self.pitch is not None:
            origin = self.origin or 0.
            return origin + round((q - origin) / self.pitch) * self.pitch
        return min(self.positions, key=lambda p: abs(p - q))

    def engaged(self, value):
        """Whether `when` holds for the value it reads (True without `when`)."""
        if self.when is None:return True
        return value > self.when['above'] if 'above' in self.when else value < self.when['below']


# A fit's measured insertion or pull-out force is published as these object_states (per fit id): the force (N) at
# the latest attach and detach and how many of each happened.
FIT_METRICS = ('insert_force_n', 'pull_force_n', 'attaches', 'detaches')


@dataclass(frozen=True)
class Fit:
    """A force-threshold connection (press fit, snap fit, pen cap, lid, stud) on one weld constraint of the sidecar.

    body2 of the weld (the plug: cap, lid, brick) attaches to body1 (the socket: pen, jar, base plate) when, with
    the weld off, it sits within position_tolerance (m) and angle_tolerance (rad) of the weld's pose (its relpose,
    or body2's pose in body1 at the initial state) and contacts with body1 push it in along `axis` (body1 frame, the
    direction body2 moves to go in) with at least insert_force (N). It detaches when, with the weld on, the weld
    holds it against a pull out along -axis of at least pull_force (N). `state` (0 detached / 1 attached) is the
    declared state variable that follows it; its initial value must match the constraint's `active`. Each attach and
    detach is an event (rule_events '<id>/attach', '<id>/detach': the latest step) and the measured forces are
    published as object_states '<id>.<metric>' (FIT_METRICS)."""
    id: str
    constraint: str
    state: str
    axis: tuple
    insert_force: float
    pull_force: float
    position_tolerance: float = .002
    angle_tolerance: float = .1

    def __post_init__(self):
        from ars.base.contracts.validate import identifier, number, vector
        identifier(self.id, 'fit')
        where = f'fit {self.id}'
        for key in ('constraint', 'state'):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):raise ValueError(f'{where}: {key} required')
        axis = vector(self.axis, 3, where + ' axis')
        norm = math.sqrt(sum(v * v for v in axis))
        if norm < 1e-9:raise ValueError(f'{where}: axis must be nonzero')
        object.__setattr__(self, 'axis', tuple(v / norm for v in axis))
        for key in ('insert_force', 'pull_force', 'position_tolerance', 'angle_tolerance'):
            object.__setattr__(self, key, number(getattr(self, key), f'{where} {key}', positive=True))

    def metrics(self):
        return tuple(f'{self.id}.{m}' for m in FIT_METRICS)


@dataclass(frozen=True)
class Script:
    path: str
    sha256: str
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        from pathlib import Path
        from ars.base.contracts.validate import json_params
        if not isinstance(self.path, str) or not Path(self.path).is_absolute():raise ValueError('behaviour script path must be resolved')
        if not isinstance(self.sha256, str) or not re.fullmatch('[0-9a-f]{64}', self.sha256):raise ValueError('behaviour script SHA256 required')
        object.__setattr__(self, 'params', json_params(self.params, 'behaviour script params'))


def _no_texture(path, name):
    raise ValueError(f'look materials take no textures ({name})')


@dataclass(frozen=True)
class Look:
    """State variable `state` cut at ascending `levels` into len(levels) + 1 bands; band i shows `materials[i]` or
    `visible[i]` on the shapes matching the `shapes` glob, or the `light` at `intensity[i]` times its intensity."""
    state: str
    levels: tuple
    shapes: str = ''
    materials: tuple | None = None
    visible: tuple | None = None
    light: dict | None = None
    intensity: tuple | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import number
        from ars.base.contracts.render.appearance import _light, material_fields
        where = f'look {self.state}'
        if not isinstance(self.levels, (list, tuple)) or not self.levels:raise ValueError(f'{where}: levels must be a nonempty list')
        levels = tuple(number(v, where + ' level') for v in self.levels)
        if any(a >= b for a, b in zip(levels, levels[1:])):raise ValueError(f'{where}: levels must ascend')
        object.__setattr__(self, 'levels', levels)
        kinds = [key for key in ('materials', 'visible', 'intensity') if getattr(self, key) is not None]
        if len(kinds) != 1 or bool(self.shapes) == (kinds[0] == 'intensity') or (self.light is None) != (kinds[0] != 'intensity'):
            raise ValueError(f'{where}: give shapes with materials or visible, or light with intensity')
        if not isinstance(self.shapes, str):raise ValueError(f'{where}: shapes must be a glob')
        rows = getattr(self, kinds[0])
        if not isinstance(rows, (list, tuple)) or len(rows) != len(levels) + 1:
            raise ValueError(f'{where}: {kinds[0]} needs one entry per band ({len(levels) + 1})')
        if kinds[0] == 'materials':
            rows = tuple(material_fields(m, _no_texture, f'{where} materials[{i}]') for i, m in enumerate(rows))
        elif kinds[0] == 'visible':
            if any(type(v) is not bool for v in rows):raise ValueError(f'{where}: visible entries must be booleans')
        else:
            rows = tuple(number(v, where + ' intensity', nonnegative=True) for v in rows)
            object.__setattr__(self, 'light', _light(self.light, where + ' light'))
            if self.light['type'] == 'area':
                raise ValueError(f'{where}: an area light cannot follow a state; use a point or spot light with an '
                                 'emissive material band')
        object.__setattr__(self, kinds[0], tuple(rows))

    def band(self, value):
        return bisect.bisect_right(self.levels, value)


@dataclass(frozen=True)
class ObjectBehavior:
    state: tuple[StateVariable, ...] = ()
    constraints: tuple[BehaviorConstraint, ...] = ()
    drives: tuple[Drive | VelocityDrive, ...] = ()
    script: Script | None = None
    look: tuple[Look, ...] = ()
    mechanisms: tuple[Mechanism, ...] = ()
    fits: tuple[Fit, ...] = ()
    threads: tuple[ThreadedEngagement, ...] = ()
    layer_clutches: tuple[LayerClutch, ...] = ()

    def clutches_only(self):
        """True when the behaviour declares layer clutches and nothing else."""
        return bool(self.layer_clutches) and self.script is None and not any(
            getattr(self, key) for key in ('state', 'constraints', 'drives', 'look', 'mechanisms', 'fits', 'threads'))

    def __post_init__(self):
        for key in ('state', 'constraints', 'drives', 'look', 'mechanisms', 'fits', 'threads', 'layer_clutches'):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        for key, ident in (('state', 'name'), ('constraints', 'id'), ('drives', 'joint'), ('mechanisms', 'id'), ('fits', 'id'), ('threads', 'id'), ('layer_clutches', 'id')):
            names = [getattr(v, ident) for v in getattr(self, key)]
            if len(set(names)) != len(names):raise ValueError(f'behaviour {key}: duplicate {ident}')
        cubies = [name for c in self.layer_clutches for name in c.cubies]
        cubies.extend(c.core for c in self.layer_clutches if c.core is not None)
        if len(set(cubies)) != len(cubies):raise ValueError('a cubie belongs to only one layer clutch')
        thread_states = set(self.thread_state_names())
        declared_states = {v.name for v in self.state}
        if declared_states & thread_states:
            raise ValueError(f'behaviour state: collides with thread readouts {sorted(declared_states & thread_states)}')
        states = declared_states | thread_states
        unknown = {v.state for v in self.look} - states
        if unknown:raise ValueError(f'behaviour look: unknown state {sorted(unknown)}')
        unknown = {m.when['state'] for m in (*self.mechanisms, *self.velocity_drives) if m.when and 'state' in m.when} - states
        if unknown:raise ValueError(f'behaviour mechanisms: unknown state {sorted(unknown)}')
        constraints, variables = {c.id: c for c in self.constraints}, {v.name: v for v in self.state}
        for fit in self.fits:
            c, v = constraints.get(fit.constraint), variables.get(fit.state)
            if c is None or c.type != 'weld':raise ValueError(f'fit {fit.id}: constraint must be a weld of this sidecar')
            if v is None or (v.lower is not None and v.lower > 0) or (v.upper is not None and v.upper < 1):
                raise ValueError(f'fit {fit.id}: state must be a declared state variable that can hold 0 and 1')
            if v.initial != float(c.active):raise ValueError(f'fit {fit.id}: state initial must equal the constraint active (1 / 0)')
        for key in ('constraint', 'state'):
            names = [getattr(f, key) for f in self.fits]
            if len(set(names)) != len(names):raise ValueError(f'behaviour fits: one fit per {key}')
        for kind, joints in (('a drive or a detent', [d.joint for d in self.drives] + [m.joint for m in self.mechanisms if m.type == 'detent']),
                             ('a hold force (screw or gear hold, lock or friction_hold)',
                              [c.driven for c in self.constraints if c.hold_force is not None] +
                              [m.joint for m in self.mechanisms if m.type in ('lock', 'friction_hold')]),
                             ('a ratchet', [m.joint for m in self.mechanisms if m.type == 'ratchet'])):
            if len(set(joints)) != len(joints):raise ValueError(f'behaviour: a joint takes at most one of {kind}')

    @property
    def velocity_drives(self):
        return tuple(d for d in self.drives if d.mode == 'velocity')

    def joint_friction(self):
        """{joint: dry friction (N or N m)} compiled into the model with HOLD_SOLIMP; the larger of this and
        the MJCF frictionloss wins. Hold forces of self-locking screws and gears and of friction_hold; a lock's joint
        gets 0 here (only the stiff impedance), its hold force is switched at run time (ars.base.contracts.physics.mechanisms)."""
        out = {c.driven: c.hold_force for c in self.constraints if c.type in ('screw', 'gear') and c.hold_force is not None}
        out.update({m.joint: m.hold_force if m.type == 'friction_hold' else 0. for m in self.mechanisms
                    if m.type in ('friction_hold', 'lock')})
        return out

    def thread_state_names(self):
        """Scalar readout names published by declared threaded engagements."""
        return [name for t in self.threads for name in t.state_names()]

    def names(self):
        """Every joint and body name the sidecar refers to (constraints, drives, mechanisms, threads and `when`)."""
        names = {n for c in self.constraints for n in (c.body1, c.body2, c.joint1, c.joint2, c.driver, c.driven)}
        names |= {d.joint for d in self.drives} | {m.joint for m in self.mechanisms}
        names |= {c.core for c in self.layer_clutches if c.core is not None}
        names |= {n for clutch in self.layer_clutches for n in clutch.cubies}
        names |= {n for t in self.threads for n in (t.part.body, t.counterpart.body)}
        names |= {m.when['joint'] for m in (*self.mechanisms, *self.velocity_drives) if m.when and 'joint' in m.when}
        return names - {'', 'world'}

    def bands(self, states):
        """Band of every look row for published `states` ({name: value}); a missing name reads its initial value."""
        initial = {v.name: v.initial for v in self.state}
        for t in self.threads:
            initial.update(t.initial_states())
        return tuple(look.band(states.get(look.state, initial[look.state])) for look in self.look)

    @classmethod
    def from_dict(cls, value):
        from ars.base.contracts.validate import object_fields
        object_fields(value, {'schema', 'state', 'constraints', 'drives', 'script', 'look', 'mechanisms', 'fits', 'threads', 'layer_clutches'}, 'behavior')
        if value.get('schema', SCHEMA) != SCHEMA:raise ValueError('behavior schema must be ' + SCHEMA)
        def rows(key, kind, allowed):
            items = value.get(key, [])
            if not isinstance(items, list):raise ValueError(f'behavior {key} must be a list')
            built = []
            for item in items:
                object_fields(item, allowed, 'behavior ' + key)
                try:built.append(kind(**item))
                except TypeError as exc:raise ValueError(f'behavior {key}: {exc}') from exc
            return tuple(built)
        threads_raw = value.get('threads', [])
        if not isinstance(threads_raw, list):raise ValueError('behavior threads must be a list')
        threads = tuple(ThreadedEngagement.from_dict(item) for item in threads_raw)
        script = value.get('script')
        if script is not None:
            object_fields(script, {'path', 'sha256', 'params'}, 'behavior script')
            script = Script(script.get('path'), script.get('sha256'), script.get('params', {}))
        return cls(rows('state', StateVariable, {'name', 'initial', 'lower', 'upper'}),
                   rows('constraints', BehaviorConstraint, set(BehaviorConstraint.__dataclass_fields__)),
                   rows('drives', _drive, set(Drive.__dataclass_fields__) | set(VelocityDrive.__dataclass_fields__)), script, rows('look', Look, set(Look.__dataclass_fields__)),
                   rows('mechanisms', Mechanism, set(Mechanism.__dataclass_fields__)), rows('fits', Fit, set(Fit.__dataclass_fields__)), threads,
                   rows('layer_clutches', LayerClutch, set(LayerClutch.__dataclass_fields__)))

    def to_dict(self):
        """Canonical form (unset optional fields dropped); from_dict(to_dict()) round-trips."""
        def row(item):
            return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(item).items() if v is not None}
        result = {key: [row(v) for v in getattr(self, key)] for key in ('state', 'constraints', 'drives', 'look', 'mechanisms', 'fits', 'layer_clutches') if getattr(self, key)}
        if self.threads:result['threads'] = [t.to_dict() for t in self.threads]
        if self.script is not None:result['script'] = asdict(self.script)
        return result

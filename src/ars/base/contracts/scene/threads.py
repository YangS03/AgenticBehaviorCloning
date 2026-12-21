"""Threaded engagement contract (part of ars.object-behavior.v1): loose-body helical engagement reusing 2.2.5's
screw-drive parameters and semantics (lead, self_locking, hold_force, HOLD_SOLIMP).

Zero solver or backend imports; neutral contract shared by scene loading, goals, native MuJoCo and Newton runtime."""
from dataclasses import dataclass
import math

# Shared 2.2.5 screw-drive defaults (re-exported by behavior.py; single owner).
SCREW_HOLD_FORCE = 50.0
HOLD_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)

HANDEDNESS = ('right', 'left')
DEFAULT_CAPTURE_ANGLE = 0.26     # rad (~15 deg) max axis tilt between part and counterpart when `radius` is not given
DEFAULT_CAPTURE_RADIAL = 0.008   # m max radial offset from counterpart thread axis
DEFAULT_CAPTURE_AXIAL = 0.008    # m max axial distance from thread mouth
DEFAULT_CAPTURE_TURN = 0.05      # rad (~3 deg) screw-in twist in capture region to engage
DEFAULT_DISENGAGE_TURNS = 0.05   # turns past mouth (0) in unscrew direction to disengage


def _unit_axis(value, label):
    from ars.base.contracts.validate import vector
    v = vector(value, 3, label)
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm < 1e-9:
        raise ValueError(f'{label}: axis must be nonzero')
    return (v[0] / norm, v[1] / norm, v[2] / norm)


@dataclass(frozen=True)
class ThreadEnd:
    """Thread frame declared on one mating body (part or counterpart)."""
    body: str
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, -1.0)
    handedness: str | None = None
    lead: float | None = None
    turns: float | None = None
    length: float | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import number, vector
        if not isinstance(self.body, str) or not self.body:
            raise ValueError('thread end: body name required')
        object.__setattr__(self, 'anchor', vector(self.anchor, 3, f'thread {self.body} anchor'))
        object.__setattr__(self, 'axis', _unit_axis(self.axis, f'thread {self.body} axis'))
        if self.handedness is not None and self.handedness not in HANDEDNESS:
            raise ValueError(f'thread {self.body}: handedness must be one of {HANDEDNESS}')
        if self.lead is not None:
            lead = number(self.lead, f'thread {self.body} lead')
            if lead == 0.0:
                raise ValueError(f'thread {self.body}: lead must be nonzero')
            object.__setattr__(self, 'lead', lead)
        if self.turns is not None:
            object.__setattr__(self, 'turns', number(self.turns, f'thread {self.body} turns', positive=True))
        if self.length is not None:
            object.__setattr__(self, 'length', number(self.length, f'thread {self.body} length', positive=True))

    @classmethod
    def from_dict(cls, value):
        from ars.base.contracts.validate import object_fields
        object_fields(value, {'body', 'anchor', 'axis', 'handedness', 'lead', 'turns', 'length'}, 'thread end')
        return cls(**value)

    def to_dict(self):
        out = dict(body=self.body, anchor=list(self.anchor), axis=list(self.axis))
        for key in ('handedness', 'lead', 'turns', 'length'):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True)
class ThreadedEngagement:
    """Loose-body threaded engagement between a free rigid `part` and a `counterpart`.

    Reuses 2.2.5's screw coupling parameters (`lead`, `self_locking`, `hold_force`, `HOLD_SOLIMP`).
    While free, `part` is an ordinary 6-DOF rigid body. When brought into the capture region and turned in the
    screw-in direction by `capture_turn`, it engages the helical carrier until seated at `turns` or unscrewed
    past `-disengage_turns`. Until it engages, the first thread stops it at the mouth by contact, within `radius` of
    the counterpart's axis; `radius` is the thread radius (default 2 * `capture_radial`).
    With `radius` given, `capture_angle` defaults to the tilt where cross-threading begins: half a lead over the
    thread diameter, atan(lead / (4 * radius))."""
    id: str
    part: ThreadEnd
    counterpart: ThreadEnd
    lead: float | None = None
    handedness: str | None = None
    turns: float | None = None
    length: float | None = None
    self_locking: bool = True
    hold_force: float | None = None
    turn_torque: float | None = None
    seat_torque: float | None = None
    capture_angle: float | None = None
    capture_radial: float = DEFAULT_CAPTURE_RADIAL
    capture_axial: float = DEFAULT_CAPTURE_AXIAL
    capture_turn: float = DEFAULT_CAPTURE_TURN
    disengage_turns: float = DEFAULT_DISENGAGE_TURNS
    initial_turns: float = 0.0
    solref: tuple[float, float] | None = None
    radius: float | None = None

    def __post_init__(self):
        from ars.base.contracts.validate import identifier, number, vector
        identifier(self.id, 'thread')
        where = f'thread {self.id}'
        part = self.part if isinstance(self.part, ThreadEnd) else ThreadEnd.from_dict(self.part)
        cp = self.counterpart if isinstance(self.counterpart, ThreadEnd) else ThreadEnd.from_dict(self.counterpart)
        if part.body == 'world':
            raise ValueError(f'{where}: part body cannot be world')
        if part.body == cp.body:
            raise ValueError(f'{where}: part and counterpart must be distinct bodies')
        object.__setattr__(self, 'part', part)
        object.__setattr__(self, 'counterpart', cp)

        # Resolve lead and handedness from pair + per-end declarations, checking consistency.
        leads = [v for v in (self.lead, part.lead, cp.lead) if v is not None]
        if not leads:
            raise ValueError(f'{where}: lead (m/turn) required')
        lead_raw = number(leads[0], f'{where} lead')
        if lead_raw == 0.0:
            raise ValueError(f'{where}: lead must be nonzero')
        for other in leads[1:]:
            if abs(abs(other) - abs(lead_raw)) > max(1e-6, 1e-3 * abs(lead_raw)):
                raise ValueError(f'{where}: mismatched lead between part and counterpart ({leads})')
        hands = [v for v in (self.handedness, part.handedness, cp.handedness) if v is not None]
        if any(h not in HANDEDNESS for h in hands):
            raise ValueError(f'{where}: handedness must be one of {HANDEDNESS}')
        if len(set(hands)) > 1:
            raise ValueError(f'{where}: mismatched handedness between part and counterpart ({hands})')
        if hands:
            hand = hands[0]
            if lead_raw < 0 and hand == 'right':
                raise ValueError(f'{where}: negative lead conflicts with handedness=right')
        else:
            hand = 'left' if lead_raw < 0 else 'right'
        lead_mag = abs(float(lead_raw))
        object.__setattr__(self, 'lead', lead_mag)
        object.__setattr__(self, 'handedness', hand)

        # Resolve turns and length (pair-level or min of declared ends).
        end_turns = [v for v in (part.turns, cp.turns) if v is not None]
        end_lengths = [v for v in (part.length, cp.length) if v is not None]
        turns = self.turns if self.turns is not None else (min(end_turns) if end_turns else None)
        length = self.length if self.length is not None else (min(end_lengths) if end_lengths else None)
        if turns is None and length is None:
            raise ValueError(f'{where}: turns or length required')
        if turns is not None:
            turns = number(turns, f'{where} turns', positive=True)
        if length is not None:
            length = number(length, f'{where} length', positive=True)
        if turns is None:
            turns = length / lead_mag
        elif length is None:
            length = turns * lead_mag
        elif abs(length - turns * lead_mag) > max(1e-5, 1e-2 * length):
            raise ValueError(f'{where}: length ({length}) must match turns * lead ({turns * lead_mag})')
        object.__setattr__(self, 'turns', float(turns))
        object.__setattr__(self, 'length', float(length))

        if type(self.self_locking) is not bool:
            raise ValueError(f'{where}: self_locking must be a boolean')
        if self.hold_force is not None:
            object.__setattr__(self, 'hold_force', number(self.hold_force, f'{where} hold_force', positive=True))
        elif self.self_locking:
            object.__setattr__(self, 'hold_force', SCREW_HOLD_FORCE)
        if self.turn_torque is not None:
            object.__setattr__(self, 'turn_torque', number(self.turn_torque, f'{where} turn_torque', nonnegative=True))
        if self.seat_torque is not None:
            object.__setattr__(self, 'seat_torque', number(self.seat_torque, f'{where} seat_torque', positive=True))

        radius = None if self.radius is None else number(self.radius, f'{where} radius', positive=True)
        ca = self.capture_angle
        if ca is None:
            ca = DEFAULT_CAPTURE_ANGLE if radius is None else math.atan(lead_mag / (4.0 * radius))
        ca = number(ca, f'{where} capture_angle', positive=True)
        if ca >= math.pi / 2:
            raise ValueError(f'{where}: capture_angle must be < pi/2 rad')
        object.__setattr__(self, 'capture_angle', ca)
        object.__setattr__(self, 'capture_radial', number(self.capture_radial, f'{where} capture_radial', positive=True))
        object.__setattr__(self, 'capture_axial', number(self.capture_axial, f'{where} capture_axial', positive=True))
        object.__setattr__(self, 'capture_turn', number(self.capture_turn, f'{where} capture_turn', nonnegative=True))
        object.__setattr__(self, 'disengage_turns', number(self.disengage_turns, f'{where} disengage_turns', nonnegative=True))

        object.__setattr__(self, 'radius', 2.0 * self.capture_radial if radius is None else radius)

        init_t = number(self.initial_turns, f'{where} initial_turns', nonnegative=True)
        if init_t > self.turns + 1e-6:
            raise ValueError(f'{where}: initial_turns ({init_t}) exceeds turns ({self.turns})')
        object.__setattr__(self, 'initial_turns', min(init_t, self.turns))

        if self.solref is not None:
            object.__setattr__(self, 'solref', vector(self.solref, 2, f'{where} solref'))

    @property
    def sign(self):
        """+1.0 for right-handed (positive rotation around advance axis screws in), -1.0 for left-handed."""
        return 1.0 if self.handedness == 'right' else -1.0

    @property
    def signed_lead(self):
        """Signed lead in m/turn matching 2.2.5 BehaviorConstraint.lead convention."""
        return self.sign * self.lead

    @property
    def base_turn_torque(self):
        """2.2.5 self-locking axial friction contribution to turning torque (N m): hold_force * lead / (2 pi)."""
        return (self.hold_force * self.lead / (2.0 * math.pi)) if self.hold_force is not None else 0.0

    @property
    def spin_friction(self):
        """Additional dry friction torque (N m) placed on the carrier spin joint."""
        if self.turn_torque is None:
            return 0.0
        return max(0.0, self.turn_torque - self.base_turn_torque)

    def screw_polycoef(self):
        """2.2.5 joint coupling polynomial: driver = (2 pi / signed_lead) * driven."""
        return (0.0, 2.0 * math.pi / self.signed_lead, 0.0, 0.0, 0.0)

    def state_names(self):
        """Scalar readout names published into `object_states` and accepted by `object_state` goals."""
        base = (f'{self.id}.engaged', f'{self.id}.turns', f'{self.id}.seated', f'{self.id}.unscrewed')
        return base + ((f'{self.id}.torque',) if self.seat_torque is not None else ())

    def initial_states(self):
        """Initial readout dict at step 0 before stepping."""
        engaged = 1.0 if self.initial_turns > 0.0 else 0.0
        seated = 1.0 if (engaged and self.seat_torque is None and self.initial_turns >= self.turns - 0.02) else 0.0
        out = {
            f'{self.id}.engaged': engaged,
            f'{self.id}.turns': float(self.initial_turns),
            f'{self.id}.seated': seated,
            f'{self.id}.unscrewed': 0.0,
        }
        if self.seat_torque is not None:
            out[f'{self.id}.torque'] = 0.0
        return out

    @classmethod
    def from_dict(cls, value):
        from ars.base.contracts.validate import object_fields
        allowed = set(cls.__dataclass_fields__)
        object_fields(value, allowed, 'behavior threads')
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError(f'behavior threads: {exc}') from exc

    def to_dict(self):
        out = dict(
            id=self.id,
            part=self.part.to_dict(),
            counterpart=self.counterpart.to_dict(),
            lead=self.lead,
            handedness=self.handedness,
            turns=self.turns,
            length=self.length,
            self_locking=self.self_locking,
            capture_angle=self.capture_angle,
            capture_radial=self.capture_radial,
            capture_axial=self.capture_axial,
            capture_turn=self.capture_turn,
            disengage_turns=self.disengage_turns,
            initial_turns=self.initial_turns,
            radius=self.radius,
        )
        if self.hold_force is not None:
            out['hold_force'] = self.hold_force
        if self.turn_torque is not None:
            out['turn_torque'] = self.turn_torque
        if self.seat_torque is not None:
            out['seat_torque'] = self.seat_torque
        if self.solref is not None:
            out['solref'] = list(self.solref)
        return out

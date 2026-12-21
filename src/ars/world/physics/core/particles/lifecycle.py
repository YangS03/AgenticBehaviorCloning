"""General particle lifecycle: age-based expiry, sink absorption/drainage, and exact volume bookkeeping.

Reuses ``model.particle_flags`` (``ParticleFlags.ACTIVE``): emitters activate particles, while surface-stain
absorption, evaporation (``max_age_s``), drains, absorbent bodies/towels (``particle_options.sinks``), and 2D
``surface_fluids`` deactivate depleted particles, parking them at ``(0, 0, -50)`` with zero velocity.

Per-particle remaining volume (``rem_q``) and all sink/stain/evaporation/drain tallies use exact ``wp.int64``
nanoliter units (``VOL_SCALE = 1e12`` m^-3) with deterministic two-pass capacity scaling, so volume conservation
is an exact integer identity (zero float rounding drift) and CUDA checkpoints stay bitwise identical.
"""
import hashlib
import inspect
from pathlib import Path

import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import PARTICLE_LIFECYCLE, Effect, effect
from ars.base.contracts.scene.rules import resolve
from ars.world.physics.core.particles.geometry import Shapes as _ShapeTable, distance_within, point_triangle_distance_sq as _point_tri_dist_sq
from ars.world.physics.core.particles.measures import ACTIVE

VOL_SCALE = wp.constant(1.0e12)  # 1 unit = 1e-12 m^3 = 1e-6 mL (1 nL)
INV_VOL_SCALE = wp.constant(1.0e-12)
AABB_SCALE = wp.constant(1.0e6)
AABB_BIG = wp.constant(wp.int64(10**15))
PARK_Z = wp.constant(-50.0)
DEFAULT_ABSORB_RATE = 8.0  # 1/s fraction absorbed per second for absorbent bodies/towels


def has_particle_lifecycle(config) -> bool:
    """True when the scene enables any lifecycle feature (evaporation, sinks, or consuming stain deposit)."""
    particles = getattr(config, 'particles', ())
    if not particles:
        return False
    if any(getattr(e, 'max_age_s', None) is not None or getattr(e, 'uses_lifecycle_extension', False) for e in particles):
        return True
    opts = getattr(config, 'particle_options', None)
    if opts is not None and getattr(opts, 'sinks', ()):
        return True
    for surface in getattr(config, 'contaminated_surfaces', ()):
        for rule in surface.get('liquids', ()):
            if rule.get('mode') == 'deposit' and rule.get('consume', True):
                return True
    return False


@wp.kernel
def _age_evaporate(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    age: wp.array(dtype=float),
    rem_q: wp.array(dtype=wp.int64),
    start: int,
    entity_idx: int,
    max_age_s: float,
    dt: float,
    evaporated_q: wp.array(dtype=wp.int64),
):
    tid = wp.tid()
    i = start + tid
    if (flags[i] & ACTIVE) == 0:
        return
    new_age = age[i] + dt
    age[i] = new_age
    if new_age >= max_age_s:
        dq = rem_q[i]
        rem_q[i] = wp.int64(0)
        flags[i] = flags[i] & (~ACTIVE)
        x[i] = wp.vec3(0.0, 0.0, PARK_Z)
        v[i] = wp.vec3(0.0)
        if dq > wp.int64(0):
            wp.atomic_add(evaporated_q, entity_idx, dq)


@wp.kernel
def _points_aabb(
    points: wp.array(dtype=wp.vec3),
    start: int,
    aabb_q: wp.array(dtype=wp.int64),
):
    p = points[start + wp.tid()]
    qx = wp.int64(wp.floor(p[0] * AABB_SCALE))
    qy = wp.int64(wp.floor(p[1] * AABB_SCALE))
    qz = wp.int64(wp.floor(p[2] * AABB_SCALE))
    wp.atomic_min(aabb_q, 0, qx)
    wp.atomic_min(aabb_q, 1, qy)
    wp.atomic_min(aabb_q, 2, qz)
    wp.atomic_max(aabb_q, 3, qx + wp.int64(1))
    wp.atomic_max(aabb_q, 4, qy + wp.int64(1))
    wp.atomic_max(aabb_q, 5, qz + wp.int64(1))


@wp.func
def _step_dq(rq: wp.int64, iq: wp.int64, rate: float, instant: int, dt: float) -> wp.int64:
    if instant != 0:
        return rq
    want = wp.int64(wp.rint(float(iq) * rate * dt))
    if want <= wp.int64(0) and rate > 0.0:
        want = wp.int64(1)
    return wp.min(rq, want)


@wp.kernel
def _sink_want_region(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    poses: wp.array(dtype=wp.transform),
    body: int,
    lo: wp.vec3,
    hi: wp.vec3,
    entity_of: wp.array(dtype=int),
    entity_allowed: wp.array(dtype=int),
    rate: float,
    instant: int,
    dt: float,
    hit: wp.array(dtype=int),
    want_q: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    hit[i] = 0
    if (flags[i] & ACTIVE) == 0:
        return
    ei = entity_of[i]
    if ei < 0 or entity_allowed[ei] == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    p = x[i]
    if body >= 0:
        p = wp.transform_point(wp.transform_inverse(poses[body]), p)
    if p[0] < lo[0] or p[1] < lo[1] or p[2] < lo[2] or p[0] > hi[0] or p[1] > hi[1] or p[2] > hi[2]:
        return
    hit[i] = 1
    dq = _step_dq(rq, init_vol_q[i], rate, instant, dt)
    if dq > wp.int64(0):
        wp.atomic_add(want_q, 0, dq)


@wp.kernel
def _sink_want_rigid_shapes(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    spacing: wp.array(dtype=float),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    shapes: _ShapeTable,
    shape_ids: wp.array(dtype=int),
    n_shapes: int,
    poses: wp.array(dtype=wp.transform),
    radius_override: float,
    entity_of: wp.array(dtype=int),
    entity_allowed: wp.array(dtype=int),
    rate: float,
    instant: int,
    dt: float,
    hit: wp.array(dtype=int),
    want_q: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    hit[i] = 0
    if (flags[i] & ACTIVE) == 0:
        return
    ei = entity_of[i]
    if ei < 0 or entity_allowed[ei] == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    p = x[i]
    s = spacing[i]
    rad = radius_override if radius_override > 0.0 else 2.0 * s
    touched = int(0)
    for k in range(n_shapes):
        si = shape_ids[k]
        body = shapes.body[si]
        pose = shapes.local[si]
        if body >= 0:
            pose = poses[body] * pose
        local_p = wp.transform_point(wp.transform_inverse(pose), p)
        d, _ = distance_within(shapes.kind[si], shapes.scale[si], shapes.mesh[si], local_p, rad + 0.012)
        if d <= rad:
            touched = 1
            break
    if touched == 0:
        return
    hit[i] = 1
    dq = _step_dq(rq, init_vol_q[i], rate, instant, dt)
    if dq > wp.int64(0):
        wp.atomic_add(want_q, 0, dq)


@wp.kernel
def _sink_want_cloth(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    spacing: wp.array(dtype=float),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    vertices: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=wp.int32),
    n_tris: int,
    aabb_q: wp.array(dtype=wp.int64),
    radius_override: float,
    entity_of: wp.array(dtype=int),
    entity_allowed: wp.array(dtype=int),
    rate: float,
    instant: int,
    dt: float,
    hit: wp.array(dtype=int),
    want_q: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    hit[i] = 0
    if (flags[i] & ACTIVE) == 0:
        return
    ei = entity_of[i]
    if ei < 0 or entity_allowed[ei] == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    p = x[i]
    s = spacing[i]
    rad = radius_override if radius_override > 0.0 else 2.0 * s
    lo = wp.vec3(float(aabb_q[0]) / AABB_SCALE - rad, float(aabb_q[1]) / AABB_SCALE - rad, float(aabb_q[2]) / AABB_SCALE - rad)
    hi = wp.vec3(float(aabb_q[3]) / AABB_SCALE + rad, float(aabb_q[4]) / AABB_SCALE + rad, float(aabb_q[5]) / AABB_SCALE + rad)
    if p[0] < lo[0] or p[1] < lo[1] or p[2] < lo[2] or p[0] > hi[0] or p[1] > hi[1] or p[2] > hi[2]:
        return
    rad_sq = rad * rad
    touched = int(0)
    for t in range(n_tris):
        a = vertices[tris[3 * t]]
        b = vertices[tris[3 * t + 1]]
        c = vertices[tris[3 * t + 2]]
        if _point_tri_dist_sq(p, a, b, c) <= rad_sq:
            touched = 1
            break
    if touched == 0:
        return
    hit[i] = 1
    dq = _step_dq(rq, init_vol_q[i], rate, instant, dt)
    if dq > wp.int64(0):
        wp.atomic_add(want_q, 0, dq)


@wp.kernel
def _sink_want_soft(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    spacing: wp.array(dtype=float),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    soft_start: int,
    soft_end: int,
    aabb_q: wp.array(dtype=wp.int64),
    radius_override: float,
    entity_of: wp.array(dtype=int),
    entity_allowed: wp.array(dtype=int),
    rate: float,
    instant: int,
    dt: float,
    hit: wp.array(dtype=int),
    want_q: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    hit[i] = 0
    if (flags[i] & ACTIVE) == 0:
        return
    ei = entity_of[i]
    if ei < 0 or entity_allowed[ei] == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    p = x[i]
    s = spacing[i]
    rad = radius_override if radius_override > 0.0 else 2.0 * s
    lo = wp.vec3(float(aabb_q[0]) / AABB_SCALE - rad, float(aabb_q[1]) / AABB_SCALE - rad, float(aabb_q[2]) / AABB_SCALE - rad)
    hi = wp.vec3(float(aabb_q[3]) / AABB_SCALE + rad, float(aabb_q[4]) / AABB_SCALE + rad, float(aabb_q[5]) / AABB_SCALE + rad)
    if p[0] < lo[0] or p[1] < lo[1] or p[2] < lo[2] or p[0] > hi[0] or p[1] > hi[1] or p[2] > hi[2]:
        return
    rad_sq = rad * rad
    touched = int(0)
    for j in range(soft_start, soft_end):
        d = p - x[j]
        if wp.dot(d, d) <= rad_sq:
            touched = 1
            break
    if touched == 0:
        return
    hit[i] = 1
    dq = _step_dq(rq, init_vol_q[i], rate, instant, dt)
    if dq > wp.int64(0):
        wp.atomic_add(want_q, 0, dq)


@wp.kernel
def _sink_compute_scale(
    want_q: wp.array(dtype=wp.int64),
    absorbed_q: wp.array(dtype=wp.int64),
    sink_idx: int,
    cap_q: wp.int64,
    scale_out: wp.array(dtype=float),
):
    want = want_q[0]
    if want <= wp.int64(0):
        scale_out[0] = 0.0
        return
    if cap_q <= wp.int64(0):
        scale_out[0] = 1.0
        return
    rem_cap = cap_q - absorbed_q[sink_idx]
    if rem_cap <= wp.int64(0):
        scale_out[0] = 0.0
        return
    if want <= rem_cap:
        scale_out[0] = 1.0
    else:
        scale_out[0] = float(rem_cap) / float(want)


@wp.kernel
def _sink_consume(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    hit: wp.array(dtype=int),
    entity_of: wp.array(dtype=int),
    scale_arr: wp.array(dtype=float),
    sink_idx: int,
    n_entities: int,
    is_drain: int,
    rate: float,
    instant: int,
    dt: float,
    sink_absorbed_q: wp.array(dtype=wp.int64),
    sink_entity_q: wp.array(dtype=wp.int64),
    drained_q: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    if hit[i] == 0:
        return
    sc = scale_arr[0]
    if sc <= 0.0 or (flags[i] & ACTIVE) == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    iq = init_vol_q[i]
    base_dq = _step_dq(rq, iq, rate, instant, dt)
    dq = base_dq if sc >= 0.999999 else wp.min(rq, wp.int64(wp.floor(float(base_dq) * sc)))
    if dq <= wp.int64(0):
        return
    r_new = rq - dq
    if r_new <= wp.max(wp.int64(1), iq // wp.int64(10000)) and sc >= 0.999999:
        dq = rq
        r_new = wp.int64(0)
    rem_q[i] = r_new
    if r_new <= wp.int64(0):
        flags[i] = flags[i] & (~ACTIVE)
        x[i] = wp.vec3(0.0, 0.0, PARK_Z)
        v[i] = wp.vec3(0.0)
    ei = entity_of[i]
    wp.atomic_add(sink_absorbed_q, sink_idx, dq)
    wp.atomic_add(sink_entity_q, sink_idx * n_entities + ei, dq)
    if is_drain != 0:
        wp.atomic_add(drained_q, ei, dq)


class ParticleLifecycle:
    """Per-particle age/remaining-volume state, evaporation, sink consumption, and exact volume bookkeeping."""

    def __init__(self, model, config, spans, entity_specs, shapes=None, shape_ids=None):
        self.model = model
        self.device = model.device
        self.extensions = {}
        self.config = config
        self.spans = tuple(spans)  # ((name, start, end), ...)
        self.entities = tuple(config.particles)
        self.entity_names = tuple(e.name for e in self.entities)
        self.entity_index_map = {e.name: idx for idx, e in enumerate(self.entities)}
        self.entity_spacings = tuple(float(s) for _, s, _ in entity_specs)
        self.entity_kinds = tuple(k for k, _, _ in entity_specs)
        self.n_entities = len(self.entities)
        self.n_particles = int(model.particle_count)
        self.shapes = shapes
        self.shape_ids = tuple(int(i) for i in shape_ids) if shape_ids is not None else ()

        spacing_np = np.zeros(self.n_particles, dtype=np.float32)
        init_vol_q_np = np.zeros(self.n_particles, dtype=np.int64)
        entity_of_np = np.full(self.n_particles, -1, dtype=np.int32)
        for idx, ((_, start, end), s, kind) in enumerate(zip(self.spans, self.entity_spacings, self.entity_kinds)):
            if kind.phase == 'liquid':
                spacing_np[start:end] = s
                init_vol_q_np[start:end] = int(round((float(s) ** 3) * float(VOL_SCALE)))
                fill = self.entities[idx].fill
                if fill.exact_volume:
                    quota, remainder = divmod(round(fill.volume_ml * 1.e6), end-start)
                    init_vol_q_np[start:end] = quota
                    init_vol_q_np[start:start+remainder] += 1
                entity_of_np[start:end] = idx
        self.spacing = wp.array(spacing_np, dtype=float, device=self.device)
        self.init_vol_q = wp.array(init_vol_q_np, dtype=wp.int64, device=self.device)
        self.init_vol_q_host = init_vol_q_np
        self.entity_of = wp.array(entity_of_np, dtype=int, device=self.device)
        self.entity_of_host = entity_of_np

        # Persistent checkpointed state.
        self.age = wp.zeros(self.n_particles, dtype=float, device=self.device)
        self.rem_q = wp.clone(self.init_vol_q)
        self.absorbed_stain_q = wp.zeros(max(1, self.n_entities), dtype=wp.int64, device=self.device)
        self.evaporated_q = wp.zeros(max(1, self.n_entities), dtype=wp.int64, device=self.device)
        self.drained_q = wp.zeros(max(1, self.n_entities), dtype=wp.int64, device=self.device)

        opts = getattr(config, 'particle_options', None)
        self.sink_specs = tuple(opts.sinks) if opts is not None else ()
        self.n_sinks = len(self.sink_specs)
        self.sink_absorbed_q = wp.zeros(max(1, self.n_sinks), dtype=wp.int64, device=self.device)
        self.sink_entity_q = wp.zeros(max(1, self.n_sinks * max(1, self.n_entities)), dtype=wp.int64, device=self.device)

        self._hit = wp.zeros(max(1, self.n_particles), dtype=int, device=self.device)
        self._want_q = wp.zeros(1, dtype=wp.int64, device=self.device)
        self._scale = wp.zeros(1, dtype=float, device=self.device)
        self._aabb_q = wp.zeros(6, dtype=wp.int64, device=self.device)
        self._aabb_init = wp.array(np.array([int(AABB_BIG), int(AABB_BIG), int(AABB_BIG),
                                             -int(AABB_BIG), -int(AABB_BIG), -int(AABB_BIG)], dtype=np.int64),
                                   dtype=wp.int64, device=self.device)
        self._empty_poses = wp.zeros(1, dtype=wp.transform, device=self.device)

        self._sinks = []
        self._execution = None
        self._uipc = None
        self._uipc_rebuilds = -1
        for idx, spec in enumerate(self.sink_specs):
            allowed = np.zeros(max(1, self.n_entities), dtype=np.int32)
            for ei, (ent, kind) in enumerate(zip(self.entities, self.entity_kinds)):
                if kind.phase != 'liquid':
                    continue
                if not spec.materials or ent.name in spec.materials or ent.material in spec.materials:
                    allowed[ei] = 1
            cap_q = int(round(spec.capacity_ml * 1.0e-6 * float(VOL_SCALE))) if spec.capacity_ml is not None else 0
            if spec.kind == 'drain':
                instant = 1 if spec.rate is None else 0
                rate = float(spec.rate) if spec.rate is not None else 0.0
            else:
                instant = 0
                rate = float(spec.rate) if spec.rate is not None else DEFAULT_ABSORB_RATE
            self._sinks.append(dict(
                index=idx,
                spec=spec,
                allowed=wp.array(allowed, dtype=int, device=self.device),
                cap_q=cap_q,
                instant=instant,
                rate=rate,
                is_drain=1 if spec.kind == 'drain' else 0,
                radius=float(spec.contact_radius_m) if spec.contact_radius_m is not None else 0.0,
                target_kind=None,
                body=-1,
                shape_ids=None,
                soft_span=None,
                cloth_tris=None,
                cloth_v_start=0,
                cloth_v_count=0,
            ))

        self._expiring = tuple(
            (idx, start, end - start, float(ent.max_age_s))
            for idx, (ent, (_, start, end), kind) in enumerate(zip(self.entities, self.spans, self.entity_kinds))
            if ent.max_age_s is not None and kind.phase == 'liquid' and end > start
        )

    def sources(self) -> dict:
        path = inspect.getfile(ParticleLifecycle)
        sources = {key: hashlib.sha256(file.read_bytes()).hexdigest()
                   for key,file in (('lifecycle', Path(path)), ('transfers', Path(path).with_name('transfers.py')))}
        for key, ext in self.extensions.items():
            sources[f'extension.{key}'] = hashlib.sha256(Path(inspect.getfile(type(ext))).read_bytes()).hexdigest()
        return sources

    def entity_index(self, name: str) -> int:
        return self.entity_index_map[name]

    def bind_execution(self, execution):
        """Resolve sink targets (rigid bodies, cloth_uipc meshes, soft particle spans) against the live Execution."""
        self._execution = execution
        self._uipc = effect(execution, 'cloth_uipc')
        self._uipc_rebuilds = -1
        uipc_cfg = execution.config.cloth_uipc
        uipc_cloths = {c.name for c in uipc_cfg.cloths} if uipc_cfg is not None else set()
        span_map = {name: (a, b) for name, a, b in execution.particle_spans}
        liquid_names = set(self.entity_names)
        shape_body = self.model.shape_body.numpy() if self.model.shape_count else np.zeros(0, dtype=np.int32)
        collider_set = set(self.shape_ids)

        for row in self._sinks:
            spec = row['spec']
            if spec.region is not None:
                row['target_kind'] = 'region'
                row['body'] = resolve(list(self.model.body_label), spec.body) if spec.body is not None else -1
                continue
            name = spec.body
            if name in uipc_cloths:
                row['target_kind'] = 'cloth_uipc'
            elif name in span_map and name not in liquid_names:
                row['target_kind'] = 'soft'
                row['soft_span'] = span_map[name]
            else:
                body_idx = resolve(list(self.model.body_label), name)
                sids = [int(s) for s in range(self.model.shape_count)
                        if int(shape_body[s]) == body_idx and (not collider_set or int(s) in collider_set)]
                if not sids:
                    sids = [int(s) for s in range(self.model.shape_count) if int(shape_body[s]) == body_idx]
                if not sids:
                    raise ValueError(f"particle sink {spec.name!r}: body {name!r} has no shapes")
                row['target_kind'] = 'rigid'
                row['body'] = body_idx
                row['shape_ids'] = wp.array(np.asarray(sids, dtype=np.int32), dtype=int, device=self.device)
        self._refresh_cloth_sinks()

    def _refresh_cloth_sinks(self):
        if self._uipc is None:
            return
        if self._uipc.rebuilds == self._uipc_rebuilds:
            return
        self._uipc_rebuilds = self._uipc.rebuilds
        by_name = {}
        v_off = 0
        cloth_names = getattr(self._uipc, 'cloth_names', ())
        for cname, fabric in zip(cloth_names, getattr(self._uipc, 'fabrics', ())):
            faces = np.asarray(fabric.faces, dtype=np.int32).reshape(-1) + v_off
            by_name[cname] = (
                wp.array(faces, dtype=wp.int32, device=self.device),
                v_off,
                int(fabric.base_count),
            )
            v_off += int(fabric.base_count)
        for row in self._sinks:
            if row['target_kind'] == 'cloth_uipc':
                name = row['spec'].body
                if name not in by_name:
                    raise ValueError(f"particle sink {row['spec'].name!r}: cloth_uipc cloth {name!r} not found")
                row['cloth_tris'], row['cloth_v_start'], row['cloth_v_count'] = by_name[name]

    def reset(self):
        for ext in self.extensions.values():
            ext.reset()
        self.age.zero_()
        wp.copy(self.rem_q, self.init_vol_q)
        self.absorbed_stain_q.zero_()
        self.evaporated_q.zero_()
        self.drained_q.zero_()
        self.sink_absorbed_q.zero_()
        self.sink_entity_q.zero_()

    def step_control(self, state, dt: float):
        """Advance age-based expiry and sink consumption once per control step (outside CUDA graph)."""
        if self.n_particles <= 0:
            return
        flags = self.model.particle_flags
        for ei, start, count, max_age_s in self._expiring:
            wp.launch(
                _age_evaporate, count,
                inputs=[flags, state.particle_q, state.particle_qd,
                        self.age, self.rem_q, start, ei, max_age_s, float(dt), self.evaporated_q],
                device=self.device,
            )
        for ext in self.extensions.values():
            ext.step(state, dt)
        if not self._sinks:
            return
        self._refresh_cloth_sinks()
        poses = state.body_q if (state.body_q is not None and self.model.body_count) else self._empty_poses
        for row in self._sinks:
            self._want_q.zero_()
            kind = row['target_kind']
            if kind == 'region':
                lo, hi = row['spec'].region
                wp.launch(
                    _sink_want_region, self.n_particles,
                    inputs=[flags, state.particle_q, self.init_vol_q, self.rem_q, poses,
                            row['body'], wp.vec3(*lo), wp.vec3(*hi),
                            self.entity_of, row['allowed'], row['rate'], row['instant'], float(dt),
                            self._hit, self._want_q],
                    device=self.device,
                )
            elif kind == 'rigid':
                if self.shapes is None:
                    continue
                wp.launch(
                    _sink_want_rigid_shapes, self.n_particles,
                    inputs=[flags, state.particle_q, self.spacing, self.init_vol_q, self.rem_q,
                            self.shapes, row['shape_ids'], len(row['shape_ids']), poses,
                            row['radius'], self.entity_of, row['allowed'], row['rate'], row['instant'], float(dt),
                            self._hit, self._want_q],
                    device=self.device,
                )
            elif kind == 'cloth_uipc':
                if self._uipc is None or row['cloth_tris'] is None or row['cloth_v_count'] <= 0:
                    continue
                wp.copy(self._aabb_q, self._aabb_init)
                wp.launch(
                    _points_aabb, row['cloth_v_count'],
                    inputs=[self._uipc.vertices, row['cloth_v_start'], self._aabb_q],
                    device=self.device,
                )
                n_tris = len(row['cloth_tris']) // 3
                wp.launch(
                    _sink_want_cloth, self.n_particles,
                    inputs=[flags, state.particle_q, self.spacing, self.init_vol_q, self.rem_q,
                            self._uipc.vertices, row['cloth_tris'], n_tris, self._aabb_q,
                            row['radius'], self.entity_of, row['allowed'], row['rate'], row['instant'], float(dt),
                            self._hit, self._want_q],
                    device=self.device,
                )
            elif kind == 'soft':
                s_start, s_end = row['soft_span']
                if s_end <= s_start:
                    continue
                wp.copy(self._aabb_q, self._aabb_init)
                wp.launch(
                    _points_aabb, s_end - s_start,
                    inputs=[state.particle_q, s_start, self._aabb_q],
                    device=self.device,
                )
                wp.launch(
                    _sink_want_soft, self.n_particles,
                    inputs=[flags, state.particle_q, self.spacing, self.init_vol_q, self.rem_q,
                            s_start, s_end, self._aabb_q,
                            row['radius'], self.entity_of, row['allowed'], row['rate'], row['instant'], float(dt),
                            self._hit, self._want_q],
                    device=self.device,
                )
            else:
                continue

            wp.launch(
                _sink_compute_scale, 1,
                inputs=[self._want_q, self.sink_absorbed_q, row['index'], wp.int64(row['cap_q']), self._scale],
                device=self.device,
            )
            wp.launch(
                _sink_consume, self.n_particles,
                inputs=[flags, state.particle_q, state.particle_qd, self.init_vol_q, self.rem_q,
                        self._hit, self.entity_of, self._scale, row['index'], self.n_entities,
                        row['is_drain'], row['rate'], row['instant'], float(dt),
                        self.sink_absorbed_q, self.sink_entity_q, self.drained_q],
                device=self.device,
            )

    def exchange_parcels(self, state, sink, entity, consumed, released, positions, velocities):
        from .transfers import exchange_parcels
        exchange_parcels(self, state, sink, entity, consumed, released, positions, velocities, float(PARK_Z))

    def snapshot_sinks(self) -> dict:
        """Per-sink readout: kind, body, absorbed_ml, capacity_ml, fill_fraction, and by_liquid_ml."""
        if not self.n_sinks:
            return {}
        abs_q = self.sink_absorbed_q.numpy()
        se_q = self.sink_entity_q.numpy()
        to_ml = 1.0e6 / float(VOL_SCALE)
        out = {}
        for idx, spec in enumerate(self.sink_specs):
            vol_ml = float(abs_q[idx]) * to_ml
            by_liq = {}
            for ei, ename in enumerate(self.entity_names):
                if self.entity_kinds[ei].phase == 'liquid':
                    by_liq[ename] = round(float(se_q[idx * self.n_entities + ei]) * to_ml, 6)
            out[spec.name] = dict(
                kind=spec.kind,
                body=spec.body,
                absorbed_ml=round(vol_ml, 6),
                capacity_ml=spec.capacity_ml,
                fill_fraction=round(vol_ml / spec.capacity_ml, 6) if spec.capacity_ml else None,
                by_liquid_ml=by_liq,
            )
        return out

    def entity_bookkeeping(self, name: str, active_ml: float, emitted_ml: float, surface_fluid_ml: float = 0.0) -> dict:
        """Per-liquid volume bookkeeping dict and goal keys for ``Measures.regions``."""
        ei = self.entity_index_map[name]
        to_ml = 1.0e6 / float(VOL_SCALE)
        stain_ml = float(self.absorbed_stain_q.numpy()[ei]) * to_ml
        evap_ml = float(self.evaporated_q.numpy()[ei]) * to_ml
        drain_ml = float(self.drained_q.numpy()[ei]) * to_ml
        se_q = self.sink_entity_q.numpy() if self.n_sinks else ()
        absorbed_by = {}
        sink_volumes = {}
        absorbed_sinks_ml = 0.0
        for idx, spec in enumerate(self.sink_specs):
            v = float(se_q[idx * self.n_entities + ei]) * to_ml
            sink_volumes[spec.name] = v
            if spec.kind == 'absorb':
                absorbed_sinks_ml += v
                key = spec.body or spec.name
                absorbed_by[key] = absorbed_by.get(key, 0.0) + v
                if spec.name != key:
                    absorbed_by.setdefault(spec.name, v)
        lifecycle_row = dict(
            emitted_ml=emitted_ml,
            active_ml=active_ml,
            absorbed_stain_ml=stain_ml,
            absorbed_by=absorbed_by,
            absorbed_sinks_ml=absorbed_sinks_ml,
            evaporated_ml=evap_ml,
            drained_ml=drain_ml,
        )
        if surface_fluid_ml > 0.0:
            lifecycle_row['surface_fluid_ml'] = surface_fluid_ml
        goal_volumes = {
            '@active': active_ml,
            '@emitted': emitted_ml,
            '@absorbed': stain_ml + absorbed_sinks_ml,
            '@absorbed_stain': stain_ml,
            '@evaporated': evap_ml,
            '@drained': drain_ml,
        }
        for spec, v in zip(self.sink_specs, (sink_volumes[s.name] for s in self.sink_specs)):
            goal_volumes[spec.name] = v
            if spec.kind == 'absorb':
                goal_volumes[f'@absorbed:{spec.name}'] = v
                if spec.body and spec.body != spec.name:
                    goal_volumes[f'@absorbed:{spec.body}'] = absorbed_by[spec.body]
        return lifecycle_row, goal_volumes

    def ledger(self) -> list:
        """EFF-02 rows: per tracked liquid, its initial volume equals the volume its particles still carry (active or
        parked) plus what stains, evaporation, drains and each sink took (exact int64 nL tallies, reported in mL)."""
        to_ml = 1.0e6 / float(VOL_SCALE)
        rem, stain = self.rem_q.numpy(), self.absorbed_stain_q.numpy()
        evaporated, drained = self.evaporated_q.numpy(), self.drained_q.numpy()
        by_sink = self.sink_entity_q.numpy() if self.n_sinks else ()
        rows = []
        for ei, name in enumerate(self.entity_names):
            if self.entity_kinds[ei].phase != 'liquid':
                continue
            mine = self.entity_of_host == ei
            parts = dict(particles=int(rem[mine].sum()), stains=int(stain[ei]), evaporated=int(evaporated[ei]),
                         drained=int(drained[ei]))
            parts.update((f'sink {spec.name}', int(by_sink[idx * self.n_entities + ei]))
                         for idx, spec in enumerate(self.sink_specs))
            rows.append(dict(quantity=f'{name} volume', unit='mL', initial=int(self.init_vol_q_host[mine].sum()) * to_ml,
                             sources=0., sinks=0., parts={k: v * to_ml for k, v in parts.items()}, tol_abs=1.e-9))
        return rows

    def checkpoint_arrays(self) -> dict:
        arrays = {
            'lifecycle.age': self.age,
            'lifecycle.rem_q': self.rem_q,
            'lifecycle.absorbed_stain_q': self.absorbed_stain_q,
            'lifecycle.evaporated_q': self.evaporated_q,
            'lifecycle.drained_q': self.drained_q,
        }
        if self.n_sinks:
            arrays['lifecycle.sink_absorbed_q'] = self.sink_absorbed_q
            arrays['lifecycle.sink_entity_q'] = self.sink_entity_q
        for key, ext in self.extensions.items():
            arrays.update({f'lifecycle.{key}.{name}': a for name, a in ext.checkpoint_arrays().items()})
        return arrays


class ParticleLifecycleEffect(Effect):
    """Execution effect running age-based expiry and sink consumption once per control step (after ClothUipc)."""

    info = PARTICLE_LIFECYCLE
    checks_every_step = True

    def __init__(self, execution):
        self.execution = execution
        self.system = getattr(execution.solver, 'lifecycle', None)
        if self.system is not None:
            self.system.bind_execution(execution)

    def after_control(self, state, dt):
        if self.system is not None:
            self.system.step_control(state, dt)

    def snapshot(self):
        return None

    def invariants(self, state):
        """EFF-02: the liquid volume ledger of the particle lifecycle (ParticleLifecycle.ledger)."""
        return dict(ledger=self.system.ledger() if self.system is not None else [], bounds=[], rest={}, transitions=[],
                    drawn={})

    def checkpoint(self, execution, providers):
        return None

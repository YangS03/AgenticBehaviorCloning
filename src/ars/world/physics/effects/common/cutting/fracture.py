"""Compressive contact work accumulated over one loading event per body pair."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.sim.solvers import mujoco_solver
from ars.world.physics.effects.common.cutting.effect import Cutting
from ars.world.physics.effects.common.cutting.checkpoint import CuttingCheckpoint
from ars.world.physics.effects.common.cutting.shards import impact_sites
from ars.world.physics.probes.contact_forces import normal_contact_loads

_CONTACT_LIMIT = 4096


@wp.func
def _body_point_speed_d(
    body: int,
    point: wp.vec3d,
    body_q: wp.array(dtype=wp.transform),
    local_com: wp.array(dtype=wp.vec3),
    body_qd: wp.array(dtype=wp.spatial_vector),
) -> wp.vec3d:
    if body < 0:
        return wp.vec3d(0.0, 0.0, 0.0)
    tf = body_q[body]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    pd = wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]))
    qd = wp.normalize(wp.quatd(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2]), wp.float64(q[3])))
    lc = local_com[body]
    lcd = wp.vec3d(wp.float64(lc[0]), wp.float64(lc[1]), wp.float64(lc[2]))
    center = pd + wp.quat_rotate(qd, lcd)
    tw = body_qd[body]
    lin = wp.vec3d(wp.float64(tw[0]), wp.float64(tw[1]), wp.float64(tw[2]))
    ang = wp.vec3d(wp.float64(tw[3]), wp.float64(tw[4]), wp.float64(tw[5]))
    return lin + wp.cross(ang, point - center)


@wp.func
def _body_local_point_d(
    body: int,
    point: wp.vec3d,
    body_q: wp.array(dtype=wp.transform),
) -> wp.vec3d:
    tf = body_q[body]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    pd = wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]))
    qd = wp.normalize(wp.quatd(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2]), wp.float64(q[3])))
    return wp.quat_rotate_inv(qd, point - pd)


@wp.kernel
def _sample_brittle_contacts(
    nacon_arr: wp.array(dtype=int),
    naconmax: int,
    contact_limit: int,
    contact_worldid: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_pos: wp.array(dtype=wp.vec3),
    contact_frame: wp.array(dtype=wp.mat33),
    contact_forces: wp.array(dtype=wp.spatial_vector),
    geom_shape: wp.array(dtype=wp.int32),
    shape_body: wp.array(dtype=wp.int32),
    target_mask: wp.array(dtype=wp.int32),
    local_com: wp.array(dtype=wp.vec3),
    before_q: wp.array(dtype=wp.transform),
    before_qd: wp.array(dtype=wp.spatial_vector),
    after_qd: wp.array(dtype=wp.spatial_vector),
    dt: wp.float64,
    max_records: int,
    status: wp.array(dtype=wp.int32),
    rec_meta: wp.array2d(dtype=wp.int32),
    rec_vals: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    nacon = nacon_arr[0]
    if i == 0:
        if nacon > naconmax:
            wp.atomic_max(status, 2, 1)
        elif nacon > contact_limit:
            wp.atomic_max(status, 2, 3)
    if i >= nacon or i >= contact_limit:
        return
    if contact_worldid[i] != 0:
        wp.atomic_max(status, 2, 2)
        return
    if contact_efc_address[i, 0] < 0:
        return
    g = contact_geom[i]
    g0 = g[0]
    g1 = g[1]
    if g0 < 0 or g1 < 0:
        return
    force_n = wp.float64(contact_forces[i][0])
    if force_n <= 0.0:
        return
    s0 = geom_shape[g0]
    s1 = geom_shape[g1]
    a = shape_body[s0] if s0 >= 0 else -1
    b = shape_body[s1] if s1 >= 0 else -1
    a_hit = 1 if (a >= 0 and target_mask[a] != 0) else 0
    b_hit = 1 if (b >= 0 and target_mask[b] != 0) else 0
    if a_hit == 0 and b_hit == 0:
        return

    pt = contact_pos[i]
    point = wp.vec3d(wp.float64(pt[0]), wp.float64(pt[1]), wp.float64(pt[2]))
    fr = contact_frame[i]
    normal = wp.vec3d(wp.float64(fr[0, 0]), wp.float64(fr[0, 1]), wp.float64(fr[0, 2]))

    v_old = _body_point_speed_d(a, point, before_q, local_com, before_qd) - _body_point_speed_d(
        b, point, before_q, local_com, before_qd
    )
    v_new = _body_point_speed_d(a, point, before_q, local_com, after_qd) - _body_point_speed_d(
        b, point, before_q, local_com, after_qd
    )
    s_old = wp.dot(normal, v_old)
    s_new = wp.dot(normal, v_new)
    impulse = force_n * dt
    substep = status[1]

    if a_hit != 0:
        local_a = _body_local_point_d(a, point, before_q)
        slot = wp.atomic_add(status, 0, 1)
        if slot < max_records:
            rec_meta[slot, 0] = substep
            rec_meta[slot, 1] = i
            rec_meta[slot, 2] = 0
            rec_meta[slot, 3] = a
            rec_meta[slot, 4] = b
            rec_meta[slot, 5] = s1
            rec_vals[slot, 0] = impulse
            rec_vals[slot, 1] = s_old
            rec_vals[slot, 2] = s_new
            rec_vals[slot, 3] = local_a[0]
            rec_vals[slot, 4] = local_a[1]
            rec_vals[slot, 5] = local_a[2]

    if b_hit != 0:
        local_b = _body_local_point_d(b, point, before_q)
        slot = wp.atomic_add(status, 0, 1)
        if slot < max_records:
            rec_meta[slot, 0] = substep
            rec_meta[slot, 1] = i
            rec_meta[slot, 2] = 1
            rec_meta[slot, 3] = b
            rec_meta[slot, 4] = a
            rec_meta[slot, 5] = s0
            rec_vals[slot, 0] = impulse
            rec_vals[slot, 1] = s_old
            rec_vals[slot, 2] = s_new
            rec_vals[slot, 3] = local_b[0]
            rec_vals[slot, 4] = local_b[1]
            rec_vals[slot, 5] = local_b[2]


@wp.kernel
def _inc_substep(status: wp.array(dtype=wp.int32)):
    status[1] = status[1] + 1


class _CudaContactSampler:
    """Graph-capturable per-substep brittle contact sampler on MuJoCo-Warp CUDA.

    Buffers are sized strictly from the compiled scene capacities (substeps and naconmax)
    so every substep runs inside the control-step CUDA graph with zero host syncs.
    """

    def __init__(self, execution, rigid, target_ids, geom_shape_host):
        self.device = execution.model.device
        self.rigid = rigid
        self.naconmax = int(rigid.mjw_data.naconmax)
        self.contact_limit = min(self.naconmax, _CONTACT_LIMIT)
        self.max_records = max(1, int(execution.config.substeps) * self.contact_limit * 2)

        mask = np.zeros(execution.model.body_count, dtype=np.int32)
        for body in target_ids:
            mask[body] = 1
        self.target_mask = wp.array(mask, dtype=wp.int32, device=self.device)
        self.geom_shape = wp.array(np.asarray(geom_shape_host, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.shape_body = execution.model.shape_body
        self.local_com = execution.model.body_com
        self.contact_ids = wp.array(np.arange(self.contact_limit, dtype=np.int32), dtype=wp.int32, device=self.device)
        self.contact_forces = wp.zeros(self.contact_limit, dtype=wp.spatial_vector, device=self.device)
        # status = [hit_count, substep_count, overflow_code]
        self.status = wp.zeros(3, dtype=wp.int32, device=self.device)
        self.rec_meta = wp.empty((self.max_records, 6), dtype=wp.int32, device=self.device)
        self.rec_vals = wp.empty((self.max_records, 6), dtype=wp.float64, device=self.device)

    def reset(self):
        self.status.zero_()

    def record_substep(self, before, after, dt):
        import mujoco_warp

        d = self.rigid.mjw_data
        c = d.contact
        if self.contact_limit > 0:
            mujoco_warp.contact_force(self.rigid.mjw_model, d, self.contact_ids, False, self.contact_forces)
            wp.launch(
                _sample_brittle_contacts,
                dim=self.contact_limit,
                inputs=[
                    d.nacon,
                    self.naconmax,
                    self.contact_limit,
                    c.worldid,
                    c.efc_address,
                    c.geom,
                    c.pos,
                    c.frame,
                    self.contact_forces,
                    self.geom_shape,
                    self.shape_body,
                    self.target_mask,
                    self.local_com,
                    before.body_q,
                    before.body_qd,
                    after.body_qd,
                    wp.float64(dt),
                    self.max_records,
                ],
                outputs=[self.status, self.rec_meta, self.rec_vals],
                device=self.device,
            )
        wp.launch(_inc_substep, dim=1, inputs=[], outputs=[self.status], device=self.device)

    def drain(self):
        st = self.status.numpy()
        n_hits, n_sub, code = int(st[0]), int(st[1]), int(st[2])
        if code == 1:
            raise ValueError("solver contact capacity exceeded")
        if code == 2:
            raise ValueError("single-world contact buffer contains another world")
        if code == 3:
            raise ValueError(f"more than {self.contact_limit} contacts")
        if n_hits > self.max_records:
            raise ValueError(f"brittle contact sample buffer exceeded ({n_hits} > {self.max_records})")
        if n_hits == 0:
            return n_sub, None, None
        return n_sub, self.rec_meta[:n_hits].numpy(), self.rec_vals[:n_hits].numpy()


def cutting_effect(execution, pieces):
    if any(p.spec.fracture and p.name == p.spec.name for p in pieces.parts.values()):
        return Fracture(execution, pieces)
    cutting = Cutting(pieces)
    cutting.execution = execution
    return cutting


def point_speed(body, point, centers, twists):
    if body < 0:
        return np.zeros(3)
    return twists[body, :3] + np.cross(twists[body, 3:], point - centers[body])


def compression_events(events, samples):
    loading = set()
    for key, contacts in samples.items():
        for impulse, initial, final, local in contacts:
            if max(initial, final) <= 0:
                continue
            # Integrate F_n v_closing over the compressive fraction of the step.
            closing_sum = max(0., initial) + max(0., final)
            fraction = closing_sum / (abs(initial) + abs(final))
            work = impulse * fraction * closing_sum / 2
            event = events.setdefault(key, dict(work=0., moment=[0., 0., 0.]))
            event['work'] += float(work)
            event['moment'] = (np.asarray(event['moment']) + work*local).tolist()
            if final > 0:
                loading.add(key)
    return [(key, events.pop(key)) for key in sorted(events.keys() - loading)]


class Fracture(Cutting):
    def __init__(self, execution, pieces):
        super().__init__(pieces)
        self.execution = execution
        self.rigid = mujoco_solver(execution.solver)
        self.names = list(execution.model.body_label)
        self.targets = {i: pieces.parts[name] for i, name in enumerate(self.names)
                        if name in pieces.parts and name == pieces.parts[name].spec.name and pieces.parts[name].spec.fracture}
        self.geom_shape = self.rigid.mjc_geom_to_newton_shape.numpy()[0]
        self.shape_body = execution.model.shape_body.numpy()
        self.local_centers = execution.model.body_com.numpy()
        self.events = {}
        self.pending = {}
        self._sampler = (
            _CudaContactSampler(execution, self.rigid, self.targets, self.geom_shape)
            if execution.model.device.is_cuda and not self.rigid.use_mujoco_cpu
            else None
        )

    def reset(self, states):
        self.events.clear()
        self.pending.clear()
        if self._sampler is not None:
            self._sampler.reset()

    def carry_from(self, previous, mapping):
        self.events.update({key: deepcopy(event) for key, event in previous.events.items()
                            if key.split('|', 1)[0] in self.pieces.parts})

    def checkpoint(self, execution, providers):
        return CuttingCheckpoint(execution, self.pieces, self.events)

    def _accumulate(self, samples):
        for key, event in compression_events(self.events, samples):
            name = key.split('|', 1)[0]
            if name not in self.pieces.parts:
                continue
            material = self.pieces.parts[name].spec.fracture
            if event['work'] > material.energy_j and event['work'] > self.pending.get(name, (0.,))[0]:
                self.pending[name] = event['work'], np.asarray(event['moment']) / event['work']

    def before_control(self, state):
        if self._sampler is not None:
            self._sampler.reset()

    def after_substep(self, state, dt):
        if self._sampler is not None:
            self._sampler.record_substep(self.execution.state_0, state, dt)
            return
        rows = normal_contact_loads(self.rigid)
        samples = defaultdict(list)
        if rows:
            before = self.execution.state_0
            pose = before.body_q.numpy()
            rotation = Rotation.from_quat(pose[:, 3:])
            centers = pose[:, :3] + rotation.apply(self.local_centers)
            old, new = before.body_qd.numpy(), state.body_qd.numpy()
            for geoms, point, normal, force in rows:
                shapes = self.geom_shape[geoms]
                a, b = self.shape_body[shapes]
                if a not in self.targets and b not in self.targets:
                    continue
                speeds = [float(normal @ (point_speed(a, point, centers, v) - point_speed(b, point, centers, v)))
                          for v in (old, new)]
                for body, other, other_shape in ((a, b, shapes[1]), (b, a, shapes[0])):
                    if body in self.targets:
                        name = self.names[body]
                        key = name + '|' + (self.names[other] if other >= 0 else f'@static{other_shape}')
                        local = rotation[body].inv().apply(point - pose[body, :3])
                        samples[key].append((force*dt, *speeds, local))
        self._accumulate(samples)

    def after_control(self, state, dt):
        if self._sampler is None:
            return
        n_sub, meta, vals = self._sampler.drain()
        if meta is None and not self.events:
            return
        by_substep = defaultdict(lambda: defaultdict(list))
        if meta is not None:
            order = np.lexsort((meta[:, 2], meta[:, 1], meta[:, 0]))
            for idx in order:
                sub, _, _, body, other, other_shape = (int(v) for v in meta[idx])
                row = vals[idx]
                name = self.names[body]
                key = name + '|' + (self.names[other] if other >= 0 else f'@static{other_shape}')
                by_substep[sub][key].append((float(row[0]), float(row[1]), float(row[2]), row[3:6].copy()))
        for sub in range(n_sub):
            self._accumulate(by_substep.get(sub, {}))

    def cuts(self):
        cuts = []
        for name, (energy, point) in sorted(self.pending.items()):
            part = self.pieces.parts[name]
            material = part.spec.fracture
            count = min(material.max_fragments, 2 + int(energy/material.energy_j))
            cuts.append((name, impact_sites(part, point, count)))
        self.pending.clear()
        return cuts

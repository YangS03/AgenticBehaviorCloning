"""Render-topology layout and state/contact readouts for ClothUipc."""
import numpy as np
from ars.base.contracts.physics.contacts import ShellContact

from ars.world.physics.backends.uipc.extension import render_layout as new_layout


def outside_bounds(transform, extent, lower, upper, gap):
    radius = np.abs(transform[:3, :3]) @ extent + gap
    center = transform[:3, 3]
    return np.any((center + radius < lower) | (center - radius > upper))


def predict_proxy_frames(effect):
    """Free affine predictions from the solver state at the beginning of this IPC step."""
    import uipc.builtin as builtin
    from uipc.core import AffineBodyStateAccessorFeature
    if not effect.driven:
        return []
    accessor = effect.world.features().find(AffineBodyStateAccessorFeature)
    # World.retrieve() refreshes proxy transforms. The live velocities require the state accessor.
    accessor.copy_to(effect.affine_state)
    state = effect.affine_state.instances()
    velocity = state.find(builtin.velocity).view().reshape(-1, 4, 4)
    return [effect._transform(p) + effect.h * velocity[p.affine_index] for p in effect.driven]


def add_proxy_contacts(effect, predicted, load, gap):
    """Read the affine momentum balance only on proxies in active IPC contacts."""
    from uipc.core import ContactSystemFeature
    from uipc.geometry import Geometry
    if gap is not None:
        points = effect._read_cloth()
        lower, upper = points.min(0), points.max(0)
    active = []
    for i, proxy in enumerate(effect.driven):
        current = effect._transform(proxy)
        effect.history[i, 1] = effect.history[i, 0]
        effect.history[i, 0] = current[:3, 3]
        if gap is None or not outside_bounds(current, proxy.extent, lower, upper, gap):
            active.append((i, proxy, current))
    if not active:
        return
    contact = effect.world.features().find(ContactSystemFeature)
    end = max(p.vertex_offset + len(p.vertices) for p in effect.driven)
    touching = np.zeros(end, dtype=bool)
    for kind in contact.contact_primitive_types():
        geometry = Geometry()
        contact.contact_gradient(kind, geometry)
        rows = geometry.instances()
        if rows.size():
            ids = rows.find('i').view().ravel()
            touching[ids[(ids >= 0) & (ids < end)]] = True
    k = effect.config.proxy_stiffness
    for i, proxy, current in active:
        if not touching[proxy.vertex_offset:proxy.vertex_offset + len(proxy.vertices)].any():
            continue
        accel = (current - predicted[i]) / effect.h**2
        delta = current - proxy.aim[0]
        load[i, :3] += proxy.mass * (accel[:3, 3] - effect.gravity) + k * delta[:3, 3]
        # Integral of (A r) × (A'' r) over the hull includes angular and gyroscopic inertia.
        strength = effect.config.proxy_rotation_factor * k / proxy.mass
        moment = (accel[:3, :3] + strength * delta[:3, :3]) @ proxy.second @ current[:3, :3].T
        load[i, 3:] += [moment[2, 1] - moment[1, 2], moment[0, 2] - moment[2, 0], moment[1, 0] - moment[0, 1]]


def cloth_render_layout(effect):
    """(surfaces, shells, offset) of the cloths' base meshes: a back side for a cloth with back_color, a shell for a
    plastic-bending cloth (both need its rest UV)."""
    surfaces, shells, offset = [], [], 0
    for cloth, name, fabric, color, r, rest_uv in zip(
            effect.config.cloths, effect.cloth_names, effect.fabrics, effect.cloth_colors, effect.cloth_radius, effect.cloth_rest_uv):
        surfaces.append((name, offset, offset + fabric.base_count, fabric.base_faces, color))
        back = getattr(cloth, 'back_color', None)
        if back is not None and rest_uv is not None:
            half = .35 * float(r)
            shells.extend([(name, rest_uv, half), (f'{name}:back', rest_uv, half)])
            surfaces.append((f'{name}:back', offset, offset + fabric.base_count, np.ascontiguousarray(fabric.base_faces[:, ::-1]), back))
        elif getattr(cloth, 'plastic_bending', None) is not None and rest_uv is not None:
            shells.append((name, rest_uv, 0.))
        offset += fabric.base_count
    return surfaces, shells, offset


def render_layout(effect):
    """Fixed render topology: each cloth's base mesh, then what the extensions lay out (render_layout) in their order."""
    layout = new_layout(*cloth_render_layout(effect))
    effect.ext.call('render_layout', layout)
    effect.render_shells = tuple(layout.shells)
    effect.render_strands = tuple(layout.strands)
    effect.render_materials = tuple(layout.materials)
    effect.render_surfaces = tuple(layout.surfaces)
    effect.render_count = layout.offset


def snapshot_particles(effect):
    """Particle-state fields (ars.particle-state.v4) of the cloth vertices: positions, velocities, a span per cloth and
    the named sets (`cloth/set` -> global indices)."""
    names = effect.cloth_names + [name for name, *_ in effect.extras]
    offsets = np.cumsum([0] + effect.counts + [count for _, count, _, _ in effect.extras])
    spans = [{'name': n, 'start': int(s), 'end': int(e)} for n, s, e in zip(names, offsets[:-1], offsets[1:])]
    sets = {k: [int(i) + int(start) for i in v]
            for start, cloth in zip(offsets, effect.cloth_sets) for k, v in cloth.items()}
    return dict(schema='ars.particle-state.v4', particle_q=effect.positions.tolist(),
                particle_qd=effect.velocities.tolist(), particle_spans=spans, particle_sets=sets)


def snapshot(effect):
    """snapshot()['cloth_uipc'] (frame, steps, tolerance, cloth vertex counts, proxies) and what the extensions add
    (snapshot), then the filled-shell loads of a boundary scene; or an extension's whole snapshot (snapshot_replace)."""
    replaced = effect.ext.first('snapshot_replace')
    if replaced is not None:
        return replaced
    result = {'cloth_uipc': dict(frame=int(effect.world.frame()), steps_per_control=effect.steps, dt=effect.h,
                                 tolerance=effect.config.tolerance, cloths=dict(zip(effect.cloth_names, effect.counts)),
                                 proxies=len(effect.proxies))}
    result = effect.ext.fold('snapshot', result)
    if effect.boundary:
        result['particle_loads'] = {name: force.tolist() for name, (force, _) in effect.body_wrenches().items()}
        result['filled_shells'] = {effect.cloth_names[0]: effect.boundary.readout(effect.positions)}
    return result


def contact_rows(effect):
    """Per-body reaction-load rows matching observe/cloth_state contact format."""
    labels = list(effect.model.body_label)
    counts = {}
    for p in effect.driven:
        counts[p.body] = counts.get(p.body, 0) + 1
    rows = []
    for b in effect.bodies:
        f = effect.wrench[b, :3]
        mag = float(np.linalg.norm(f))
        if mag <= 1e-6:
            continue
        rows.append(dict(body=str(labels[b]), rows=int(counts.get(b, 1)),
                         normal_N=mag, tangent_N=float(np.linalg.norm(f[:2])), Fz_N=float(f[2])))
    return rows


def body_wrenches(effect):
    """{body label: (force N, torque N*m about the body COM)} the cloth applied over the last control step."""
    labels = list(effect.model.body_label)
    return {labels[b]: (effect.wrench[b, :3].copy(), effect.wrench[b, 3:].copy()) for b in effect.bodies}


_UIPC_STENCIL_SIZES = {'PT': 4, 'EE': 4, 'PE': 3, 'PP': 2}


def _project_onto_simplex(p: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Barycentric weights of closest point on vertex (1), edge (2), or triangle (3) ``verts`` to ``p``."""
    m = len(verts)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    if m == 2:
        ab = verts[1] - verts[0]
        d2 = float(np.dot(ab, ab))
        t = float(np.clip(np.dot(p - verts[0], ab) / d2, 0.0, 1.0)) if d2 > 1e-18 else 0.5
        return np.array([1.0 - t, t], dtype=np.float64)
    a, b, c = verts[0], verts[1], verts[2]
    ab, ac, ap = b - a, c - a, p - a
    d11, d12, d22 = float(np.dot(ab, ab)), float(np.dot(ab, ac)), float(np.dot(ac, ac))
    denom = max(d11 * d22 - d12 * d12, 1e-18)
    d1, d2 = float(np.dot(ap, ab)), float(np.dot(ap, ac))
    s = float(np.clip((d22 * d1 - d12 * d2) / denom, 0.0, 1.0))
    t = float(np.clip((d11 * d2 - d12 * d1) / denom, 0.0, 1.0))
    if s + t > 1.0:
        inv = 1.0 / (s + t)
        s, t = s * inv, t * inv
    return np.array([1.0 - s - t, s, t], dtype=np.float64)


def _contact_map(effect):
    cache = getattr(effect, '_contact_map_cache', None)
    if cache is not None and cache[0] == effect.rebuilds:
        return cache[1:]
    max_v = 0
    cloth_ranges = []
    offsets = np.cumsum([0] + list(effect.counts))
    for i, _ in enumerate(effect.cloth_names):
        if i >= len(effect.cloth_slots):
            continue
        off = int(np.asarray(effect.cloth_slots[i].geometry().meta().find('global_vertex_offset').view()).item())
        cnt = int(effect.counts[i])
        cloth_ranges.append((off, off + cnt, i, int(offsets[i])))
        max_v = max(max_v, off + cnt)
    proxy_ranges = []
    for p_idx, proxy in enumerate(effect.proxies):
        if proxy.slot is None:
            continue
        off = int(np.asarray(proxy.slot.geometry().meta().find('global_vertex_offset').view()).item())
        cnt = len(proxy.vertices)
        proxy_ranges.append((off, off + cnt, p_idx))
        max_v = max(max_v, off + cnt)
    vc = np.full(max_v, -1, dtype=np.int32)
    vl = np.full(max_v, -1, dtype=np.int32)
    vp = np.full(max_v, -1, dtype=np.int32)
    vpr = np.full(max_v, -1, dtype=np.int32)
    vpl = np.full(max_v, -1, dtype=np.int32)
    for off, end, c_id, pos_off in cloth_ranges:
        n = end - off
        vc[off:end] = c_id
        vl[off:end] = np.arange(n, dtype=np.int32)
        vp[off:end] = np.arange(pos_off, pos_off + n, dtype=np.int32)
    for off, end, p_idx in proxy_ranges:
        n = end - off
        vpr[off:end] = p_idx
        vpl[off:end] = np.arange(n, dtype=np.int32)
    effect._contact_map_cache = (effect.rebuilds, vc, vl, vp, vpr, vpl)
    return vc, vl, vp, vpr, vpl


def shell_contacts(effect, cloth_names=None) -> list[ShellContact]:
    """Read active IPC shell-rigid normal contacts from libuipc ContactSystemFeature with barycentric UV."""
    if effect.world is None:
        return []
    vc, vl, vp, vpr, vpl = _contact_map(effect)
    n_map = len(vc)
    if n_map == 0:
        return []
    from uipc.core import ContactSystemFeature
    from uipc.geometry import Geometry
    csf = effect.world.features().find(ContactSystemFeature)
    if csf is None:
        return []

    wanted = ({effect.cloth_names.index(n) for n in cloth_names if n in effect.cloth_names}
              if cloth_names is not None else set(range(len(effect.cloth_names))))
    if not wanted:
        return []

    inv_h2 = 1.0 / (effect.h * effect.h)
    proxy_T = [effect._transform(p) if p.slot is not None else None for p in effect.proxies]
    body_qd = getattr(effect, '_last_body_qd', None)
    body_q = getattr(effect, '_last_body_q', None)
    results: list[ShellContact] = []

    for pt in csf.contact_primitive_types():
        if not pt.endswith('+N'):
            continue
        k = _UIPC_STENCIL_SIZES.get(pt.split('+')[0])
        if k is None or k == 1:
            continue
        g = Geometry()
        csf.contact_gradient(pt, g)
        inst = g.instances()
        if inst.size() == 0:
            continue
        idx = np.asarray(inst.find('i').view()).ravel()
        if len(idx) % k:
            continue
        grad = np.asarray(inst.find('grad').view()).reshape(-1, k, 3)
        idx_s = idx.reshape(-1, k)
        in_range = (idx_s >= 0) & (idx_s < n_map)
        safe = np.clip(idx_s, 0, n_map - 1)
        c_ids = np.where(in_range, vc[safe], -1)
        p_ids = np.where(in_range, vpr[safe], -1)
        rows = np.flatnonzero((c_ids >= 0).any(axis=1) & (p_ids >= 0).any(axis=1))
        for row in rows:
            c_cols = [m for m in range(k) if int(c_ids[row, m]) in wanted]
            p_cols = [m for m in range(k) if int(p_ids[row, m]) >= 0]
            if not c_cols or not p_cols:
                continue
            c_id = int(c_ids[row, c_cols[0]])
            p_idx = int(p_ids[row, p_cols[0]])
            proxy = effect.proxies[p_idx]
            T = proxy_T[p_idx]
            if T is None:
                continue
            f_cloth = np.zeros(3, dtype=np.float64)
            for m in c_cols:
                f_cloth -= grad[row, m] * inv_h2
            load = float(np.linalg.norm(f_cloth))
            if load <= 1e-9:
                continue
            normal = f_cloth / load

            # Proxy contact point in world space (average of proxy vertices in this stencil).
            p_pts = np.array([T[:3, :3] @ proxy.vertices[int(vpl[int(idx_s[row, m])])] + T[:3, 3] for m in p_cols],
                             dtype=np.float64)
            p_world = p_pts.mean(axis=0)

            # Cloth simplex vertices, UVs, and velocities in this stencil (unique cloth verts).
            c_gids = [int(idx_s[row, m]) for m in c_cols]
            c_pos = np.array([effect.positions[int(vp[gv])] for gv in c_gids], dtype=np.float64)
            c_vel = np.array([effect.velocities[int(vp[gv])] for gv in c_gids], dtype=np.float64)
            rest_uv = effect.cloth_rest_uv[c_id]
            c_uv = np.array([rest_uv[int(vl[gv])] for gv in c_gids], dtype=np.float64)
            w = _project_onto_simplex(p_world, c_pos[:3])
            pt_w = w @ c_pos[:len(w)]
            uv_w = w @ c_uv[:len(w)]
            v_cloth = w @ c_vel[:len(w)]

            v_proxy = np.zeros(3, dtype=np.float64)
            if proxy.body >= 0 and body_qd is not None and body_q is not None and proxy.body < len(body_qd):
                v_lin = body_qd[proxy.body, :3].astype(np.float64)
                w_ang = body_qd[proxy.body, 3:6].astype(np.float64)
                from ars.base.contracts.world_frame import rotation_matrix
                r_b = np.asarray(rotation_matrix(body_q[proxy.body, 3:7]), dtype=np.float64)
                com_w = body_q[proxy.body, :3].astype(np.float64) + r_b @ effect.com[proxy.body]
                v_proxy = v_lin + np.cross(w_ang, pt_w - com_w)

            results.append(ShellContact(
                cloth_name=effect.cloth_names[c_id],
                shape=int(proxy.shape),
                body=int(proxy.body),
                point_world=(float(pt_w[0]), float(pt_w[1]), float(pt_w[2])),
                cloth_uv=(float(uv_w[0]), float(uv_w[1])),
                normal_world=(float(normal[0]), float(normal[1]), float(normal[2])),
                normal_force=load,
                rel_velocity=(float(v_proxy[0] - v_cloth[0]), float(v_proxy[1] - v_cloth[1]),
                              float(v_proxy[2] - v_cloth[2])),
            ))
    return results


def cloth_rest_bounds(effect, name: str):
    i = effect.cloth_names.index(name)
    uv = effect.cloth_rest_uv[i]
    return ((float(uv[:, 0].min()), float(uv[:, 1].min())), (float(uv[:, 0].max()), float(uv[:, 1].max())))


def cloth_live_mesh(effect, name: str):
    i = effect.cloth_names.index(name)
    return effect.cloth_positions(name), effect.cloth_rest_uv[i].copy(), effect.fabrics[i].base_faces.copy()


def cloth_edge_uvs(effect, name: str) -> np.ndarray:
    i = effect.cloth_names.index(name)
    topo = np.asarray(effect.cloth_slots[i].geometry().edges().topo().view(), dtype=np.int64).reshape(-1, 2)
    uv = effect.cloth_rest_uv[i]
    return 0.5 * (uv[topo[:, 0]] + uv[topo[:, 1]])


def set_edge_bending_scale(effect, name: str, scales: np.ndarray) -> bool:
    """Scale per-edge bending stiffness of cloth ``name`` and rebuild libuipc world preserving live state."""
    import uipc.builtin as builtin
    scales_arr = np.clip(np.asarray(scales, dtype=np.float64).ravel(), 1e-4, 1.0)
    prev = effect.edge_bending_scales.get(name)
    if prev is not None and prev.shape == scales_arr.shape and np.allclose(prev, scales_arr, atol=1e-6):
        return False
    # Snapshot current cloth vertices/velocities and proxy transforms/velocities into live fabrics/proxies.
    for fabric, slot in zip(effect.fabrics, effect.cloth_slots):
        geom = slot.geometry()
        fabric.x = np.asarray(geom.positions().view()).reshape(-1, 3).copy()
        vel = geom.vertices().find(builtin.velocity)
        fabric.v = (np.asarray(vel.view()).reshape(-1, 3).copy() if vel is not None
                    else np.zeros_like(fabric.x))
    for proxy in effect.proxies:
        if proxy.slot is None:
            continue
        geom = proxy.slot.geometry()
        proxy.T = np.asarray(geom.transforms().view())[0].reshape(4, 4).copy()
        vel = geom.instances().find(builtin.velocity)
        proxy.vel = (np.asarray(vel.view())[0].reshape(4, 4).copy() if vel is not None
                     else np.zeros((4, 4), dtype=np.float64))
    effect.edge_bending_scales[name] = scales_arr.copy()
    effect.rebuilds += 1
    effect._build()
    effect._positions(velocity=False)
    effect.vertices.assign(effect._render_vertices().astype(np.float32))
    return True

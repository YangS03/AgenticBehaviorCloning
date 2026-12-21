"""Translate solved contacts to strokes on declared surfaces."""
import numpy as np

from ars.base.contracts.physics.effects import WIPING, Effect, effect
from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.physics.effects.common.wiping.contamination import Stroke, SurfaceField, tool_vector
from ars.base.sim.solvers import mujoco_solver
from ars.world.assets.geometry.tessellate import tessellate


class RigidContacts:
    def __init__(self, execution, fields, tools):
        import warp as wp
        self.rigid = mujoco_solver(execution.solver)
        if self.rigid is None:
            raise ValueError("rigid wiping requires MuJoCo")
        if execution.config.mujoco_integrator == "rk4":
            raise ValueError("wiping requires a solved contact sample outside RK4 internal stages")
        model = execution.model
        self.device = model.device
        mapping = self.rigid.mjc_geom_to_newton_shape.numpy()[0]
        self.shapes = wp.array(mapping, dtype=int, device=self.device)
        from ars.world.physics.effects.common.wiping.wipe_kernels import Atlas
        active = [shape for shape, declarations in tools.items() if declarations]
        self.atlases = wp.array([fields[shape].wipe_atlas for shape in active], dtype=Atlas, device=self.device)
        surface_ids = np.full(model.shape_count, -1, dtype=np.int32)
        surface_ids[active] = np.arange(len(active))
        self.surface_ids = wp.array(surface_ids, device=self.device)
        self.surface_geoms = np.isin(mapping, active)
        self.tool_geoms = np.zeros(len(mapping), dtype=bool)
        bodies = model.shape_body.numpy()
        params = np.zeros((len(active), model.body_count, 4), dtype=np.float32)
        for index, shape in enumerate(active):
            for body, tool in tools[shape].items():
                params[index, body] = tool_vector(tool)
                self.tool_geoms |= (mapping >= 0) & (bodies[mapping] == body)
        self.params = wp.array(params, dtype=wp.vec4, device=self.device)
        self.check_overflow = execution.config.solver != "mujoco"
        self.model = model
        self.commands = {}
        if self.rigid.use_mujoco_cpu:
            self.wrench = np.zeros(6)
            self.capacity = 0
        else:
            d = self.rigid.mjw_data
            self.ids = wp.array(np.arange(d.naconmax, dtype=np.int32), device=self.device)
            self.forces = wp.empty(d.naconmax, dtype=wp.spatial_vector, device=self.device)

    def _cpu_contacts(self):
        import mujoco
        import warp as wp
        d = self.rigid.mj_data
        c = d.contact
        geoms = c.geom
        a, b = geoms.T
        matches = np.flatnonzero((c.efc_address >= 0) & ((self.surface_geoms[a] & self.tool_geoms[b])
                                                          | (self.surface_geoms[b] & self.tool_geoms[a])))
        n = len(matches)
        if not n:
            return None
        if n > self.capacity:
            self.capacity = max(n, 16)
            self.host = [wp.zeros(self.capacity, dtype=t, device="cpu") for t in
                         (wp.vec2i, wp.vec3, wp.mat33, wp.spatial_vector)]
            self.views = [array.numpy() for array in self.host]
            self.count = wp.zeros(1, dtype=int, device="cpu")
            self.count_view = self.count.numpy()
            self.buffers = [self.count, *self.host]
            self.inputs = [array.to(self.device) for array in self.buffers]
            self.commands.clear()
        pairs, points, frames, forces = self.views
        pairs[:n] = geoms[matches]
        points[:n] = c.pos[matches]
        frames[:n] = c.frame[matches].reshape(n, 3, 3)
        for j, i in enumerate(matches):
            mujoco.mj_contactForce(self.rigid.mj_model, d, i, self.wrench)
            forces[j, 0] = self.wrench[0]
        self.count_view[0] = n
        if self.device.is_cuda:
            for dest, src in zip(self.inputs, self.buffers):
                wp.copy(dest, src, count=min(n, src.size))
        return self.capacity, self.inputs

    def step(self, state, dt):
        import warp as wp
        from ars.world.physics.effects.common.wiping.wipe_kernels import rigid_strokes
        if self.rigid.use_mujoco_cpu:
            result = self._cpu_contacts()
            if result is None:
                return
            size, contacts = result
        else:
            import mujoco_warp
            d = self.rigid.mjw_data
            if self.check_overflow and np.any(d.overflow.numpy() & MUJOCO_CAPACITY_BITS):
                raise ValueError("incomplete MuJoCo-Warp contact sample")
            size = d.naconmax
            mujoco_warp.contact_force(self.rigid.mjw_model, d, self.ids, False, self.forces)
            contacts = [d.nacon, d.contact.geom, d.contact.pos, d.contact.frame, self.forces]
        key = state.body_q.ptr, dt
        if key not in self.commands:
            self.commands[key] = wp.launch(rigid_strokes, size, inputs=[self.atlases, self.surface_ids, dt,
                *contacts, self.shapes, self.params, self.model.shape_body, self.model.shape_transform,
                state.body_q, state.body_qd, self.model.body_com], device=self.device, record_cmd=True)
        self.commands[key].launch()


class SoftContacts:
    def __init__(self, execution):
        self.solver = execution.solver
        self.observables = None
        self.reason = None
        self.fba = execution.config.fba is not None
        if self.fba:
            self.dt = 1 / (execution.config.control_hz * execution.config.substeps)
            return
        solver = getattr(self.solver,"soft",self.solver)
        if execution.config.host is not None or not hasattr(solver,"observables"):
            self.reason = "soft solver does not export contact-resolved force and slip"
            return
        self.contacts = self.solver.contacts if execution.config.one_way is not None else execution.contacts
        kind = solver.ObservableKind.CONTACT_F
        if kind not in solver.supported_observables:
            self.reason = "soft solver does not support CONTACT_F"
            return
        self.observables = solver.observables([kind],contacts=self.contacts)
        if execution.config.one_way is not None:
            self.solver.contact_observables = self.observables
        if execution.config.solver == 'vbd':
            execution.solve_options = {**execution.solve_options, 'observables': self.observables}

    def samples(self, declared, motion):
        if self.reason:
            return
        if not self.fba:
            c = self.contacts
            n = int(c.soft_contact_count.numpy()[0])
            if n > c.soft_contact_max:
                raise ValueError("incomplete VBD contact sample")
            if not n:
                return
            ids, weights, shapes, points, normals = (a.numpy()[:n] for a in (c.soft_contact_indices,
                c.soft_contact_barycentric,c.soft_contact_shape,c.soft_contact_body_pos,c.soft_contact_normal))
            speeds = (motion.state.particle_qd.numpy()[ids] * weights[...,None]).sum(1)
            forces = self.observables.contact_f.numpy()[c.rigid_contact_max:c.rigid_contact_max+n,:3]
            for indices, shape, point, normal, force, speed in zip(ids,shapes,points,normals,forces,speeds):
                if shape not in declared or indices[0] not in declared[shape]:
                    continue
                body = motion.bodies[shape]
                if body >= 0:
                    pose = motion.poses[body]
                    point = pose[:3] + np.asarray(rotation_matrix(pose[3:])) @ point
                yield shape, declared[shape][indices[0]], point, normal, -np.dot(force,normal), speed
            return
        soft = getattr(self.solver,"soft",self.solver)
        if hasattr(self.solver,"samples"):
            rows = self.solver.samples[-1]
        else:
            reactions = soft.contact_reactions(dt=self.dt,sample_time=0.)
            rows = dict(shape_indices=reactions.shape_indices,anchors_world=reactions.anchors,forces_world=reactions.forces)
        count = soft._contact_count
        external = soft._contact_shape_d.numpy()[:count] >= 0
        particles = soft._contact_particle_d.numpy()[:count][external]
        speeds = motion.state.particle_qd.numpy()
        velocity = speeds[particles] * soft._contact_alpha_d.numpy()[:count][external, None]
        if soft._contact_extra is not None:
            indices, weights = (a.numpy()[:count][external] for a in soft._contact_extra)
            velocity += (speeds[indices] * weights[..., None]).sum(1)
        normals = soft._contact_normal_d.numpy()[:count][external]
        for shape, point, force, normal, particle, speed in zip(rows['shape_indices'], rows['anchors_world'],
                rows['forces_world'], normals, particles, velocity, strict=True):
            if shape in declared and particle in declared[shape]:
                yield shape, declared[shape][particle], np.array(point), normal, -np.dot(force, normal), speed


_UIPC_STENCIL_SIZES = {"PP": 2, "PE": 3, "PT": 4, "EE": 4, "PH": 1}


class UipcContacts:
    """Reads per-vertex normal contact forces between libuipc cloth shells and mirrored proxy shapes (or the
    implicit ground halfplane) from libuipc's ContactSystemFeature and yields stroke samples matching SoftContacts."""

    def __init__(self, execution):
        self.execution = execution
        self._effect = None
        self._rebuilds = -1
        self._vert_cloth = np.zeros(0, dtype=np.int32)
        self._vert_pos = np.zeros(0, dtype=np.int32)
        self._vert_shape = np.zeros(0, dtype=np.int32)
        self._ground_shape = -1

    def _bind(self):
        if self._effect is None:
            self._effect = effect(self.execution, "cloth_uipc")
            if self._effect is None:
                return None
        uipc = self._effect
        if self._rebuilds == uipc.rebuilds:
            return uipc
        self._rebuilds = uipc.rebuilds
        max_v = 0
        cloth_ranges = []
        offsets = np.cumsum([0] + list(uipc.counts))
        for i, name in enumerate(uipc.cloth_names):
            if i >= len(uipc.cloth_slots):
                continue
            slot = uipc.cloth_slots[i]
            off = int(np.asarray(slot.geometry().meta().find("global_vertex_offset").view()).item())
            count = int(uipc.counts[i])
            cloth_ranges.append((off, off + count, i, int(offsets[i])))
            max_v = max(max_v, off + count)
        proxy_ranges = []
        for proxy in uipc.proxies:
            if proxy.slot is None:
                continue
            off = int(np.asarray(proxy.slot.geometry().meta().find("global_vertex_offset").view()).item())
            count = len(proxy.vertices)
            proxy_ranges.append((off, off + count, int(proxy.shape)))
            max_v = max(max_v, off + count)
        vert_cloth = np.full(max_v, -1, dtype=np.int32)
        vert_pos = np.full(max_v, -1, dtype=np.int32)
        vert_shape = np.full(max_v, -1, dtype=np.int32)
        for off, end, c_id, pos_off in cloth_ranges:
            vert_cloth[off:end] = c_id
            vert_pos[off:end] = np.arange(pos_off, pos_off + (end - off), dtype=np.int32)
        for off, end, shape_id in proxy_ranges:
            vert_shape[off:end] = shape_id
        self._vert_cloth, self._vert_pos, self._vert_shape = vert_cloth, vert_pos, vert_shape
        self._ground_shape = -1
        if uipc.config.ground and uipc.scene_config.implicit_ground:
            import newton
            model = self.execution.model
            types = model.shape_type.numpy()
            bodies = model.shape_body.numpy()
            for s in range(model.shape_count):
                if int(bodies[s]) == -1 and newton.GeoType(int(types[s])).name == "PLANE":
                    self._ground_shape = s
                    break
        return uipc

    def samples(self, declared, motion):
        uipc = self._bind()
        if uipc is None or not len(self._vert_cloth):
            return
        from uipc.core import ContactSystemFeature
        from uipc.geometry import Geometry
        csf = uipc.world.features().find(ContactSystemFeature)
        if csf is None:
            return
        inv_h2 = 1.0 / (uipc.h * uipc.h)
        n_map = len(self._vert_cloth)
        vc, vp, vs = self._vert_cloth, self._vert_pos, self._vert_shape
        accum = {}
        for pt in csf.contact_primitive_types():
            if not pt.endswith("+N"):
                continue
            k = _UIPC_STENCIL_SIZES.get(pt.split("+")[0])
            if k is None:
                continue
            g = Geometry()
            csf.contact_gradient(pt, g)
            inst = g.instances()
            if inst.size() == 0:
                continue
            idx = np.asarray(inst.find("i").view()).ravel()
            grad = np.asarray(inst.find("grad").view()).reshape(-1, 3)
            if k == 1:  # point-halfplane (implicit ground)
                shape = self._ground_shape
                if shape not in declared:
                    continue
                valid = (idx >= 0) & (idx < n_map)
                for m in np.flatnonzero(valid):
                    v = int(idx[m])
                    c_id = int(vc[v])
                    if c_id < 0 or uipc.cloth_names[c_id] not in declared[shape]:
                        continue
                    key = (shape, c_id, int(vp[v]))
                    f = -grad[m] * inv_h2
                    if key in accum:
                        accum[key] += f
                    else:
                        accum[key] = f.copy()
                continue
            if len(idx) % k:
                continue
            idx_s = idx.reshape(-1, k)
            grad_s = grad.reshape(-1, k, 3)
            in_range = (idx_s >= 0) & (idx_s < n_map)
            safe = np.clip(idx_s, 0, n_map - 1)
            c_ids = np.where(in_range, vc[safe], -1)
            s_ids = np.where(in_range, vs[safe], -1)
            rows = np.flatnonzero((c_ids >= 0).any(axis=1) & (s_ids >= 0).any(axis=1))
            for row in rows:
                shapes_hit = s_ids[row]
                shape = int(shapes_hit[shapes_hit >= 0][0])
                if shape not in declared:
                    continue
                row_tools = declared[shape]
                for m in range(k):
                    c_id = int(c_ids[row, m])
                    if c_id < 0 or uipc.cloth_names[c_id] not in row_tools:
                        continue
                    key = (shape, c_id, int(vp[int(idx_s[row, m])]))
                    f = -grad_s[row, m] * inv_h2
                    if key in accum:
                        accum[key] += f
                    else:
                        accum[key] = f.copy()
        for (shape, c_id, pos_i), force in accum.items():
            load = float(np.linalg.norm(force))
            if load <= 0.0:
                continue
            normal = force / load
            yield shape, declared[shape][uipc.cloth_names[c_id]], uipc.positions[pos_i], normal, load, uipc.velocities[pos_i]


class LiquidContacts:
    """Evaluates liquid-particle stain deposition and flow-driven rinsing on declared contaminated surfaces."""

    def __init__(self, execution, fields, rules_by_shape):
        import warp as wp
        from ars.world.physics.core.particles.geometry import Shapes
        from ars.world.physics.core.particles.registry import REGISTRY
        from ars.world.physics.core.particles.seeding import recipe
        model = execution.model
        device = model.device
        self.device = device
        self.model = model
        self.fields = fields
        entities = {e.name: e for e in execution.config.particles}
        span_map = {name: (int(begin), int(end)) for name, begin, end in execution.particle_spans}
        spacing_host = np.zeros(model.particle_count, dtype=np.float32)
        for entity in execution.config.particles:
            _, s, _ = recipe(entity)
            start, end = span_map[entity.name]
            spacing_host[start:end] = float(s)
        self.spacing = wp.array(spacing_host, dtype=float, device=device)
        shapes = Shapes()
        shapes.kind, shapes.body = model.shape_type, model.shape_body
        shapes.local, shapes.scale = model.shape_transform, model.shape_scale
        shapes.mesh = model.shape_source_ptr
        shapes.lower, shapes.upper = model.shape_collision_aabb_lower, model.shape_collision_aabb_upper
        self.shapes = shapes
        # Dummy 1-element body buffers for scenes with static surfaces and zero dynamic rigid bodies.
        self._empty_poses = wp.zeros(1, dtype=wp.transform, device=device)
        self._empty_twists = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        self._empty_com = wp.zeros(1, dtype=wp.vec3, device=device)
        self.lifecycle = getattr(execution.solver, "lifecycle", None)
        self.scratch = {}
        self.consume_scratch = {}
        self.rules = []
        for shape_idx, rules in rules_by_shape.items():
            if not rules:
                continue
            field = fields[shape_idx]
            texels = field.initial.size
            self.scratch[shape_idx] = (
                wp.zeros(texels, dtype=wp.int64, device=device),
                wp.zeros(texels, dtype=wp.int64, device=device),
            )
            if field.can_consume:
                self.consume_scratch[shape_idx] = (
                    wp.zeros(texels, dtype=wp.int64, device=device),
                    wp.zeros(texels, dtype=wp.int64, device=device),
                    wp.zeros(texels, dtype=float, device=device),
                )
            for rule in rules:
                name = rule["particle"]
                entity = entities.get(name)
                if entity is None:
                    raise ValueError(f"contaminated surface {field.spec['name']}: unknown liquid particle {name!r}")
                kind = REGISTRY.get(entity.material)
                if kind is None or kind.phase != "liquid":
                    raise ValueError(
                        f"contaminated surface {field.spec['name']}: particle {name!r} ({entity.material}) is not a liquid"
                    )
                start, end = span_map[name]
                count = end - start
                color = rule.get("color")
                if color is None:
                    color = entity.color if entity.color is not None else kind.color
                consume = bool(rule["mode"] == "deposit" and rule.get("consume", True))
                entry = dict(
                    shape=shape_idx,
                    field=field,
                    mode=0 if rule["mode"] == "deposit" else 1,
                    consume=consume,
                    entity_idx=self.lifecycle.entity_index(name) if (consume and self.lifecycle is not None) else -1,
                    start=start,
                    count=count,
                    rate=float(rule["rate"]),
                    radius=float(rule["radius"]),
                    min_speed=float(rule["min_speed"]),
                    min_vol_m3=float(rule["min_volume_ml"]) * 1.0e-6,
                    max_level=float(rule.get("max_level", 1.0)),
                    absorbency=float(rule.get("absorbency", 1.0)),
                    absorption_depth_m=float(rule.get("absorption_depth_m", 0.008)),
                    stain_depth_m=float(rule.get("stain_depth_m", 0.0003)),
                    color=wp.vec3(float(color[0]), float(color[1]), float(color[2])),
                )
                if consume and count > 0:
                    entry["hit_texel"] = wp.full(count, -1, dtype=int, device=device)
                    entry["hit_wsum"] = wp.zeros(count, dtype=float, device=device)
                    entry["hit_local_p"] = wp.zeros(count, dtype=wp.vec3, device=device)
                    entry["hit_local_n"] = wp.zeros(count, dtype=wp.vec3, device=device)
                self.rules.append(entry)

    def step(self, state, dt):
        import warp as wp
        from ars.world.physics.effects.common.wiping.liquid_kernels import (
            apply_liquid_deposit, apply_liquid_deposit_absorbed, apply_liquid_rinse,
            liquid_deposit_consume, liquid_deposit_scale, liquid_deposit_want, liquid_surface_contacts,
        )
        poses = state.body_q if (state.body_q is not None and self.model.body_count) else self._empty_poses
        twists = state.body_qd if (state.body_qd is not None and self.model.body_count) else self._empty_twists
        com = self.model.body_com if (self.model.body_com is not None and self.model.body_count) else self._empty_com
        flags = self.model.particle_flags
        for rule in self.rules:
            if rule["count"] <= 0:
                continue
            field = rule["field"]
            film_q, flux_q = self.scratch[rule["shape"]]
            texels = field.initial.size
            if rule["consume"] and self.lifecycle is not None:
                want_q, abs_q, texel_scale = self.consume_scratch[rule["shape"]]
                wp.launch(
                    liquid_deposit_want, rule["count"],
                    inputs=[field.wipe_atlas, self.shapes, rule["shape"], poses, twists, com,
                            state.particle_q, state.particle_qd, flags, self.spacing, self.lifecycle.init_vol_q, self.lifecycle.rem_q,
                            rule["start"], rule["radius"], rule["min_speed"], rule["rate"], rule["absorbency"],
                            float(dt), film_q, want_q, rule["hit_texel"], rule["hit_wsum"],
                            rule["hit_local_p"], rule["hit_local_n"]],
                    device=self.device,
                )
                wp.launch(
                    liquid_deposit_scale, texels,
                    inputs=[field.texel_area, field.absorbed_vol, film_q, want_q,
                            rule["radius"], rule["min_vol_m3"], rule["absorbency"],
                            rule["absorption_depth_m"], texel_scale],
                    device=self.device,
                )
                wp.launch(
                    liquid_deposit_consume, rule["count"],
                    inputs=[field.wipe_atlas, state.particle_q, state.particle_qd, flags, self.spacing,
                            self.lifecycle.init_vol_q, self.lifecycle.rem_q, rule["hit_texel"], rule["hit_wsum"], rule["hit_local_p"],
                            rule["hit_local_n"], texel_scale, rule["start"], rule["entity_idx"],
                            rule["radius"], rule["rate"], rule["absorbency"], float(dt),
                            abs_q, self.lifecycle.absorbed_stain_q],
                    device=self.device,
                )
                wp.launch(
                    apply_liquid_deposit_absorbed, texels,
                    inputs=[field.wipe_atlas, field.color_array, field.texel_area, field.absorbed_vol,
                            abs_q, rule["stain_depth_m"], rule["max_level"], rule["color"]],
                    device=self.device,
                )
                continue
            wp.launch(
                liquid_surface_contacts, rule["count"],
                inputs=[field.wipe_atlas, self.shapes, rule["shape"], poses, twists, com,
                        state.particle_q, state.particle_qd, flags, self.spacing,
                        rule["start"], rule["mode"], rule["radius"], rule["min_speed"], float(dt),
                        film_q, flux_q],
                device=self.device,
            )
            if rule["mode"] == 0:
                wp.launch(
                    apply_liquid_deposit, texels,
                    inputs=[field.wipe_atlas, field.color_array, film_q,
                            rule["rate"], rule["radius"], rule["min_vol_m3"], rule["max_level"],
                            float(dt), rule["color"]],
                    device=self.device,
                )
            else:
                wp.launch(
                    apply_liquid_rinse, texels,
                    inputs=[field.wipe_atlas, film_q, flux_q,
                            rule["rate"], rule["radius"], rule["min_vol_m3"], float(dt)],
                    device=self.device,
                )


class SurfaceMotion:
    def __init__(self, owner, state):
        self.state = state
        self.bodies = owner.bodies
        self.poses = state.body_q.numpy() if state.body_q is not None else ()
        self.twists = state.body_qd.numpy() if state.body_qd is not None else ()
        self.com = owner.com

    def velocity(self, body, point):
        if body < 0:
            return np.zeros(3)
        pos = self.poses[body]
        center = pos[:3] + np.asarray(rotation_matrix(pos[3:])) @ self.com[body]
        linear, angular = self.twists[body].reshape(2, 3)
        return linear + np.cross(angular, point-center)


POLISH_SYNC = 10  # control steps between reads of the polish fields' revisions (a device sync each)


def _validate_wiping_tool(config, surface_name, name, *, allow_uipc_cloths=False):
    """Reject non-wiping entity kinds with a clear build-time error naming the tool.

    ``allow_uipc_cloths=True`` admits ``cloth_uipc`` cloths and rinds (for the parallel ``UipcContacts`` path)
    while continuing to reject particles, cables, rods and non-cloth ``cloth_uipc`` sub-entities.
    """
    for entity in getattr(config, "particles", ()):
        if entity.name == name:
            raise ValueError(
                f"wiping surface {surface_name!r}: unsupported tool {name!r} "
                f"(particle entity {entity.material!r} cannot be used as a wiping tool); declare liquid interactions under 'liquids'"
            )
    for cable in getattr(config, "cables", ()):
        if cable.name == name:
            raise ValueError(
                f"wiping surface {surface_name!r}: unsupported tool {name!r} "
                f"(cable cannot be used as a wiping tool)"
            )
    for rod in getattr(config, "rods", ()):
        if rod.name == name:
            raise ValueError(
                f"wiping surface {surface_name!r}: unsupported tool {name!r} "
                f"(rod cannot be used as a wiping tool)"
            )
    uipc = getattr(config, "cloth_uipc", None)
    if uipc is not None:
        uipc_cloths = {c.name for c in uipc.cloths} | ({uipc.rind.name} if uipc.rind is not None else set())
        if name in uipc_cloths:
            if not allow_uipc_cloths:
                raise ValueError(
                    f"wiping surface {surface_name!r}: unsupported tool {name!r} "
                    f"(cloth_uipc cloth is not supported as a wiping tool without UipcContacts)"
                )
            return
        for kind, items in (
            ("cloth_uipc film", uipc.films),
            ("cloth_uipc soft_substrate", uipc.soft_substrates),
            ("cloth_uipc cargo", uipc.cargo),
            ("cloth_uipc needle", uipc.needles),
            ("cloth_uipc thread", uipc.threads),
        ):
            if any(item.name == name for item in items):
                raise ValueError(
                    f"wiping surface {surface_name!r}: unsupported tool {name!r} "
                    f"({kind} cannot be used as a wiping tool)"
                )


class Wiping(Effect):
    info = WIPING

    def __init__(self, execution):
        import newton
        model = execution.model
        self.execution = execution
        self.environment_version = None
        self.bodies = model.shape_body.numpy()
        self.com = model.body_com.numpy() if model.body_count else ()
        self._snapshots = {}
        self.fields, self.tools, self.soft_tools, self.uipc_tools, self.liquid_rules = {}, {}, {}, {}, {}
        spans = {name: range(begin, end) for name, begin, end in execution.particle_spans}
        soft_names = {c.name for c in execution.config.cloths} | {s.name for s in execution.config.softs}
        soft_tool_names = set()
        uipc_cfg = execution.config.cloth_uipc
        uipc_names = (
            {c.name for c in uipc_cfg.cloths}
            | ({uipc_cfg.rind.name} if uipc_cfg.rind is not None else set())
        ) if uipc_cfg is not None else set()
        for spec in execution.config.contaminated_surfaces:
            index = resolve(list(model.shape_label),spec["shape"])
            scale = model.shape_scale.numpy()[index]
            kind = newton.GeoType(int(model.shape_type.numpy()[index])).name
            uv = None
            if kind in ("MESH", "CONVEX_MESH"):
                source = model.shape_source[index]
                vertices, faces = source.vertices * scale, source.indices.reshape(-1, 3)
                if source.uvs is not None and len(source.uvs) == len(vertices):
                    uv = source.uvs
            elif kind=="PLANE" and min(scale[:2])<=0:
                if "region" not in spec:
                    raise ValueError("an unbounded plane needs a finite contamination region")
                lo, hi = np.asarray(spec["region"])[:,:2]
                vertices, faces = tessellate("PLANE",(hi-lo)/2)
                vertices[:,:2] += (lo+hi)/2
            else:
                vertices, faces = tessellate(kind, scale)
            self.fields[index] = SurfaceField(spec, vertices, faces, uv, model.device)
            rigid, soft, uipc = {}, {}, {}
            for tool in spec["tools"]:
                name = tool["body"]
                _validate_wiping_tool(execution.config, spec["name"], name, allow_uipc_cloths=True)
                if name in uipc_names:
                    uipc[name] = tool
                elif name in soft_names and name in spans:
                    soft.update(dict.fromkeys(spans[name], tool))
                    soft_tool_names.add(name)
                else:
                    rigid[resolve(list(model.body_label),name)] = tool
            self.tools[index], self.soft_tools[index], self.uipc_tools[index] = rigid, soft, uipc
            self.liquid_rules[index] = spec.get("liquids", ())
        self.rigid = RigidContacts(execution, self.fields, self.tools) if any(self.tools.values()) else None
        self.soft = SoftContacts(execution) if any(self.soft_tools.values()) else None
        if self.soft is not None and self.soft.reason:
            raise ValueError(
                f"wiping: unsupported soft tool(s) {sorted(soft_tool_names)}: {self.soft.reason}"
            )
        self.uipc = UipcContacts(execution) if any(self.uipc_tools.values()) else None
        self.liquids = LiquidContacts(execution, self.fields, self.liquid_rules) if any(self.liquid_rules.values()) else None
        # Polish surfaces (sorted shapes): the shape's sliding friction follows the mean polish p as a + b p
        # (SurfaceField.friction_line). Every POLISH_SYNC control steps it is summed on the device from the mask and
        # written through the execution's model writer (no host readback); torsional and rolling friction stay as
        # built. ``polish_mu`` [k] (checkpoint state) changes only on control steps that are multiples of POLISH_SYNC,
        # so a restored run continues with the same friction at the same steps.
        self.polish = sorted(index for index, field in self.fields.items() if "polish" in field.spec)
        if self.polish:
            self._start_polish(execution)

    def _start_polish(self, execution):
        import warp as wp
        from ars.world.physics.core.execution.model_writes import model_writer
        from ars.world.physics.effects.common.wiping.wipe_kernels import masked_row_sums, sum_rows
        model, device = execution.model, execution.model.device
        mu = model.shape_material_mu.numpy()
        self._polish_writer = model_writer(execution, "shape_material_mu", self.polish)
        self._polish_lines = [self.fields[i].friction_line(float(mu[i])) for i in self.polish]
        self._polish_area = [wp.array(self.fields[i].area.ravel(), dtype=float, device=device) for i in self.polish]
        self._polish_rows = [wp.zeros(self.fields[i].atlas.n, dtype=float, device=device) for i in self.polish]
        self._polish_total = wp.zeros(len(self.polish), dtype=float, device=device)
        self.polish_mu = wp.zeros(len(self.polish), dtype=float, device=device)
        for k, index in enumerate(self.polish):  # the untouched mask's weighted sum, in the order sync sums later
            field = self.fields[index]
            wp.launch(masked_row_sums, field.atlas.n, inputs=[field.wipe_atlas.mask, self._polish_area[k], field.atlas.n,
                      self._polish_rows[k]], device=device)
            wp.launch(sum_rows, 1, inputs=[self._polish_rows[k], field.atlas.n, self._polish_total, k], device=device)
        self.sync_polish_friction()

    def carry_from(self, previous, mapping):
        import warp as wp
        for field, old in zip(self.fields.values(), previous.fields.values(), strict=True):
            source = old.wipe_atlas
            wp.copy(field.wipe_atlas.mask, source.mask)
            if old.has_color_map and field.has_color_map:
                wp.copy(field.color_array, old.color_array)
            if field.absorbed_vol is not None:
                wp.copy(field.absorbed_vol, old.absorbed_vol)
            wp.copy(field.wipe_atlas.revision, source.revision)
        if self.polish:
            self.sync_polish_friction()

    def sync_polish_friction(self):
        """Recompute every polish surface's sliding friction from its mask on the device and write it to the model."""
        import warp as wp
        from ars.world.physics.effects.common.wiping.wipe_kernels import masked_row_sums, polish_friction
        device = self.execution.model.device
        for k, index in enumerate(self.polish):
            field, (a, b) = self.fields[index], self._polish_lines[k]
            n = field.atlas.n
            wp.launch(masked_row_sums, n, inputs=[field.wipe_atlas.mask, self._polish_area[k], n, self._polish_rows[k]],
                      device=device)
            wp.launch(polish_friction, 1, inputs=[self._polish_rows[k], n, self._polish_total, k, a, b, self.polish_mu],
                      device=device)
        self.write_polish_friction()

    def write_polish_friction(self):
        """Write ``polish_mu`` into the model rows of the polish shapes (execution.model_writes.ModelWriter)."""
        self._polish_writer.write(self.polish_mu)

    def friction(self, surface):
        """Current sliding friction of polish surface ``surface``'s shape."""
        index = next(i for i, f in self.fields.items() if f.spec["name"] == surface)
        return float(self.execution.model.shape_material_mu.numpy()[index])

    def _apply_samples(self, samples, motion, dt):
        for shape, tool, point, normal, load, speed in samples:
            body = self.bodies[shape]
            relative = speed - motion.velocity(body, point)
            slide = relative - normal * np.dot(relative, normal)
            pose = self.transforms[shape]
            pos, rotation = pose[:3], np.asarray(rotation_matrix(pose[3:]))
            if body >= 0:
                parent = motion.poses[body]
                basis = np.asarray(rotation_matrix(parent[3:]))
                pos, rotation = parent[:3] + basis @ pos, basis @ rotation
            self.fields[shape].wipe(Stroke((point-pos) @ rotation, dt * slide @ rotation,
                                          normal @ rotation, load), tool)

    def after_control(self, state, dt):
        if self.rigid:
            self.rigid.step(state, dt)
        if self.liquids:
            self.liquids.step(state, dt)
        if self.polish and (self.execution.step_count + 1) % POLISH_SYNC == 0:
            self.sync_polish_friction()
        if self.soft is None and self.uipc is None:
            return
        if self.environment_version != self.execution.environment_version:
            self.transforms = self.execution.model.shape_transform.numpy()
            self.environment_version = self.execution.environment_version
        motion = SurfaceMotion(self, state)
        if self.soft is not None:
            self._apply_samples(self.soft.samples(self.soft_tools, motion), motion, dt)
        if self.uipc is not None:
            self._apply_samples(self.uipc.samples(self.uipc_tools, motion), motion, dt)

    def snapshot(self):
        import base64
        import zlib
        rows = {}
        for field in self.fields.values():
            name = field.spec["name"]
            revision = field.revision
            row = self._snapshots.get(name)
            if row is None or row["revision"] != revision:
                mask = field.mask
                pixels = np.rint(mask * 255).astype(np.uint8)
                row = dict(revision=revision, remaining=field.remaining(mask=mask),
                           regions={r: field.remaining(r, mask=mask) for r in field.regions},
                           mask=base64.b64encode(zlib.compress(pixels.tobytes(), 1)).decode("ascii"))
                if field.has_color_map:
                    rgb = np.rint(np.clip(field.color_map, 0., 1.) * 255).astype(np.uint8)
                    row["color"] = base64.b64encode(zlib.compress(rgb.tobytes(), 1)).decode("ascii")
                if "polish" in field.spec:
                    row["polish"] = dict(polished=1 - row["remaining"], gloss_at_least=field.gloss_at_least(mask=mask),
                                         regions={r: field.gloss_at_least(r, mask=mask) for r in field.regions})
                self._snapshots[name] = row
            rows[name] = row.copy()
        return dict(surface_state=rows)

    def invariants(self, state):
        """EFF-04: every contamination texel stays a coverage fraction in [0, 1] (a field is not conserved: wiping
        removes it, deposits add it, so it has no ledger)."""
        bounds = []
        for field in self.fields.values():
            mask = field.mask
            name = field.spec["name"]
            bounds += [dict(signal=f'{name} coverage above 1', unit='fraction', value=float(mask.max(initial=0.)) - 1.,
                            limit=1e-6, limit_source='coverage fraction (float32 rounding)', window='manipulation'),
                       dict(signal=f'{name} coverage below 0', unit='fraction', value=-float(mask.min(initial=0.)),
                            limit=1e-6, limit_source='coverage fraction (float32 rounding)', window='manipulation')]
        return dict(ledger=[], bounds=bounds, rest={}, transitions=[], drawn={})

    def checkpoint(self, execution, providers):
        from ars.world.physics.effects.common.wiping.checkpoint import WipingCheckpoint
        return WipingCheckpoint(self)

    def render(self):
        return self.fields

    def reset(self, states):
        for field in self.fields.values():
            field.reset_color()
            field.restore(field.initial)
        if self.polish:
            self.sync_polish_friction()

    def read(self, surface="", mask=False):
        rows = []
        for field in self.fields.values():
            name = field.spec["name"]
            if surface and surface != name:
                continue
            row = dict(surface=name, remaining=field.remaining(),
                       regions={r: field.remaining(r) for r in field.regions})
            if "polish" in field.spec:
                # polished: mean polish of the marked area; gloss_mean: its mean gloss; friction: the shape's now
                weights = field.area * field.marked
                gloss = 1 - field.finish()[0]
                row.update(polished=1 - row["remaining"], gloss_mean=float((weights * gloss).sum() / max(weights.sum(), 1.e-30)),
                           friction=self.friction(name))
            if mask:
                row["mask_png"] = field.thumbnail()
            rows.append(row)
        return dict(surfaces=rows, soft_contact_reason=self.soft.reason if self.soft else None)

"""libuipc cloth (EFFECTS 'cloth_uipc', SceneConfig.cloth_uipc): libuipc owns the shells; the Newton bodies they touch
are mirrored into libuipc as affine bodies (ABD) and get the cloth's contact wrench back.

Order per control step (one control step = n libuipc steps of h = 1 / (control_hz · n), h <= max_dt):
  before_control  read body_q/body_qd; for each libuipc step aim every driven proxy (and every hoop clamp) at its pose
                  extrapolated to the end of that step (constant twist), advance + retrieve, read the proxy poses; the
                  cloth's mean contact wrench over the n steps goes to a held WrenchFeed
                  (world.physics.coupling.wrench_feed, pairing uipc_mujoco).
  before_substep  add that wrench to body_f (a kernel on fixed buffers, so it stays inside a captured CUDA graph).
So MuJoCo integrates the control step with the load libuipc computed for the same interval (staggered, no extra lag).

Each driven proxy follows its aim through a SoftTransformConstraint. Its contact wrench follows from the affine
momentum balance, including rotational inertia. A proxy outside IPC's contact stencils contributes zero.

Hoops: a hooped cloth's rim vertices follow the hoop through SoftPositionConstraint springs of clamp_stiffness each (a
fixed hoop fixes them); the springs' sum goes back to the hoop as a wrench.

Extensions (backends/uipc/extension.py): the effects only libuipc runs (effects/uipc/) plug in through named extension
points; the registry hands their classes over and this module names none of them. Extension surfaces follow the cloths
(`positions`, the render block); their reaction on rigid hosts joins the proxies' wrench.

Changing topology (an extension with changes_topology, e.g. embroidery punctures): when an extension asks for it after
a control step, this effect rebuilds the libuipc world from its own state (positions, velocities, body transforms) and
records the time in rebuild_seconds. A libuipc dump cannot restore a world whose vertex count changed, so checkpoints
and reset of these scenes save that state and rebuild (backends/uipc/checkpoint.py).
"""
import math
from pathlib import Path
import shutil
import tempfile
import weakref

import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import CLOTH_UIPC, Effect
from ars.world.assets.shapes.shell import cloth_surface, open_edge_vertices
from ars.world.physics.backends.uipc import readout as uipc_readout
from ars.world.physics.backends.uipc.shell_load import install as install_shell_load
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.physics.backends.uipc.checkpoint import dump_frame, load_state, recover_frame, save_state
from ars.world.physics.backends.uipc.extension import Extensions
from ars.world.physics.backends.uipc.fabric import Fabric, apply_bending, cloth_rest_uv
from ars.world.physics.backends.uipc.proxies import ABD_STIFFNESS, build_planes, pose_matrix as _matrix, proxy_layout, read_body

# Newton tolerances (pyuipc 0.0.30 Scene config paths). TIGHT is the default: FAST gives wrong contact-force readouts.
# TIGHT's linear tol_rate is relative to the whole system's initial residual, which a driven proxy tracking a moving
# body (a pouring pitcher) dominates even far from any cloth: at 1e-4 the cloth part of each Newton step was then left
# inexact, and the bag of test_particles_cloth_coexist drifted 3e-4..4e-2 m from a replay of the same 30 steps (2e-6
# with no moving proxy). 1e-6 brings it back to 2e-6..1e-5 m (README, run-to-run nondeterminism).
TOLERANCES = {
    'tight': {'newton.velocity_tol': 1e-4, 'newton.transrate_tol': 1e-4, 'linear_system.tol_rate': 1e-6,
              'linear_system.fem_preconditioner': 'mas'},
    'fast': {'newton.velocity_tol': .5, 'newton.transrate_tol': 10., 'linear_system.tol_rate': 1e-4,
             'linear_system.fem_preconditioner': 'mas'},
}   # extensions add their own presets (backends/uipc/extension.py, tolerances)


def _set(config, path, value):
    keys = path.split('.')
    for key in keys[:-1]:
        config = config[key]
    config[keys[-1]] = value


def _rotate(omega, angle_time):
    """Rotation matrix of the constant angular velocity omega applied for angle_time seconds (Rodrigues)."""
    axis = np.asarray(omega, dtype=np.float64) * angle_time
    angle = float(np.linalg.norm(axis))
    if angle < 1e-12:
        return np.eye(3)
    k = axis / angle
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * skew @ skew


def cloth_local(cloth):
    """Local vertices (float64 [n, 3]) and faces (int32 [m, 3]) of a UipcCloth before its pose (an extension builds the
    meshes of the cloths it owns: cloth_mesh)."""
    vertices, faces = cloth_surface(cloth)
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def cloth_mesh(cloth):
    """World vertices (float64 [n, 3]) and faces (int32 [m, 3]) of a UipcCloth."""
    vertices, faces = cloth_local(cloth)
    rotation = np.asarray(rotation_matrix(cloth.quaternion))
    return vertices @ rotation.T + np.asarray(cloth.position), faces


def resolve_uipc_sets(cloth, local_vertices, offset):
    """Bind named ParticleSets against entity-local rest positions: (global_sets, fixed_local_indices)."""
    n = len(local_vertices)
    sets, fixed = {}, set()
    for selector in cloth.sets:
        if selector.indices is not None:
            local = np.asarray(selector.indices, dtype=np.int32)
            if np.any(local >= n):
                raise ValueError(f'cloth_uipc {cloth.name}: particle index outside entity')
        else:
            local = np.flatnonzero((local_vertices[:, selector.axis] >= selector.lower)
                                   & (local_vertices[:, selector.axis] <= selector.upper)).astype(np.int32)
        if not len(local):
            raise ValueError(f'cloth_uipc {cloth.name}: particle set {selector.name!r} selects no nodes')
        if selector.name in cloth.fixed_sets:
            if fixed.intersection(local.tolist()):
                raise ValueError(f'cloth_uipc {cloth.name}: fixed particle sets overlap')
            fixed.update(local.tolist())
        sets[f'{cloth.name}/{selector.name}'] = (local + offset).tolist()
    return sets, np.asarray(sorted(fixed), dtype=np.int32)


def mean_edge(vertices, faces):
    corners = vertices[faces]
    return float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).mean())


class ClothUipc(Effect):
    info = CLOTH_UIPC

    def __init__(self, execution, settings=None, boundary=None, extensions=()):
        self.execution = execution
        scene_config = execution.config
        self.boundary = boundary
        config = self.config = settings or scene_config.cloth_uipc
        model = self.model = execution.model
        self.scene_config = scene_config
        control_dt = 1. / scene_config.control_hz
        self.steps = max(1, math.ceil(control_dt / config.max_dt - 1e-9))
        self.h = control_dt / self.steps
        self.gravity = np.array([0., 0., scene_config.gravity])
        device = model.device
        if device.is_cuda:
            self.ordinal = device.ordinal
        elif wp.is_cuda_available():
            self.ordinal = wp.get_cuda_device().ordinal
        else:
            raise ValueError('cloth_uipc needs a CUDA device')
        self.workspace = Path(tempfile.mkdtemp(prefix='cloth-uipc-'))
        self._cleanup = weakref.finalize(self, shutil.rmtree, str(self.workspace), True)
        self.rebuilds = 0
        self.rebuild_seconds = 0.
        # The effects only libuipc runs (backends/uipc/extension.py), in the order the registry passed them.
        self.ext = Extensions(self, extensions)
        self.topology_changes = self.ext.changes_topology()

        self.control_dt = control_dt
        local_meshes = [boundary.geometry] if boundary else [self._local_mesh(c) for c in config.cloths]
        meshes = local_meshes if boundary else [(v @ np.asarray(rotation_matrix(c.quaternion)).T + np.asarray(c.position), f)
                  for c, (v, f) in zip(config.cloths, local_meshes)]
        edges = [mean_edge(v, f) for v, f in meshes]
        d_hat = config.d_hat
        if d_hat is None:
            d_hat = self.ext.first('contact_gap_fixed')
            if d_hat is None:
                d_hat = self.ext.fold('contact_gap', min(2e-3, .25 * min(edges)) if edges else None)
                if d_hat is None:   # no cloth and no extension surface: min() of nothing raises ValueError
                    d_hat = min(2e-3, .25 * min(edges))
            d_hat = self.ext.fold('contact_gap_cap', d_hat)
        self.d_hat = d_hat
        extra = self.ext.concat('extra_cloths')
        self.cloth_names = [c.name for c in config.cloths] + [name for name, _ in extra]
        self.cloth_colors = [c.color for c in config.cloths]
        self.cloth_radius = [c.thickness if c.thickness is not None else min(1e-3, .15 * e)
                             for c, e in zip(config.cloths, edges)]
        self.fabrics = [self._fabric(c, v, f) for c, (v, f) in zip(config.cloths, meshes)]
        self.cloth_rest = [v.copy() for v, _ in meshes]
        # No rest UV (nor hinges) for boundary shells, disks and the cloths an extension builds without a flat layout
        # (rest_layout).
        self.cloth_rest_uv = [None if boundary or c.radius is not None or self.ext.first('rest_layout', c) is False
                              else cloth_rest_uv(c, v, f) for c, (v, f) in zip(config.cloths, meshes)]
        self.cloth_sets, self.cloth_fixed, offset = [], [], 0
        for cloth, (local_v, _) in zip(config.cloths, local_meshes):
            sets, fixed = resolve_uipc_sets(cloth, local_v, 0)
            self.cloth_sets.append(sets)
            self.cloth_fixed.append(fixed)
        self.shell_collider = None
        self.ext.call('fabrics_ready')
        self.initial_q = execution._initial.body_q.numpy()
        self._last_body_q, self._last_body_qd, self.edge_bending_scales = self.initial_q.copy(), np.zeros((len(self.initial_q), 6)), {}
        proxy_layout(self, self.initial_q)
        self._build()
        if scene_config.particles and not boundary:
            from ars.world.physics.coupling.liquid_shell import ShellCollider
            self.shell_collider = ShellCollider.bind(execution, self, self.steps)
        self.driven = [p for p in self.proxies if not p.fixed]
        self.bodies = sorted({p.body for p in self.driven} | {c['body'] for c in self.clamps if not c['fixed']}
                             | set(self.ext.concat('driven_bodies')))
        self.com = model.body_com.numpy() if model.body_count else np.zeros((0, 3))
        from ars.base.contracts.physics.coupling import UIPC_MUJOCO
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        self.feed = WrenchFeed(model, UIPC_MUJOCO)
        self.wrench = np.zeros((int(model.body_count), 6))
        # Keep the last two proxy centres for checkpoint compatibility.
        centres = np.array([self._transform(p)[:3, 3] for p in self.driven]).reshape(-1, 3)
        self.history = np.stack([centres, centres], axis=1)
        self._read_state()
        self.counts = [len(f.x) for f in self.fabrics] + [count for _, count in extra]
        self.extras = [(name, len(points), faces, color) for name, points, faces, color in self._extra_surfaces()]
        self.positions = self._read_cloth()
        self.velocities = np.zeros_like(self.positions)
        self._render_layout()
        self.vertices = wp.array(self._render_vertices().astype(np.float32), dtype=wp.vec3, device=device)
        self.proxy_force = np.zeros((len(self.driven), 6))
        self.hoop_force = np.zeros((len(self.clamps), 6))
        self.step_seconds = 0.
        self._initial = save_state(self) if self.topology_changes else dump_frame(self)

    def _local_mesh(self, cloth):
        """Local vertices and faces of a cloth: an extension's (cloth_mesh), else cloth_local."""
        mesh = self.ext.first('cloth_mesh', cloth)
        return cloth_local(cloth) if mesh is None else mesh

    def extension(self, name):
        """The extension `name` of this scene (backends/uipc/extension.py), or None."""
        return self.ext.by_name.get(name)

    def carry_from(self, previous, mapping):
        from ars.world.physics.backends.uipc.checkpoint import carry_cloth
        carry_cloth(self, previous, mapping)

    def _fabric(self, cloth, vertices, faces):
        """Fabric of a cloth: design frame = the cloth's local XY about its position."""
        rotation = np.asarray(rotation_matrix(cloth.quaternion))
        local = (vertices - np.asarray(cloth.position)) @ rotation
        if cloth.radius is not None:
            centre = np.zeros(2)
        else:
            centre = .5 * (local[:, :2].min(axis=0) + local[:, :2].max(axis=0))
        clamped = np.zeros(len(vertices), dtype=bool)
        if cloth.hoop is not None:
            clamped = open_edge_vertices(faces, len(vertices))
        fabric = Fabric(cloth.position, rotation[:, :2], centre, 1. - cloth.pretension, local[:, :2], vertices,
                        faces, clamped)
        rest = self.ext.first('fabric_rest', cloth, fabric)
        if rest is not None:
            fabric.rest = rest
        elif cloth.surface is not None or self.boundary:
            fabric.rest = vertices.copy()
        # Front (+local Z) sign of each base face, for drawing the pattern on the front.
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        fabric.front = np.sign(np.einsum('ij,j->i', np.cross(b - a, c - a), rotation[:, 2]))
        return fabric

    def _update_clamps(self):
        for clamp in self.clamps:
            fabric = self.fabrics[clamp['cloth']]
            index = np.flatnonzero(fabric.clamped)
            # Clamped points sit where the unstrained design puts them at the start, in the hoop frame.
            world = fabric.origin + fabric.design[index] @ fabric.axes.T
            start = clamp['start']
            clamp['index'], clamp['local'] = index, (world - start[:3, 3]) @ start[:3, :3]

    def _build(self, carry_geometry=None):
        """(Re)create the libuipc engine, scene and world from the effect's state."""
        import time
        import uipc.builtin as builtin
        from uipc import Logger, view
        from uipc.constitution import (AffineBodyConstitution, DiscreteShellBending, ElasticModuli2D,
                                       SoftPositionConstraint, SoftTransformConstraint, StrainLimitingBaraffWitkinShell)
        from uipc.core import AffineBodyStateAccessorFeature, Engine, Scene, World
        from uipc.geometry import flip_inward_triangles, halfplane, label_surface, label_triangle_orient, tetmesh, trimesh
        start = time.perf_counter()
        Logger.set_level(Logger.Level.Warn)
        config, scene_config, h = self.config, self.scene_config, self.h
        if getattr(self, 'world', None) is not None:
            self.world = self.scene = self.engine = None
        root = self.workspace / f'build{self.rebuilds}'
        root.mkdir(parents=True, exist_ok=True)
        engine_config = Engine.default_config()
        engine_config['gpu']['device'] = self.ordinal
        engine_config['extras']['gui']['enable'] = False
        self.engine = Engine('cuda', str(root), engine_config)
        self.world = World(self.engine)
        uipc_config = Scene.default_config()
        uipc_config['dt'] = h
        uipc_config['gravity'] = [[0.], [0.], [float(scene_config.gravity)]]
        uipc_config['contact']['d_hat'] = self.d_hat
        for path, value in {**TOLERANCES, **self.ext.tolerances}[config.tolerance].items():
            _set(uipc_config, path, value)
        self.ext.call('build_begin', uipc_config)
        scene = self.scene = Scene(uipc_config)
        tabular = scene.contact_tabular()
        R = config.contact_resistance
        tabular.default_model(config.cloth_friction, R)
        cloth_element = tabular.create('cloth')
        tabular.insert(cloth_element, cloth_element, config.cloth_friction, R)
        rigid = []
        ground = None
        if config.ground and scene_config.implicit_ground:
            ground = tabular.create('ground')
            tabular.insert(cloth_element, ground, scene_config.ground_friction, R)
            rigid.append(ground)
            plane = halfplane(np.array([[0.], [0.], [scene_config.ground_height]]), np.array([[0.], [0.], [1.]]))
            ground.apply_to(plane)
            scene.objects().create('ground').geometries().create(plane)
        colliders = []
        for n, collider in enumerate(self.colliders):
            element = tabular.create(f'collider{n}')
            tabular.insert(cloth_element, element, collider.friction, R)
            for other in rigid:
                tabular.insert(element, other, 0., R, False)
            tabular.insert(element, element, 0., R, False)
            rigid.append(element)
            colliders.append(element)

        # Cloths.
        self.cloth_slots, self.shell_loads = [], []
        shell, bending = StrainLimitingBaraffWitkinShell(), DiscreteShellBending()
        for i, (cloth, fabric, r) in enumerate(zip(config.cloths, self.fabrics, self.cloth_radius)):
            mesh = trimesh(fabric.rest, fabric.faces)
            label_surface(mesh)
            young = cloth.stretch_stiffness * (1 - cloth.poisson ** 2) / (2 * r)
            density = cloth.areal_density / (2 * r)
            shell.apply_to(mesh, stretch_moduli=ElasticModuli2D.youngs_poisson(young, cloth.poisson),
                           shear_moduli=ElasticModuli2D.youngs_poisson(cloth.shear_young, cloth.poisson),
                           mass_density=density, thickness=r)
            if cloth.bending > 0:
                apply_bending(cloth, mesh, bending)
                if cloth.name in self.edge_bending_scales and (bs := mesh.edges().find('bending_stiffness')) is not None:
                    view(bs)[:] = np.asarray(bs.view(), dtype=np.float64).ravel() * self.edge_bending_scales[cloth.name]
            self.ext.call('shell_material', i, cloth, mesh, fabric)
            clamp = next((c for c in self.clamps if c['cloth'] == i), None)
            fixed = np.zeros(len(fabric.rest), dtype=np.int32)
            fixed[self.cloth_fixed[i]] = 1
            if clamp is not None and clamp['fixed']:
                fixed[fabric.clamped] = 1
            if fixed.any():
                flag = mesh.vertices().find(builtin.is_fixed) or mesh.vertices().create(builtin.is_fixed, 0)
                view(flag)[:] = fixed
            if clamp is not None and not clamp['fixed']:
                SoftPositionConstraint().apply_to(mesh, 1.)
                mass = np.asarray(mesh.vertices().find(builtin.volume).view()).reshape(-1) * density
                strength = view(mesh.vertices().find('strength_ratio'))
                strength[:] = (config.clamp_stiffness * h * h / np.maximum(mass, 1e-12)).reshape(strength.shape)
                view(mesh.vertices().find(builtin.is_constrained))[:] = fabric.clamped.astype(np.int32)
                clamp['mass'] = mass
            self.ext.call('shell_constraints', i, cloth, mesh, fabric)
            cloth_element.apply_to(mesh)
            item = scene.objects().create(cloth.name)
            # External shell loads: the boundary load plus the extensions' per-vertex loads (shell_load), unless an
            # extension writes the external force of this cloth itself (shell_force) and adds shell_loads[i] there.
            loads = self.ext.concat('shell_load', i, cloth, fabric)
            self.shell_loads.append(loads)
            if (self.boundary or loads) and not self.ext.first('shell_force', i):
                install_shell_load(scene, item, mesh, self.boundary, loads)
            slot = item.geometries().create(mesh)[0]
            self.ext.call('shell_object', i, cloth, scene, slot, cloth_element)
            if self.topology_changes or self.rebuilds > 0:
                view(slot.geometry().positions())[:] = fabric.x[..., None]
                view(slot.geometry().vertices().find(builtin.velocity))[:] = fabric.v[..., None]
            if clamp is not None and not clamp['fixed']:
                aim = clamp.setdefault('aim', [fabric.x[clamp['index']].copy()])

                def animate(info, clamp=clamp):
                    geometry = info.geo_slots()[0].geometry()
                    view(geometry.vertices().find(builtin.aim_position))[clamp['index']] = clamp['aim'][0][..., None]
                animator = scene.animator()
                animator.insert(item, animate)
            self.ext.call('shell_animator', i, cloth, scene, item)
            self.cloth_slots.append(slot.id())
        self.ext.call('build_scene', scene, tabular, cloth_element, rigid, colliders, ground)

        build_planes(scene, self.plane_proxies, self.colliders, colliders)
        # Colliders: one ABD proxy per collision shape of each named body.
        abd = AffineBodyConstitution()
        animator = scene.animator()
        for proxy in self.proxies:
            element = colliders[proxy.collider]
            mesh = tetmesh(proxy.vertices, proxy.tets)
            label_surface(mesh)
            label_triangle_orient(mesh)
            mesh = flip_inward_triangles(mesh)
            abd.apply_to(mesh, ABD_STIFFNESS, proxy.mass / proxy.volume)
            if not proxy.fixed:
                strength = config.proxy_stiffness * h * h / proxy.mass
                SoftTransformConstraint().apply_to(mesh, np.array([strength, strength * config.proxy_rotation_factor]))
            element.apply_to(mesh)
            view(mesh.transforms())[0] = proxy.T
            if self.topology_changes or carry_geometry or self.rebuilds > 0:
                view(mesh.instances().find(builtin.velocity))[0] = proxy.vel
            if proxy.fixed:
                flag = mesh.instances().find(builtin.is_fixed) or mesh.instances().create(builtin.is_fixed, 0)
                view(flag)[0] = 1
            item = scene.objects().create(f'{self.colliders[proxy.collider].body}:{proxy.label}')
            proxy.slot = item.geometries().create(mesh)[0].id()
            if not proxy.fixed:
                def animate(info, aim=proxy.aim):
                    geometry = info.geo_slots()[0].geometry()
                    view(geometry.instances().find(builtin.is_constrained))[0] = 1
                    view(geometry.instances().find(builtin.aim_transform))[:] = aim[0]
                animator.insert(item, animate)

        self.ext.call('build_bodies', scene, tabular, cloth_element, colliders, ground)
        if carry_geometry:
            carry_geometry(scene)
        self.world.init(scene)
        if not self.world.is_valid():
            raise RuntimeError('cloth_uipc: libuipc world failed to initialise (sanity check: intersecting input?)')
        self.ext.call('world_ready', self.world)
        self.world.retrieve()
        if any(not p.fixed for p in self.proxies):
            accessor = self.world.features().find(AffineBodyStateAccessorFeature)
            self.affine_state = accessor.create_geometry()
            self.affine_state.instances().create(builtin.velocity, np.zeros((4, 4)))
        for proxy in self.proxies:
            proxy.slot = scene.geometries().find(proxy.slot)[0]
            meta = proxy.slot.geometry().meta()
            proxy.vertex_offset = int(meta.find(builtin.global_vertex_offset).view().item())
            proxy.affine_index = int(meta.find(builtin.backend_abd_body_offset).view().item())
        self.cloth_slots = [scene.geometries().find(i)[0] for i in self.cloth_slots]
        self.ext.call('bind_slots', scene)
        self.rebuild_seconds = time.perf_counter() - start

    def _pose(self, body_q, proxy):
        base = np.eye(4) if proxy.body < 0 else _matrix(body_q[proxy.body])
        return base @ proxy.local

    def _transform(self, proxy):
        return np.asarray(proxy.slot.geometry().transforms().view())[0].reshape(4, 4).copy()

    def _positions(self, velocity=False):
        """Refresh `positions` (all cloth vertices) and `velocities` (over the control step when `velocity`, else zero).
        Plain cloth scenes keep the same array (a checkpoint field) and copy it into the fabrics for rendering;
        scenes whose topology changes take a new one (the vertex count changes with punctures) and libuipc's vertex
        velocities."""
        if self.topology_changes:
            self.positions = self._read_cloth()
            self.counts = [len(f.x) for f in self.fabrics]
            v = np.concatenate([f.v for f in self.fabrics])
            self.velocities = v if velocity and v.shape == self.positions.shape else np.zeros_like(self.positions)
            return
        updated = self._read_cloth()
        if velocity:
            self.velocities[:] = (updated - self.positions) / self.control_dt
        else:
            self.velocities[:] = 0.
        self.positions[:] = updated
        start = 0
        for fabric in self.fabrics:
            fabric.x = self.positions[start:start + len(fabric.x)]
            start += len(fabric.x)

    def _read_cloth(self):
        """Cloth vertices in cloth order, then the extension surfaces (extra_surfaces)."""
        blocks = [np.asarray(s.geometry().positions().view()).reshape(-1, 3) for s in self.cloth_slots]
        return np.concatenate(blocks + [points for _, points, _, _ in self._extra_surfaces()])

    def _collider_meshes(self):
        meshes = [(np.asarray(slot.geometry().positions().view()).reshape(-1, 3), fabric.faces)
                  for fabric, slot in zip(self.fabrics, self.cloth_slots)]
        meshes += [(points, faces) for _, points, faces, _ in self._extra_surfaces() if faces is not None and len(faces)]
        return self.ext.fold('collider_meshes', meshes)

    def _collider_topology(self):
        meshes = self._collider_meshes()
        if not meshes:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2), dtype=np.int32), []
        v_blocks, f_blocks, mesh_ranges, vert_ranges = [], [], [], []
        v_off = f_off = 0
        for pts, faces in meshes:
            n_v = len(pts)
            n_f = len(faces)
            v_blocks.append(np.asarray(pts, dtype=np.float32))
            f_blocks.append(np.asarray(faces, dtype=np.int32) + v_off)
            vert_ranges.append((v_off, v_off + n_v))
            mesh_ranges.append((f_off, f_off + n_f))
            v_off += n_v
            f_off += n_f
        return np.concatenate(v_blocks), np.concatenate(f_blocks), np.asarray(mesh_ranges, dtype=np.int32), vert_ranges

    def _collider_positions(self):
        meshes = self._collider_meshes()
        if not meshes:
            return np.zeros((0, 3), dtype=np.float32)
        return np.concatenate([np.asarray(pts, dtype=np.float32) for pts, _ in meshes])

    def _extra_surfaces(self):
        """(name, points, faces or None for a strand, rgb) after the cloths, from the extensions (extra_surfaces)."""
        return self.ext.concat('extra_surfaces')

    def _read_state(self):
        """Copy libuipc's positions, velocities and transforms into the effect's state (topology-changing scenes)."""
        if not self.topology_changes:
            return
        import uipc.builtin as builtin
        for fabric, slot in zip(self.fabrics, self.cloth_slots):
            geometry = slot.geometry()
            fabric.x = np.asarray(geometry.positions().view()).reshape(-1, 3).copy()
            fabric.v = np.asarray(geometry.vertices().find(builtin.velocity).view()).reshape(-1, 3).copy()
        for proxy in self.proxies:
            read_body(proxy)
        self.ext.call('read_state')

    def before_control(self, state):
        import time
        start = time.perf_counter()
        if self.model.body_count:
            body_q, body_qd = state.body_q.numpy(), state.body_qd.numpy()
        else:   # a film on the world with no bodies
            body_q, body_qd = np.zeros((0, 7)), np.zeros((0, 6))
        self._last_body_q, self._last_body_qd = body_q.copy(), body_qd.copy()
        poses = [self._pose(body_q, p) for p in self.driven]
        twists = [self._twist(body_q, body_qd, p.body, pose[:3, 3]) for p, pose in zip(self.driven, poses)]
        hoops = [np.eye(4) if c['fixed'] else _matrix(body_q[c['body']]) for c in self.clamps]
        hoop_twists = [(np.zeros(3), np.zeros(3)) if c['fixed'] else self._twist(body_q, body_qd, c['body'], pose[:3, 3])
                       for c, pose in zip(self.clamps, hoops)]
        load = np.zeros((len(self.driven), 6))
        hoop_load = np.zeros((len(self.clamps), 6))
        effect_wrench = np.zeros_like(self.wrench)
        h = self.h
        self.ext.call('begin_control')
        if self.shell_collider:
            self.shell_collider.begin(self._collider_positions())
        gap = None
        if self.driven and self.fabrics and not self.ext.first('outside_contacts'):
            gap = self.d_hat + max([*self.cloth_radius, *self.ext.concat('contact_radii')])
        for j in range(1, self.steps + 1):
            for p, pose, (v, w) in zip(self.driven, poses, twists):
                p.aim[0] = self._ahead(pose, v, w, j * h)
            for clamp, pose, (v, w) in zip(self.clamps, hoops, hoop_twists):
                if not clamp['fixed']:
                    ahead = self._ahead(pose, v, w, j * h)
                    clamp['aim'][0] = clamp['local'] @ ahead[:3, :3].T + ahead[:3, 3]
            self.ext.call('before_step', body_q, body_qd, j * h, effect_wrench)   # extension reactions add up here
            predicted = uipc_readout.predict_proxy_frames(self)
            self.world.advance()
            self.ext.call('after_advance')
            self.world.retrieve()
            self.ext.call('after_retrieve', j)
            if self.shell_collider:
                self.shell_collider.record(j, self._collider_positions())
            if self.driven:
                uipc_readout.add_proxy_contacts(self, predicted, load, gap)
            for i, (clamp, pose) in enumerate(zip(self.clamps, hoops)):
                if clamp['fixed']:
                    continue
                x = np.asarray(self.cloth_slots[clamp['cloth']].geometry().positions().view()).reshape(-1, 3)[clamp['index']]
                spring = self.config.clamp_stiffness * (x - clamp['aim'][0])   # the cloth pulls each rim point
                hoop_load[i, :3] += spring.sum(axis=0)
                hoop_load[i, 3:] += np.cross(clamp['aim'][0] - pose[:3, 3], spring).sum(axis=0)
        load /= self.steps
        hoop_load /= self.steps
        self.proxy_force[:] = load
        self.hoop_force[:] = hoop_load
        self.wrench[:] = effect_wrench / self.steps
        for (p, pose), row in zip(zip(self.driven, poses), load):
            self._add_wrench(body_q, p.body, pose[:3, 3], row)
        for clamp, pose, row in zip(self.clamps, hoops, hoop_load):
            if not clamp['fixed']:
                self._add_wrench(body_q, clamp['body'], pose[:3, 3], row)
        self.feed.assign(self.wrench.astype(np.float32))
        if self.shell_collider:
            self.shell_collider.finish()
        if self.topology_changes:
            self._read_state()
            if any(self.ext.concat('topology_change', load)):
                self._update_clamps()
                self.rebuilds += 1
                self._build()
                if self.shell_collider:
                    self.shell_collider.rebuild(*self._collider_topology())
                    self.execution.invalidate_graph()
        previous = self.positions.copy() if self.boundary else None
        self._positions(velocity=True)
        if self.boundary:
            self.boundary.advance(previous, self.positions, self.steps * self.h)
        self.vertices.assign(self._render_vertices().astype(np.float32))
        self.ext.call('control_done')
        self.step_seconds = time.perf_counter() - start

    def _twist(self, body_q, body_qd, body, point):
        centre = _matrix(body_q[body])[:3, :3] @ self.com[body] + body_q[body][:3]
        linear, angular = body_qd[body][:3], body_qd[body][3:]
        return linear + np.cross(angular, point - centre), angular

    @staticmethod
    def _ahead(pose, v, w, t):
        aim = np.eye(4)
        aim[:3, :3] = _rotate(w, t) @ pose[:3, :3]
        aim[:3, 3] = pose[:3, 3] + v * t
        return aim

    def _add_wrench(self, body_q, body, point, row):
        """Add a force at `point` (and a couple) to a body's wrench about its centre of mass."""
        centre = _matrix(body_q[body])[:3, :3] @ self.com[body] + body_q[body][:3]
        self.wrench[body, :3] += row[:3]
        self.wrench[body, 3:] += row[3:] + np.cross(point - centre, row[:3])

    def before_substep(self, state, dt):
        self.feed.stage(state, dt)

    def after_control(self, state, dt):
        if self.boundary:
            self.boundary.exchange(dt)

    def invariants(self, state):
        """EFF-01: the cloth/film vertices (their sum: non-finite exactly when one is); EFF-04: each cloth's largest
        edge stretch against its rest mesh, judged at EFF-04.stretch_max."""
        bounds = []
        for i, name in enumerate(self.cloth_names[:len(self.fabrics)]):
            rest, faces = self.cloth_rest[i], self.fabrics[i].base_faces
            x = self.cloth_positions(name)
            if not len(faces) or len(x) < len(rest) or faces.max() >= len(rest):
                continue
            cache = self.__dict__.setdefault('_stretch_edges', {})
            if (i, faces.shape) not in cache:
                edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
                                  axis=0)
                cache[i, faces.shape] = edges, np.maximum(np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1), 1e-12)
            edges, rest_length = cache[i, faces.shape]
            length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
            bounds.append(dict(signal=f'{name} edge stretch', unit='ratio', value=float(np.max(length / rest_length - 1.,
                               initial=0.)), limit=None, limit_source='EFF-04.stretch_max', window='manipulation'))
        return dict(finite={'cloth vertices': float(np.sum(self.positions))}, bounds=bounds)

    def check(self):
        if not np.isfinite(self.positions).all():
            raise RuntimeError('cloth_uipc: non-finite cloth/film vertices')

    def reset(self, states):
        self.ext.call('before_reset')
        if self.topology_changes:
            load_state(self, self._initial)
            if self.shell_collider:
                self.shell_collider.rebuild(*self._collider_topology())
                self.execution.invalidate_graph()
        else:
            if self.edge_bending_scales:
                self.edge_bending_scales.clear(); self.rebuilds += 1; self._build()
            recover_frame(self, self._initial)
            self.ext.call('after_recover', states)
            if self.shell_collider:
                self.shell_collider.reset(self._collider_positions())
        self.ext.call('after_reset', states)
        if self.boundary:
            self.boundary.force.fill(0)
            self.boundary.drag.fill(0)
            self.boundary.stats.fill(0)
        self.wrench[:] = 0.
        self.feed.assign(self.wrench.astype(np.float32))

    def checkpoint(self, execution, providers):
        from ars.world.physics.backends.uipc.checkpoint import ClothUipcCheckpoint
        return ClothUipcCheckpoint(self)

    def _render_layout(self):
        uipc_readout.render_layout(self)

    def _render_vertices(self):
        shown = self.ext.first('display_vertices', self.positions)
        if shown is not None:
            return shown
        blocks = [f.x[:f.base_count] for f in self.fabrics] + [p for _, p, _, _ in self._extra_surfaces()]
        blocks += self.ext.concat('render_blocks')
        return np.concatenate(blocks) if blocks else np.zeros((0, 3))

    def render(self):
        """Dynamic surfaces: (name, faces into the vertex block, rgb or None) per cloth (its base mesh) and extension
        surface (needle, knot, thread tube and drawn pattern, bag and film); strands (bag cords), surface materials,
        effect shells (name, uv, normal offset of an adhered film side) and the vertex block (Warp vec3, float32, model
        device; rewritten each control step). Extensions may replace it (render)."""
        return self.ext.fold('render', dict(surfaces=self.render_surfaces, strands=self.render_strands,
                                            materials=self.render_materials, shells=self.render_shells,
                                            vertices=self.vertices))

    def states(self):
        """object_states scalars of the extensions (states), e.g. a rind's removed area, pieces and gouges."""
        return self.ext.merge('states')

    def snapshot_particles(self):
        return uipc_readout.snapshot_particles(self)

    def snapshot(self):
        return uipc_readout.snapshot(self)

    def cloth_positions(self, name):
        """World vertices of cloth (or extension surface: bag cargo, cord, adhered film, substrate) `name` after the last
        control step (float64 [n, 3], a copy)."""
        offsets = np.cumsum([0] + self.counts + [count for _, count, _, _ in self.extras])
        i = (self.cloth_names + [n for n, *_ in self.extras]).index(name)
        return self.positions[offsets[i]:offsets[i + 1]].copy()

    def rest_geometry(self, name):
        """(faces int32 [m, 3], initial world vertices float64 [n, 3]) of cloth `name`."""
        i = self.cloth_names.index(name)
        return self.fabrics[i].base_faces.copy(), self.cloth_rest[i].copy()

    def contact_rows(self): return uipc_readout.contact_rows(self)
    def body_wrenches(self): return uipc_readout.body_wrenches(self)
    def shell_contacts(self, cloth_names=None): return uipc_readout.shell_contacts(self, cloth_names)
    def cloth_rest_bounds(self, name): return uipc_readout.cloth_rest_bounds(self, name)
    def cloth_live_mesh(self, name): return uipc_readout.cloth_live_mesh(self, name)
    def cloth_edge_uvs(self, name): return uipc_readout.cloth_edge_uvs(self, name)
    def set_edge_bending_scale(self, name, scales): return uipc_readout.set_edge_bending_scale(self, name, scales)

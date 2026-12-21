"""Shared libuipc runtime cohesive-zone driver for adhered films (and peelable shells); Films is its extension.

Consumes the backend-agnostic cohesive law (`ars.base.contracts.physics.cohesive`: CohesiveZone, CohesiveSeam,
CohesiveState) and drives per-vertex libuipc `SoftPositionConstraint` targets, optional `StrainPlasticDiscreteShellBending`,
optional breakable tear seams (0.000 mm coincident boundary pairs with separate ContactElements), optional
`StableNeoHookean` soft substrates with symmetric 2-way cohesive coupling, and rigid host-body reaction wrenches.
"""
import math

import numpy as np

from ars.base.contracts.physics.cohesive import CohesiveSeam, CohesiveZone
from ars.world.physics.effects.uipc.cohesive import CohesiveState
from ars.world.physics.effects.uipc.rebond_contact import ContactMates, ShellAnchors
from ars.world.physics.effects.uipc.rebond_seam import RebondState
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix
from ars.world.physics.effects.uipc.film_mesh import build_film_mesh, build_soft_substrate_mesh
from ars.world.physics.backends.uipc.extension import UipcExtension, insert_before

MAX_STRENGTH_RATIO = 5e5


def _invert_pose(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R^T, -R^T p) for a Newton pose (p, q xyzw)."""
    rot = np.asarray(rotation_matrix(pose[3:7]), dtype=np.float64)
    pos = np.asarray(pose[:3], dtype=np.float64)
    return rot.T, -(rot.T @ pos)


def _rotate(omega: np.ndarray, dt: float) -> np.ndarray:
    axis = np.asarray(omega, dtype=np.float64) * dt
    angle = float(np.linalg.norm(axis))
    if angle < 1e-12:
        return np.eye(3)
    k = axis / angle
    skew = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _extrapolate_pose(pose: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    """Extrapolate Newton pose (p, q xyzw) under constant twist (v, omega) for `dt` seconds."""
    if abs(dt) < 1e-12:
        return np.asarray(pose, dtype=np.float64).copy()
    p = np.asarray(pose[:3], dtype=np.float64) + np.asarray(twist[:3], dtype=np.float64) * dt
    rot = _rotate(twist[3:6], dt) @ np.asarray(rotation_matrix(pose[3:7]), dtype=np.float64)
    # Convert 3x3 rotation back to xyzw unit quaternion (Shepperd method).
    tr = rot[0, 0] + rot[1, 1] + rot[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([(rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s,
                      (rot[1, 0] - rot[0, 1]) / s, 0.25 * s])
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        q = np.array([0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s,
                      (rot[2, 1] - rot[1, 2]) / s])
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        q = np.array([(rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s,
                      (rot[0, 2] - rot[2, 0]) / s])
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        q = np.array([(rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s,
                      (rot[1, 0] - rot[0, 1]) / s])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return np.concatenate([p, q])


class SoftSubstrateEntry:
    """One deformable StableNeoHookean substrate inside libuipc."""

    def __init__(self, spec, scene, tabular, contact_resistance, film_friction):
        import uipc.builtin as builtin
        from uipc import view
        from uipc.constitution import ElasticModuli, SoftPositionConstraint, StableNeoHookean
        from uipc.geometry import label_surface, label_triangle_orient, tetmesh

        self.spec = spec
        self.name = spec.name
        verts, tets, surf_faces, bottom = build_soft_substrate_mesh(spec)
        self.init_verts = verts.copy()
        self.surf_faces = surf_faces
        self.bottom = bottom
        self.color = spec.color
        self.count = len(verts)

        mesh = tetmesh(verts, tets)
        label_surface(mesh)
        label_triangle_orient(mesh)
        moduli = ElasticModuli.youngs_poisson(spec.young, spec.poisson)
        StableNeoHookean().apply_to(mesh, moduli, spec.density)
        SoftPositionConstraint().apply_to(mesh, 100.0)
        if spec.fixed_bottom and len(bottom):
            flag = mesh.vertices().find(builtin.is_fixed) or mesh.vertices().create(builtin.is_fixed, 0)
            view(flag)[bottom] = 1
        self.element = tabular.create(f'soft_sub_{spec.name}')
        tabular.insert(self.element, self.element, film_friction, contact_resistance)
        self.element.apply_to(mesh)

        # Nodal mass estimate for SPC strength conversion (lumped tet volume * density).
        c = verts[tets]
        vols = np.abs(np.einsum('ij,ij->i', np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0])) / 6.0
        masses = np.zeros(len(verts), dtype=np.float64)
        for col in range(4):
            np.add.at(masses, tets[:, col], vols * spec.density * 0.25)
        self.nodal_mass = np.maximum(masses, 1e-6)

        item = scene.objects().create(f'soft_substrate:{spec.name}')
        item.geometries().create(mesh)
        self.slot_id = item.geometries().ids()[0]
        self.slot = None

        # Pending cohesive reaction targets set each substep by attached films.
        self.is_constrained = np.zeros(self.count, dtype=np.int32)
        self.aim = verts.copy()
        self.strength = np.zeros(self.count, dtype=np.float64)

        def animate(info, entry=self):
            g = info.geo_slots()[0].geometry()
            view(g.vertices().find(builtin.is_constrained))[:] = entry.is_constrained
            view(g.vertices().find(builtin.aim_position))[:, :, 0] = entry.aim
            view(g.vertices().find('strength_ratio'))[:] = entry.strength

        scene.animator().insert(item, animate)

    def bind_slot(self, scene):
        self.slot = scene.geometries().find(self.slot_id)[0]

    def positions(self) -> np.ndarray:
        return np.asarray(self.slot.geometry().positions().view(), dtype=np.float64).reshape(-1, 3)

    def clear_constraints(self):
        self.is_constrained[:] = 0
        self.strength[:] = 0.0

    def reset(self):
        self.clear_constraints()
        self.aim[:] = self.init_verts


class FilmEntry:
    """One adhered film in libuipc (1 or 2 tear pieces + CohesiveState)."""

    def __init__(self, spec, fmesh, host_body_idx: int, host_soft: SoftSubstrateEntry | None,
                 initial_q, scene, tabular, cloth_element, ground_element, rigid_elements,
                 soft_entries, h: float, contact_resistance: float, cloth_friction: float):
        import uipc.builtin as builtin
        from uipc import view
        from uipc.constitution import (DiscreteShellBending, ElasticModuli2D, SoftPositionConstraint,
                                       StrainLimitingBaraffWitkinShell, StrainPlasticDiscreteShellBending)
        from uipc.geometry import label_surface, trimesh

        self.spec = spec
        self.name = spec.name
        self.host_body = host_body_idx   # -1 for 'world', -2 for soft substrate, >=0 for MuJoCo body index
        self.host_soft = host_soft
        self.h = h
        mat = spec.resolved()
        self.color = mat['color']
        self.double_sided = bool(spec.double_sided or spec.back_color is not None)
        self.back_color = spec.back_color if spec.back_color is not None else mat['color']
        self.render_half = mat['thickness'] if spec.rebond else max(0.5 * mat['thickness'], 1.8e-4)
        self.uvs = fmesh.uvs
        self.faces = fmesh.faces
        self.count = len(fmesh.vertices)
        self.piece_counts = [len(pv) for pv, _ in fmesh.pieces]

        # Build CohesiveZone + optional CohesiveSeam + CohesiveState.
        zone = CohesiveZone(
            gc=mat['adhesion_gc'], sigma_max=mat['adhesion_sigma_max'],
            mode_mix_ratio=mat['mode_mix_ratio'],
            readhesion_ratio=mat['readhesion_ratio'], readhesion_gap_m=mat['readhesion_gap_m'])
        seam = None
        if spec.tear_line is not None and len(fmesh.seam_pairs) > 0:
            seam = CohesiveSeam(gc=spec.tear_line.gc, sigma_max=spec.tear_line.sigma_max,
                                thickness_m=max(mat['thickness'] * 2.0, 2e-4))

        if host_soft is not None:
            # Map each film vertex to its nearest vertex on the soft substrate and preserve initial normal clearance.
            sub_v = host_soft.init_verts
            d2 = np.sum((fmesh.vertices[:, None, :] - sub_v[None, :, :]) ** 2, axis=2)
            self.soft_bind_idx = np.argmin(d2, axis=1).astype(np.int32)
            self.soft_bind_offset = fmesh.vertices - sub_v[self.soft_bind_idx]
            host_local = fmesh.vertices.copy()
            host_normals = fmesh.normals.copy()
        elif host_body_idx >= 0:
            rt, tinv = _invert_pose(initial_q[host_body_idx])
            host_local = fmesh.vertices @ rt.T + tinv
            host_normals = fmesh.normals @ rt.T
            self.soft_bind_idx = None
            self.soft_bind_offset = None
        else:
            host_local = fmesh.vertices.copy()
            host_normals = fmesh.normals.copy()
            self.soft_bind_idx = None
            self.soft_bind_offset = None

        self.shell_anchors = None
        geometry = dict(
            zone=zone, host_local=host_local, host_normals=host_normals, areas=fmesh.areas,
            bonded_mask=fmesh.bonded_mask, anchor_mask=fmesh.anchor_mask,
            seam=seam, seam_pairs=fmesh.seam_pairs, seam_lengths=fmesh.seam_lengths)

        self.cohesive = RebondState(spec.rebond, **geometry) if spec.rebond else CohesiveState(**geometry)
        self.nodal_mass = mat['areal_density'] * fmesh.areas
        if not spec.rebond:
            np.maximum(self.nodal_mass, 1e-7, out=self.nodal_mass)
        self.is_constrained = np.zeros(self.count, dtype=np.int32)
        self.aim = fmesh.vertices.copy()
        self.strength = np.zeros(self.count, dtype=np.float64)

        # Build libuipc geometry pieces.
        shell = StrainLimitingBaraffWitkinShell()
        r = mat['thickness']
        young = mat['stretch_stiffness'] * (1.0 - mat['poisson'] ** 2) / (2.0 * r)
        mass_density = mat['areal_density'] / (2.0 * r)
        self.slot_ids = []
        self.slots = []
        self.elements = []

        offset = 0
        for p_idx, (pv, pf) in enumerate(fmesh.pieces):
            mesh = trimesh(pv, pf)
            label_surface(mesh)
            shell.apply_to(
                mesh,
                stretch_moduli=ElasticModuli2D.youngs_poisson(young, mat['poisson']),
                shear_moduli=ElasticModuli2D.youngs_poisson(mat['shear_young'], mat['poisson']),
                mass_density=mass_density, thickness=r)
            if mat['plastic_bending']:
                StrainPlasticDiscreteShellBending().apply_to(
                    mesh, mat['bending'], mat['plastic_yield'], mat['plastic_hardening'])
            elif mat['bending'] > 0.0:
                DiscreteShellBending().apply_to(mesh, mat['bending'])
            SoftPositionConstraint().apply_to(mesh, 100.0)

            elem = tabular.create(f'film_{spec.name}_p{p_idx}')
            tabular.insert(elem, elem, cloth_friction, contact_resistance)
            tabular.insert(elem, cloth_element, cloth_friction, contact_resistance)
            if ground_element is not None:
                tabular.insert(elem, ground_element, cloth_friction, contact_resistance)
            for relem, rfric in rigid_elements:
                tabular.insert(elem, relem, rfric, contact_resistance)
            for sub_entry in soft_entries:
                tabular.insert(elem, sub_entry.element, cloth_friction, contact_resistance)
            # Disable inter-piece contact within the SAME film so 0.000 mm coincident tear seam passes IPC sanity check.
            for prev_elem in self.elements:
                tabular.insert(elem, prev_elem, 0.0, contact_resistance, False)
            elem.apply_to(mesh)
            self.elements.append(elem)

            item = scene.objects().create(f'film:{spec.name}:p{p_idx}')
            item.geometries().create(mesh)
            self.slot_ids.append(item.geometries().ids()[0])

            start, end = offset, offset + len(pv)
            offset = end

            def animate(info, entry=self, s=start, e=end):
                g = info.geo_slots()[0].geometry()
                view(g.vertices().find(builtin.is_constrained))[:] = entry.is_constrained[s:e]
                view(g.vertices().find(builtin.aim_position))[:, :, 0] = entry.aim[s:e]
                view(g.vertices().find('strength_ratio'))[:] = entry.strength[s:e]

            scene.animator().insert(item, animate)

    def bind_slots(self, scene):
        self.slots = [scene.geometries().find(i)[0] for i in self.slot_ids]

    def positions(self) -> np.ndarray:
        parts = [np.asarray(s.geometry().positions().view(), dtype=np.float64).reshape(-1, 3) for s in self.slots]
        return np.vstack(parts) if len(parts) > 1 else parts[0]

    def prepare_step(self, host_pose: np.ndarray | None = None, contact=None) -> tuple[np.ndarray, np.ndarray]:
        """Update CZM damage and populate animator SPC buffers; returns (host_forces, world_anchors)."""
        pos = self.positions()
        if contact is not None:
            network, i, pairs = contact
            pts, normals = self.shell_anchors.frame() if self.shell_anchors else self.cohesive.host_world(host_pose)
            pts, normals = pts.copy(), normals.copy()
            engage = network.anchors(i, self.cohesive, pos, pts, normals, pairs)
            aim, k_eff, host_forces, anchors = self.cohesive.step(pos, host_points=pts, host_normals_world=normals, engage=engage)
        elif self.host_soft is not None:
            sub_pos = self.host_soft.positions()
            h_pts = sub_pos[self.soft_bind_idx] + self.soft_bind_offset
            aim, k_eff, host_forces, anchors = self.cohesive.step(pos, host_points=h_pts)
        else:
            aim, k_eff, host_forces, anchors = self.cohesive.step(pos, host_pose=host_pose)

        active = k_eff > 0.0
        self.is_constrained[:] = active.astype(np.int32)
        self.aim[:] = np.where(active[:, None], aim, pos)
        sr = np.where(active, (k_eff * (self.h ** 2)) / self.nodal_mass, 0.0)
        self.strength[:] = sr if self.spec.rebond else np.clip(sr, 0.0, MAX_STRENGTH_RATIO)
        return host_forces, anchors

    def reset(self):
        self.cohesive.reset()
        self.is_constrained[:] = 0
        self.strength[:] = 0.0


class FilmRuntime:
    """Coordinator for all adhered films and soft substrates inside one `ClothUipc` Effect."""

    def __init__(self, config, model, initial_q, scene, tabular, cloth_element, ground_element,
                 d_hat: float, h: float):
        self.h = h
        self.config = config
        self.softs: list[SoftSubstrateEntry] = []
        self.soft_by_name: dict[str, SoftSubstrateEntry] = {}
        R = config.contact_resistance

        for sub in config.soft_substrates:
            entry = SoftSubstrateEntry(sub, scene, tabular, R, config.cloth_friction)
            tabular.insert(entry.element, cloth_element, config.cloth_friction, R)
            if ground_element is not None:
                tabular.insert(entry.element, ground_element, config.cloth_friction, R, not sub.fixed_bottom)
            self.softs.append(entry)
            self.soft_by_name[sub.name] = entry

        self._fmeshes = []
        for film in config.films:
            mat = film.resolved()
            default_clear = mat['thickness'] + d_hat + 1.5e-4
            self._fmeshes.append(build_film_mesh(film, default_clearance=default_clear))

        self.films: list[FilmEntry] = []
        self.film_by_name: dict[str, FilmEntry] = {}
        self._rigid_elements = []
        self._scene = scene
        self._tabular = tabular
        self._cloth_element = cloth_element
        self._ground_element = ground_element
        self._model = model
        self._initial_q = initial_q

    def attach_films(self, rigid_elements):
        """Instantiate film entries after collider contact elements exist."""
        self._rigid_elements = list(rigid_elements)
        R = self.config.contact_resistance
        # Enable soft substrate <-> rigid collider contact.
        for sub in self.softs:
            for relem, rfric in self._rigid_elements:
                self._tabular.insert(sub.element, relem, rfric, R)

        body_labels = list(self._model.body_label)
        for film, fmesh in zip(self.config.films, self._fmeshes):
            if film.rebond and film.host_body in self.soft_by_name:
                raise ValueError('rebond host_body must be a film, rigid body or world')
            if film.host_body in self.soft_by_name:
                host_idx, host_soft = -2, self.soft_by_name[film.host_body]
            elif film.rebond and film.host_body in self.film_by_name:
                host_idx, host_soft = -3, None
            elif film.host_body == 'world':
                host_idx, host_soft = -1, None
            else:
                host_idx, host_soft = resolve(body_labels, film.host_body), None

            entry = FilmEntry(
                film, fmesh, host_idx, host_soft, self._initial_q,
                self._scene, self._tabular, self._cloth_element, self._ground_element,
                self._rigid_elements, self.softs, self.h, R, self.config.cloth_friction)
            if host_idx == -3:
                host = self.film_by_name[film.host_body]
                mesh = self._fmeshes[self.films.index(host)]
                entry.shell_anchors = ShellAnchors(host, mesh, fmesh.vertices)
            # Enable contact between distinct films.
            for other in self.films:
                for e1 in entry.elements:
                    for e2 in other.elements:
                        self._tabular.insert(e1, e2, self.config.cloth_friction, R)
            self.films.append(entry)
            self.film_by_name[film.name] = entry

    def bind_slots(self, scene, world, proxies, cloths, ground_z):
        for s in self.softs:
            s.bind_slot(scene)
        for f in self.films:
            f.bind_slots(scene)
        self.tapes = [i for i, f in enumerate(self.films) if f.spec.rebond]
        if self.tapes:
            self.network = ContactMates(world, self.films, proxies, cloths, ground_z, self.h)

    def before_substep(self, body_q, body_qd, dt_offset: float, com: np.ndarray,
                       host_wrench_accum: np.ndarray):
        """Update CZM damage/SPC targets for one libuipc substep and accumulate rigid host reaction wrenches."""
        # Accumulate symmetric 2-way pulls onto soft substrates across attached films.
        soft_k = {s.name: np.zeros(s.count, dtype=np.float64) for s in self.softs}
        soft_num = {s.name: np.zeros((s.count, 3), dtype=np.float64) for s in self.softs}

        reactions = []
        released = [i for i in self.tapes if np.any(self.films[i].cohesive.damage[self.films[i].cohesive.detachable_mask] == 1)]
        contacts = self.network.contacts(released) if released else {}
        for i, entry in enumerate(self.films):
            if i in self.tapes:
                pose = (_extrapolate_pose(body_q[entry.host_body], body_qd[entry.host_body], dt_offset)
                        if entry.host_body >= 0 else None)
                force, anchors = entry.prepare_step(pose, (self.network, i, contacts.get(i, {})))
                k = entry.strength * entry.nodal_mass / self.h**2
                state = entry.cohesive
                reactions.append((state, force, k, anchors))
                original = state.owner == -1
                if entry.shell_anchors:
                    entry.shell_anchors.react(force * original[:, None], k * original)
                elif entry.host_body >= 0:
                    f = force[original]
                    centre = np.asarray(rotation_matrix(pose[3:])) @ com[entry.host_body] + pose[:3]
                    host_wrench_accum[entry.host_body, :3] += f.sum(axis=0)
                    host_wrench_accum[entry.host_body, 3:] += np.cross(anchors[original]-centre, f).sum(axis=0)
            elif entry.host_body >= 0:
                pose = _extrapolate_pose(body_q[entry.host_body], body_qd[entry.host_body], dt_offset)
                host_forces, anchors = entry.prepare_step(host_pose=pose)
                total_f = host_forces.sum(axis=0)
                rot = np.asarray(rotation_matrix(pose[3:7]), dtype=np.float64)
                centre = rot @ com[entry.host_body] + pose[:3]
                total_tau = np.cross(anchors - centre[None, :], host_forces).sum(axis=0)
                host_wrench_accum[entry.host_body, :3] += total_f
                host_wrench_accum[entry.host_body, 3:] += total_tau
            elif entry.host_soft is not None:
                entry.prepare_step(host_pose=None)
                # Apply equal-and-opposite cohesive pull onto bound soft substrate vertices.
                k_adh = np.where(entry.cohesive.bonded_mask & (entry.cohesive.damage < 0.99),
                                 entry.cohesive.k0_adh * np.maximum(0.0, 1.0 - entry.cohesive.damage), 0.0)
                pos = entry.positions()
                target_sub = pos - entry.soft_bind_offset
                sk = soft_k[entry.host_soft.name]
                sn = soft_num[entry.host_soft.name]
                np.add.at(sk, entry.soft_bind_idx, k_adh)
                np.add.at(sn, entry.soft_bind_idx, k_adh[:, None] * target_sub)
            else:
                entry.prepare_step(host_pose=None)

        if reactions:
            for surf in self.network.surfaces:
                if surf.load is not None:
                    surf.load.fill(0.)
            centres = [pose[:3] + np.asarray(rotation_matrix(pose[3:])) @ local for pose, local in zip(body_q, com)]
            for row in reactions:
                self.network.react(*row, host_wrench_accum, centres)
        for sub in self.softs:
            sk = soft_k[sub.name]
            sn = soft_num[sub.name]
            pos = sub.positions()
            active = sk > 0.0
            if sub.spec.fixed_bottom and len(sub.bottom):
                active[sub.bottom] = False
            sub.is_constrained[:] = active.astype(np.int32)
            sub.aim[:] = np.where(active[:, None], sn / np.maximum(sk, 1e-18)[:, None], pos)
            sub.strength[:] = np.clip(np.where(active, (sk * (self.h ** 2)) / sub.nodal_mass, 0.0),
                                      0.0, MAX_STRENGTH_RATIO)

    def read_positions(self) -> list[np.ndarray]:
        return [f.positions() for f in self.films] + [s.positions() for s in self.softs]

    def surface_specs(self) -> list[tuple]:
        out = []
        for f in self.films:
            out.append((f.name, f.count, f.faces, f.color))
        for s in self.softs:
            out.append((s.name, s.count, s.surf_faces, s.color))
        return out

    def render_extras(self) -> dict[str, dict]:
        return {
            f.name: dict(uvs=f.uvs, double_sided=f.double_sided, back_color=f.back_color, half=f.render_half)
            for f in self.films
        }

    def metrics(self) -> dict[str, dict[str, float]]:
        return {f.name: f.cohesive.metrics() for f in self.films}

    def checkpoint_arrays(self) -> list[tuple[str, np.ndarray]]:
        out = []
        for f in self.films:
            for key, arr in f.cohesive.live_arrays():
                out.append((f'cloth_uipc.film.{f.name}.{key}', arr))
        return out

    def reset(self):
        for f in self.films:
            f.reset()
        for s in self.softs:
            s.reset()


class Films(UipcExtension):
    """Adhered films and their soft substrates (cloth_uipc.films, soft_substrates) as a libuipc extension
    (backends/uipc/extension.py): before every libuipc step the cohesive zone of each film updates its damage and soft
    position targets; the reaction on a rigid host body joins the wrench. Film and substrate vertices follow the cloth
    and bag points in `positions` and the render block; snapshot()['film_state'] holds the per-film peel metrics.
    `runtime`: the FilmRuntime of the world (None without films; built once, films keep a fixed topology)."""
    name = 'films'

    def __init__(self, effect):
        self.effect = effect
        self.runtime = None
        self.receivers = []   # (cloth index, faces, radius, load): cloths that rebonding tapes can load (shell_load)

    def outside_contacts(self):
        return True if self.runtime is not None else None

    def contact_gap(self, d_hat):
        films = self.effect.config.films
        if not films:
            return d_hat
        from ars.world.physics.backends.uipc.cloth import mean_edge
        gap = min(1.2e-3, .25 * min(mean_edge(m.vertices, m.faces) for m in map(build_film_mesh, films)))
        return gap if d_hat is None else min(d_hat, gap)

    def build_begin(self, scene_config):
        self.receivers = []

    def shell_load(self, i, cloth, fabric):
        if not self.effect.config.films:
            return []
        load = np.zeros_like(fabric.rest)
        self.receivers.append((i, fabric.faces, self.effect.cloth_radius[i], load))
        return [load]

    def build_scene(self, scene, tabular, cloth_element, rigid, colliders, ground):
        e = self.effect
        if e.config.films or e.config.soft_substrates:
            self.runtime = FilmRuntime(e.config, e.model, e.initial_q, scene, tabular, cloth_element, ground, e.d_hat, e.h)

    def build_bodies(self, scene, tabular, cloth_element, colliders, ground):
        if self.runtime is not None:
            self.runtime.attach_films([(element, c.friction) for element, c in zip(colliders, self.effect.colliders)])

    def bind_slots(self, scene):
        if self.runtime is not None:
            e = self.effect
            receivers = [(e.cloth_slots[i], faces, r, load) for i, faces, r, load in self.receivers]
            self.runtime.bind_slots(scene, e.world, e.proxies, receivers, e.scene_config.ground_height)

    def driven_bodies(self):
        return [f.host_body for f in (self.runtime.films if self.runtime is not None else ()) if f.host_body >= 0]

    def before_step(self, body_q, body_qd, t, wrench):
        if self.runtime is not None:   # cohesive damage and targets; host reactions add up in wrench
            self.runtime.before_substep(body_q, body_qd, t, self.effect.com, wrench)

    def extra_surfaces(self):
        if self.runtime is None:
            return []
        return ([(f.name, f.positions(), f.faces, f.color) for f in self.runtime.films]
                + [(s.name, s.positions(), s.surf_faces, s.color) for s in self.runtime.softs])

    def checkpoint_arrays(self):   # cohesive damage, re-adhesion and seam state (fixed topology)
        return self.runtime.checkpoint_arrays() if self.runtime is not None else []

    def after_reset(self, states):
        if self.runtime is not None:
            self.runtime.reset()

    def render_layout(self, layout):
        from ars.base.contracts.scene.cloth_uipc import FILM_OPTICS
        layout.materials.extend((f.name, dict(FILM_OPTICS[f.material], thickness=0.)) for f in self.effect.config.films)
        films = self.runtime.render_extras() if self.runtime is not None else {}
        for name, points, faces, color in self.extra_surfaces():
            count = len(points)
            layout.surfaces.append((name, layout.offset, layout.offset + count, faces, color))
            film = films.get(name)
            if film is not None:
                half = float(film['half']) if film['double_sided'] else 0.
                layout.shells.append((name, film['uvs'], half))
                if film['double_sided']:
                    layout.surfaces.append((f'{name}:back', layout.offset, layout.offset + count, faces[:, ::-1].copy(),
                                            film['back_color']))
                    layout.shells.append((f'{name}:back', film['uvs'], half))
            layout.offset += count

    def snapshot(self, result):
        films = list(self.runtime.film_by_name) if self.runtime is not None else []
        result['cloth_uipc'] = insert_before(result['cloth_uipc'], 'proxies', 'films', films)
        if self.runtime is not None and self.runtime.films:
            result['film_state'] = self.runtime.metrics()
        return result

    def metrics(self, name=None):
        """Peel metrics of one adhered film, or {film: metrics} of all."""
        if self.runtime is None:
            return {}
        data = self.runtime.metrics()
        return data[name] if name is not None else data

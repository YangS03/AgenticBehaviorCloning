"""Seeded single-object drop and rest measurements through the ARS scene compiler."""
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from ars.app.evaluation.assets import contract
from ars.world.physics.probes.inspection import MuJoCoReadback


LIMITS = json.loads(Path(contract.__file__).with_name("drop_thresholds.json").read_text(encoding="utf-8"))
TABLETOP = Path(contract.__file__).with_name("tabletop_acceptance.json")
if not TABLETOP.is_file():  # source checkout
    TABLETOP = Path(__file__).resolve().parents[5] / "tests/fixtures/physics_tabletop/acceptance.json"
REST = {row["metric"]: row["threshold"] for row in json.loads(TABLETOP.read_text(encoding="utf-8"))["metrics"]
        if f"{row['scenario']}.{row['metric']}" in LIMITS["rest_tabletop_rows"]}
DROP_STEPS = 500
QUIET_STEPS = 10


def _compile(folder, xml, ctx, device, scratch):
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene

    entry = f"{folder.name}/{xml.name}"
    repo, manifest = contract.stage_source(folder.parent, folder.name, entry, None, scratch)
    scene = dict(schema_version=1, solver="mujoco", bodies=[], control_hz=100, substeps=2,
                 solver_iterations=100, ground_height=0, contact_gap=0,
                 objects=[dict(name="object", source_root=str(repo), pack=str(manifest),
                               pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                               position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    path = scratch / "scene.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    return compile_scene(load_project(path)[0], device=device, use_cuda_graph=device.startswith("cuda"), cache=ctx.cache)


def _bounds(m, d, geoms):
    """World-axis support intervals of the collision shapes at the current pose."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    kind = mj.mjtGeom
    for g in geoms:
        axes = d.geom_xmat[g].reshape(3, 3)
        p, size, shape = d.geom_xpos[g], m.geom_size[g], m.geom_type[g]
        if shape == kind.mjGEOM_MESH:
            i = m.geom_dataid[g]
            start = m.mesh_vertadr[i]
            pts = m.mesh_vert[start:start + m.mesh_vertnum[i]] @ axes.T + p
            lo, hi = pts.min(axis=0), pts.max(axis=0)
        else:
            if shape == kind.mjGEOM_BOX:
                radius = abs(axes) @ size
            elif shape == kind.mjGEOM_SPHERE:
                radius = size[0]
            elif shape == kind.mjGEOM_ELLIPSOID:
                radius = np.linalg.norm(axes * size, axis=1)
            else:  # cylinder or capsule
                radial = np.linalg.norm(axes[:, :2], axis=1) if shape == kind.mjGEOM_CYLINDER else 1
                radius = size[0] * radial + size[1] * abs(axes[:, 2])
            lo, hi = p - radius, p + radius
        low, high = np.minimum(low, lo), np.maximum(high, hi)
    return low, high


def _lowest_points(m, d, g):
    """Collision vertices or analytic support points in the downward direction."""
    r = d.geom_xmat[g].reshape(3, 3)
    down = -r[2]
    size, kind = m.geom_size[g], m.geom_type[g]
    T = mj.mjtGeom
    if kind == T.mjGEOM_MESH:
        mesh = m.geom_dataid[g]
        a = m.mesh_vertadr[mesh]
        local = m.mesh_vert[a:a+m.mesh_vertnum[mesh]]
    elif kind == T.mjGEOM_BOX:
        local = np.array(np.meshgrid(*[[-h, h] for h in size])).reshape(3, -1).T
    elif kind in (T.mjGEOM_SPHERE, T.mjGEOM_ELLIPSOID):
        radii = size[0] if kind == T.mjGEOM_SPHERE else size
        local = np.atleast_2d(radii**2 * down / np.linalg.norm(radii * down))
    else:
        z = np.array([-size[1], size[1]])
        if kind == T.mjGEOM_CAPSULE:
            local = np.tile(size[0] * down, (2, 1))
            local[:, 2] += z
        else:  # cylinder: a rim, side generator or a single rim point
            radial = np.linalg.norm(down[:2])
            if radial < 1e-10:
                theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
                ring = np.column_stack((np.cos(theta), np.sin(theta)))
            else:
                ring = np.atleast_2d(down[:2] / radial)
            local = np.vstack([np.column_stack((size[0] * ring, np.full(len(ring), h))) for h in z])
    return d.geom_xpos[g] + local @ r.T


def _authored_supported(m):
    d = mj.MjData(m)
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    for root in m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
        geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == root) & ((m.geom_contype | m.geom_conaffinity) != 0))
        if not len(geoms):
            return False
        points = np.vstack([_lowest_points(m, d, g) for g in geoms])
        xy = points[points[:, 2] <= points[:, 2].min() + 1e-5, :2]
        # A convex combination also handles point and line supports.
        balance = np.vstack((np.ones(len(xy)), (xy - d.subtree_com[root, :2]).T))
        if not linprog(np.zeros(len(xy)), A_eq=balance, b_eq=[1, 0, 0]).success:
            return False
    return True


def _angle(a, b):
    return math.degrees(2 * math.acos(np.clip(abs(np.dot(a, b)), 0, 1)))


class Trial:
    def __init__(self, execution):
        self.e = execution
        self.readback = MuJoCoReadback(execution)
        self.m = self.readback.mj_model
        self.md = mj.MjData(self.m)
        self.free = np.flatnonzero(self.m.jnt_type == mj.mjtJoint.mjJNT_FREE)
        self.geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] and
                      (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
        self.roots = self.m.jnt_bodyid[self.free]
        self.linear_dofs = self.m.jnt_dofadr[self.free, None] + np.arange(3)
        self.momentum = np.empty(self.m.nv)
        self.soft_width_mm = {}
        self.authored = self.m.qpos0.copy()
        self.starts = self.readback.joint_starts()
        self.scalar = self.m.jnt_qposadr[self.m.jnt_type != mj.mjtJoint.mjJNT_FREE]
        self.root_coords = self.m.jnt_qposadr[self.free]

    def same_pose(self, a, b):
        # Ignore yaw about the floor normal. Two degrees separates resting faces.
        for i in self.root_coords:
            up = [Rotation.from_quat(np.roll(p[i+3:i+7], -1)).inv().apply([0, 0, 1]) for p in (a, b)]
            if np.dot(*up) < math.cos(math.radians(2)):
                return False
        return np.allclose(a[self.scalar], b[self.scalar], atol=1e-3, rtol=0)

    def place(self, pose, rotation, xy, clearance):
        m, d = self.m, self.md
        d.qpos[:] = pose
        for j in self.free:
            a = m.jnt_qposadr[j]
            d.qpos[a:a+3] = rotation.apply(pose[a:a+3])
            quat = Rotation.from_quat(np.roll(pose[a+3:a+7], -1))
            d.qpos[a+3:a+7] = np.roll((rotation * quat).as_quat(), 1)
        mj.mj_kinematics(m, d)
        low, high = _bounds(m, d, self.geoms)
        offset = np.r_[xy - (low[:2] + high[:2]) / 2, clearance - low[2]]
        q = d.qpos.copy()
        for j in self.free:
            a = m.jnt_qposadr[j]
            q[a:a+3] += offset
            q[a+3:a+7] = np.roll(q[a+3:a+7], -1)  # Newton xyzw
        self.start_xy = d.xpos[self.roots, :2] + offset[:2]
        stops = [*m.jnt_qposadr[1:], m.nq]
        self.e.robots.apply_carry([(start, q[a:b]) for start, a, b in zip(self.starts, m.jnt_qposadr, stops)])
        return high - low

    def _sample(self):
        # Reconstruct kinematics and the mass matrix at the same qpos/qvel on both lanes.
        m, d = self.m, self.md
        native = self.readback.data()
        d.qpos[:] = native.qpos
        d.qvel[:] = native.qvel
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            return None
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return native.contact.geom, native.contact.dist

    def run(self, *, rest=False, timing=False, count=None):
        m, d = self.m, self.md
        row = dict(bounce_events=0, overflow_events=0, nonfinite=0, fault=None)
        if rest:
            row.update(drift_mm=0., rot_drift_deg=0., lin_speed_mm_s=0., ang_speed_deg_s=0.,
                       penetration_mm=0., declared_soft_penetration_mm=0., ordinary_penetration_mm=0.,
                       penetration_excess_mm=0.)
        else:
            row.update(peak_speed_m_s=0., horizontal_travel_m=0., settle_s=None, energy_gain_j=0.,
                       energy_gain_fraction=0., max_lift_m=0.)
        initial_warnings = self.readback.warning_count()
        quiet, touched, times = 0, set(), []
        pose = None
        for k in range(1, (count or (300 if rest else DROP_STEPS)) + 1):
            if timing:
                start = perf_counter_ns()
            self.e.step(1)
            if timing:
                self.readback.synchronize()
                times.append((perf_counter_ns() - start) / 1e6)
            if self.e.fault is not None:
                row["fault"] = str(self.e.fault)
                break
            row["overflow_events"] = self.readback.overflow_since(initial_warnings)
            if row["overflow_events"]:
                break
            contacts = self._sample()
            if contacts is None:
                row["nonfinite"] = 1
                break
            geom, dist = contacts
            body = m.geom_bodyid[geom]
            floor = (body == 0).any(axis=1)
            objects = geom[floor][body[floor] != 0]
            support = set(m.body_rootid[m.geom_bodyid[objects]])
            touched.update(support)
            position = d.xpos[self.roots]
            velocity = d.qvel[self.linear_dofs]
            lin = np.linalg.norm(velocity, axis=1).max()
            ang = max(math.degrees(np.linalg.norm(d.qvel[a+3:a+6])) for a in m.jnt_dofadr[self.free])
            if rest or pose is not None:
                for root, v in zip(self.roots, velocity):
                    if root in touched and (root not in support or ((not rest or k > 100) and v[2] > .001)):
                        row["bounce_events"] += 1
            if rest:
                if k == 100:
                    pos, quat = position.copy(), d.xquat[self.roots].copy()
                if k > 100 and k % 10 == 0:
                    row["drift_mm"] = max(row["drift_mm"], np.linalg.norm(position - pos, axis=1).max()*1000)
                    row["rot_drift_deg"] = max(row["rot_drift_deg"], *map(_angle, quat, d.xquat[self.roots]))
                    for g, depth in zip(objects, -dist[floor]*1000):
                        key = "declared_soft_penetration_mm" if g in self.soft_width_mm else "ordinary_penetration_mm"
                        limit = self.soft_width_mm.get(g, REST["penetration_mm"])
                        row["penetration_excess_mm"] = max(row["penetration_excess_mm"], float(depth) - limit)
                        row[key] = max(row[key], float(depth))
                        row["penetration_mm"] = max(row["penetration_mm"], float(depth))
                    if k > 200:
                        row["lin_speed_mm_s"] = max(row["lin_speed_mm_s"], lin*1000)
                        row["ang_speed_deg_s"] = max(row["ang_speed_deg_s"], ang)
            else:
                mj.mj_crb(m, d)
                mj.mj_mulM(m, d, self.momentum, d.qvel)
                energy = .5 * (d.qvel @ self.momentum) - (m.body_mass @ d.xipos) @ m.opt.gravity
                if k == 1:
                    row["release_energy_j"] = energy
                row["energy_gain_j"] = max(row["energy_gain_j"], energy - row["release_energy_j"])
                row["energy_gain_fraction"] = row["energy_gain_j"] / (m.body_mass.sum() * -m.opt.gravity[2])
                row["peak_speed_m_s"] = max(row["peak_speed_m_s"], lin)
                row["horizontal_travel_m"] = max(row["horizontal_travel_m"], np.linalg.norm(position[:, :2] - self.start_xy, axis=1).max())
                if touched and not support:
                    row["max_lift_m"] = max(row["max_lift_m"], _bounds(m, d, self.geoms)[0][2])
                quiet = quiet + 1 if all(b in support for b in self.roots) and lin <= .001 and ang <= 1 else 0
                if pose is None and quiet == QUIET_STEPS:
                    row["settle_s"] = k / 100
                    pose = d.qpos.copy()
        return row, times, pose


def _failures(row, rest):
    failed = [key for key in ("nonfinite", "overflow_events", "fault") if row[key]]
    if not rest:
        return failed + [key for key, bad in (("settle_s", row["settle_s"] is None),
                         ("energy_gain_fraction", row["energy_gain_fraction"] > LIMITS["drop_energy_fraction"]),
                         ("bounce_events", row["bounce_events"] > REST["bounce_events"])) if bad]
    failed.extend(key for key, limit in REST.items()
                  if key != "penetration_mm" and row[key] > limit)
    if row["penetration_excess_mm"] > 0:
        failed.append("penetration_mm")
    return failed


def _declared_contact(xml):
    """Resolve contact declarations through MJCF defaults and body childclass."""
    attrs = {"priority", "solref", "solimp"}
    classes = {"main": set()}
    def defaults(node, inherited):
        geom = node.find("geom")
        fields = inherited | (attrs.intersection(geom.attrib) if geom is not None else set())
        classes[node.get("class", "main")] = fields
        for child in node.findall("default"):
            defaults(child, fields)
    for node in xml.findall("default"):
        defaults(node, set())
    names = set()
    def visit(node, group):
        group = node.get("childclass", group)
        if node.tag == "geom" and (classes[node.get("class", group)] or attrs.intersection(node.attrib)):
            names.add(node.get("name"))
        for child in node:
            visit(child, group)
    visit(xml.find("worldbody"), "main")
    return names


def check(directory, *, device="cpu", drops=8, seed=0, timing=True):
    from ars.base.records.artifacts import RunContext

    folder = Path(directory).resolve()
    xml = folder / f"{folder.name}.xml"
    if not xml.is_file():
        xml, = folder.glob("*.xml")
    validation = contract.check(folder.parent, f"{folder.name}/{xml.name}", load=False)
    out = dict(schema="ars.asset-drop-check.v1", asset=folder.name, device=device, seed=seed,
               drop_limit_s=DROP_STEPS/100, ok=False, drops=[], rest=[])
    if not validation["ok"]:
        out["contract"] = validation
        return out
    source = ET.parse(xml).getroot()
    native = mj.MjModel.from_xml_path(str(xml))
    if not np.any(native.jnt_type == mj.mjtJoint.mjJNT_FREE):
        out.update(ok=True, skipped="not a free object")
        return out
    if not validation["stats"]["collision_geoms"]:  # a free object with nothing to land on
        out["contract"] = validation
        return out
    if drops < 1:
        raise ValueError("drops must be positive")
    ctx = RunContext.create(task_id="asset-drop-check", candidate_commit="0"*40)
    scratch = ctx.temporary
    rng = np.random.default_rng(seed)
    trial = ref = None
    try:
        trial = Trial(_compile(folder, xml, ctx, device, scratch / "asset"))
        supported = _authored_supported(native)
        out["authored_pose"] = "self-supporting" if supported else "authored pose not self-supporting"
        poses = [trial.authored] if supported else []
        dims = trial.place(trial.authored, Rotation.identity(), np.zeros(2), 1.)
        declared = _declared_contact(source)
        labels = trial.readback.geom_labels()
        floor = next(i for i in range(trial.m.ngeom) if not trial.m.geom_bodyid[i])
        for g in trial.geoms:
            name = labels[g].rsplit("/", 1)[-1]
            if name in declared and (trial.m.geom_solref[g, 0] > trial.m.geom_solref[floor, 0]
                                     or np.any(trial.m.geom_solimp[g, :2] < trial.m.geom_solimp[floor, :2])
                                     or trial.m.geom_solimp[g, 2] > trial.m.geom_solimp[floor, 2]):
                trial.soft_width_mm[g] = float(trial.m.geom_solimp[g, 2]) * 1000
        out.update(declared_soft_geoms=[labels[g] for g in trial.soft_width_mm],
                   declared_soft_width_mm={labels[g]: width for g, width in trial.soft_width_mm.items()},
                   colliders=len(trial.geoms),
                   collider_vertices=sum(int(trial.m.mesh_vertnum[trial.m.geom_dataid[i]]) for i in trial.geoms
                                         if trial.m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH))
        if timing:
            box = scratch / "reference"
            box.mkdir()
            bxml = box / "reference.xml"
            size = " ".join(str(v/2) for v in dims)
            bxml.write_text(f'<mujoco model="drop_box"><worldbody><body name="box"><freejoint name="root"/>'
                            f'<geom name="box" type="box" size="{size}" mass="{trial.m.body_mass.sum()}"/>'
                            '</body></worldbody></mujoco>', encoding="utf-8")
            ref = Trial(_compile(box, bxml, ctx, device, scratch / "baseline"))
            ref.place(ref.authored, Rotation.identity(), np.zeros(2), 1.)
            ref.e.step(1)
        trial.e.step(1)
        for _ in range(drops):
            rot, xy = Rotation.random(random_state=rng), rng.uniform(-.025, .025, 2)
            trial.place(trial.authored, rot, xy, 1.)
            row, times, settled = trial.run(timing=timing)
            row.update(quaternion_xyzw=rot.as_quat().tolist(), offset_xy_m=xy.tolist(),
                       failures=_failures(row, False))
            if timing:
                ref.place(ref.authored, rot, xy, 1.)
                baseline, box_times, _ = ref.run(count=len(times), timing=True)
                if baseline["fault"] or baseline["overflow_events"] or baseline["nonfinite"]:
                    row["failures"].append("reference_health")
                row["step_ms"] = {}
                for name, pct in (("median", 50), ("p95", 95)):
                    a, b = np.percentile(times, pct), np.percentile(box_times, pct)
                    row["step_ms"][name] = dict(asset=a, box=b, ratio=a/b)
            out["drops"].append(row)
            if settled is not None and not any(trial.same_pose(settled, p) for p in poses):
                poses.append(settled)
        for pose in poses:
            trial.place(pose, Rotation.identity(), np.zeros(2), .015)
            row, _, _ = trial.run(rest=True)
            row.update(initial_qpos=pose.tolist(), failures=_failures(row, True))
            out["rest"].append(row)
        out["ok"] = not any(r["failures"] for r in out["drops"] + out["rest"])
        return out
    finally:
        if trial:
            trial.e.close()
        if ref:
            ref.e.close()
        contract.remove_tree(scratch)

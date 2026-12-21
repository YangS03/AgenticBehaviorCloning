"""Native VBD cloth rigs for the backend acceptance rows (vbd_backend 'vbd' or 'nedo'); no thresholds here.

The FBA rigs of measure.py tilt a jointed table and drag with a robot, which the VBD particle backends cannot run.
These rigs keep the acceptance cloth material and the measured quantities: rest and landing as in measure.py, slide as
the sliding onset on two fixed inclines, and a towel-crest pinch by two kinematic finger boxes (contact and friction
only, no particle bindings) for the cloth-penetration rule.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.project.loading import load_project
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene

TOP = .75
TABLE = ((0., 0., TOP - .025), (0., 0., 0., 1.), (.4, .4, .025))


def table(quat=(0., 0., 0., 1.), centre=TABLE[0], friction=.5):
    return dict(name='table', kind='box', position=list(centre), quaternion=list(quat), half_extents=list(TABLE[2]),
                friction=friction)


def cloth(position, size, cells, quaternion=(0., 0., 0., 1.)):
    # measure.cloth material
    return dict(name='towel', position=list(position), size=list(size), cells=list(cells), quaternion=list(quaternion),
                areal_density=.3, particle_radius=.004, tri_ke=25., tri_ka=50., tri_kd=0., edge_ke=7.5e-6, edge_kd=0.)


def vbd_scene(backend, statics, cloths, *, hz=60, mu=.5):
    return dict(schema_version=1, bodies=[], solver='vbd', vbd_backend=backend, control_hz=hz, substeps=8,
                solver_iterations=10, ground_height=-1, contact_gap=.002, soft_contact=dict(ke=1000., kd=10., friction=mu),
                statics=statics, cloths=cloths)


def compile_at(root, raw, device, cache):
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'scene.json'
    path.write_text(json.dumps(raw))
    return compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=cache)


def box_distance(q, centre, quat, half):
    """Signed distance of points to a box (positive outside)."""
    d = np.abs(Rotation.from_quat(quat).inv().apply(q - np.asarray(centre))) - np.asarray(half)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


class Samples:
    def __init__(self, e, boxes):
        self.e, self.boxes = e, boxes
        q = e.model.particle_q.numpy()
        faces = e.model.tri_indices.numpy()
        self.edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1), axis=0)
        self.lengths = np.linalg.norm(q[self.edges[:, 0]] - q[self.edges[:, 1]], axis=1)
        self.radius = e.model.particle_radius.numpy()
        self.reset()

    def reset(self):
        self.values = dict(penetration_m=0., pass_through_vertices=0, stretch=0., finite=True)

    def read(self):
        q, v = self.e.state_0.particle_q.numpy(), self.e.state_0.particle_qd.numpy()
        m = self.values
        m['finite'] &= bool(np.isfinite(q).all() and np.isfinite(v).all())
        sd = np.min([box_distance(q, *b) for b in self.boxes], axis=0)
        m['penetration_m'] = max(m['penetration_m'], float(np.maximum(self.radius - sd, 0).max()))
        m['pass_through_vertices'] = max(m['pass_through_vertices'], int((sd < 0).sum()))
        strain = np.linalg.norm(q[self.edges[:, 0]] - q[self.edges[:, 1]], axis=1) / self.lengths - 1
        m['stretch'] = max(m['stretch'], float(strain.max()))
        return q, v, sd


def rest_contact(e, shape):
    """Inputs of a resting particle's contact load on `shape`: heaviest particle mass, gravity, contact band (particle
    radius + shape margin) and the pair stiffness (mean of the scene and shape ke, as Newton's VBD averages them)."""
    model = e.model
    i = next(k for k, label in enumerate(model.shape_label) if shape in label)
    return dict(mass=float(model.particle_mass.numpy().max()), gravity=float(np.linalg.norm(model.gravity.numpy()[0])),
                radius=float(model.particle_radius.numpy().max() + model.shape_margin.numpy()[i]),
                ke=float((model.soft_contact_ke + model.shape_material_ke.numpy()[i]) / 2))


def rest(backend, device, root, cache):
    # measure.rest: 20 x 20 cm, 40 x 40 cells, 30 Hz; settle 1 s, observe 2 s.
    e = compile_at(root, vbd_scene(backend, [table()], [cloth([-.1, -.1, TOP + .004], [.2, .2], [40, 40])], hz=30),
                   device, cache)
    try:
        s = Samples(e, [TABLE])
        for _ in range(30):
            e.step()
        initial = e.state_0.particle_q.numpy().copy()
        m = s.values
        m.update(drift_m=0., speed_m_s=0., bounce_events=0, contact=rest_contact(e, 'table'))
        for _ in range(60):
            e.step()
            q, v, sd = s.read()
            m['drift_m'] = max(m['drift_m'], float(np.linalg.norm(q - initial, axis=1).max()))
            m['speed_m_s'] = max(m['speed_m_s'], float(np.linalg.norm(v, axis=1).max()))
            if not (sd < s.radius + .002).any() or float(v[:, 2].max()) > .01:
                m['bounce_events'] += 1
        return m
    finally:
        e.close()


def landing(backend, device, root, cache):
    # measure.landing analogue: 10 x 10 cm terry towel, 5 mm grid, r = 1.6 mm, dropped flat from 3 cm; 60 Hz, 1.5 s.
    radius = .0016
    towel = dict(name='towel', position=[-.05, -.05, TOP + radius + .03], size=[.1, .1], cells=[20, 20],
                 areal_density=.45, particle_radius=radius, tri_ke=158., tri_ka=135., tri_kd=0., edge_ke=3e-6, edge_kd=0.,
                 zero_rest_angle=True)
    e = compile_at(root, vbd_scene(backend, [table()], [towel]), device, cache)
    try:
        s = Samples(e, [TABLE])
        heights, speeds = [], []
        for _ in range(90):
            e.step()
            q, v, _ = s.read()
            heights.append(q[:, 2].copy())
            speeds.append(float(np.linalg.norm(v, axis=1).max()))
        z, speed = np.array(heights, dtype=np.float64), np.array(speeds)
        landed = np.flatnonzero(z.min(1) < TOP + radius + 5e-4)
        after = z[int(landed[0]) if len(landed) else len(z) - 1:]
        moving = np.flatnonzero(speed[len(z) - len(after):] > .02)
        m = s.values
        m.update(landed=bool(len(landed)), rebound_m=float((after - np.minimum.accumulate(after, axis=0)).max()),
                 settle_s=float((moving[-1] + 1) / 60) if len(moving) else 0., final_speed_m_s=float(speed[-30:].max()))
        return m
    finally:
        e.close()


def incline(backend, device, root, cache, mu, ratio):
    """6 x 6 cm cloth on a fixed incline at tan(theta) = ratio * mu_eff, 3 s; creep = downslope speed in the last 1 s."""
    mu_eff = math.sqrt(mu * .5)  # both backends combine cloth and table friction as sqrt(mu * mu_table)
    rot = Rotation.from_rotvec([0, math.atan(ratio * mu_eff), 0])
    quat, n = rot.as_quat(), rot.apply([0, 0, 1])
    top = np.array([0., 0., TOP])
    centre = top - n * .025
    corner = top + n * .004 + rot.apply([-.03, -.03, 0])
    raw = vbd_scene(backend, [table(quat, centre)], [cloth(corner, [.06, .06], [12, 12], quat)], mu=mu)
    e = compile_at(root, raw, device, cache)
    try:
        s = Samples(e, [(centre, quat, TABLE[2])])
        xs = []
        for _ in range(180):
            e.step()
            q, _, _ = s.read()
            xs.append(rot.inv().apply(q - top)[:, 0].mean())
        return dict(s.values, mu_eff=mu_eff, creep_m_s=float(xs[-1] - xs[-61]), total_slip_m=float(xs[-1] - xs[0]))
    finally:
        e.close()


def slide(backend, device, root, cache, mu=.25, below=.9, above=1.05):
    """Sliding onset bracket: no sliding at `below` x the friction limit, sliding at `above` x. Sliding = a creep of
    more than .02 m/s (measure.slide's sustained-sliding speed) or leaving the incline (slip > 5 cm)."""
    rows = {r: incline(backend, device, root / str(r), cache, mu, r) for r in (below, above)}
    slid = {r: v['creep_m_s'] > .02 or v['total_slip_m'] > .05 for r, v in rows.items()}
    bracket = slid[above] and not slid[below]
    mu_eff = rows[below]['mu_eff']
    return dict(sliding=slid[above], finite=all(v['finite'] for v in rows.values()),
                tangent_error=(above - below) * mu_eff if bracket else float('inf'),
                readings={str(r): dict(v, sliding=slid[r]) for r, v in rows.items()})


def _crest(root, half=.1, cells=20, L=.04, alpha=math.radians(60)):
    """Flat towel with a tent-shaped crest along y (its rest shape, so no initial strain)."""
    def xz(si):
        a = abs(si)
        if a <= L:
            return math.copysign(a * math.cos(alpha), si), (L - a) * math.sin(alpha)
        return math.copysign(L * math.cos(alpha) + (a - L), si), 0.
    s = np.linspace(-half, half, cells + 1)
    verts = np.array([[xz(si)[0], yj, xz(si)[1]] for si in s for yj in s])
    n, faces = cells + 1, []
    for i in range(cells):
        for j in range(cells):
            a = i * n + j
            faces += ([[a, a + n, a + n + 1], [a, a + n + 1, a + 1]] if (i + j) % 2 else
                      [[a, a + n, a + 1], [a + n, a + n + 1, a + 1]])
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'crest.npz'
    np.savez_compressed(path, vertices=verts, faces=np.array(faces))
    return dict(root=str(root), path=path.name, sha256=digest(path), license='generated')


class Kinematic:
    """Prescribed finger poses in place of the one-way MuJoCo step: pose(t) -> [(position, quaternion xyzw), ...]."""

    def __init__(self, e, pose):
        self.pose, self.t = pose, 0.

        def step(state_in, state_out, control, contacts, dt):
            before, after = self.pose(self.t), self.pose(self.t + dt)
            self.t += dt
            qd = np.zeros((len(after), 6), dtype=np.float32)
            for i, ((p0, _), (p1, _)) in enumerate(zip(before, after)):
                qd[i, :3] = (np.asarray(p1) - np.asarray(p0)) / dt  # Newton body_qd = (linear, angular)
            state_out.body_q.assign(np.array([[*p, *q] for p, q in after], dtype=np.float32))
            state_out.body_qd.assign(qd)
        e.solver.rigid.step = step
        start = np.array([[*p, *q] for p, q in pose(0.)], dtype=np.float32)
        for state in (e.state_0, e.state_1):
            state.body_q.assign(start)
            state.body_qd.zero_()


def grasp(backend, device, root, cache):
    """Towel crest pinched by two kinematic finger boxes and lifted 10 cm in 2.75 s (one_way, 60 Hz)."""
    r = .003
    # ARS terry membrane; edge_ke raised from 3e-6 so that the crest keeps its shape.
    towel = dict(name='towel', position=[0, 0, TOP + r], surface=_crest(root / 'mesh'), areal_density=.45,
                 particle_radius=r, tri_ke=158., tri_ka=135., tri_kd=0., edge_ke=1e-2, edge_kd=0.)
    half = (.005, .025, .015)
    open_x, closed_x, z0 = .045, half[0] + .001, TOP + .002 + half[2]  # closed: inner faces 1 mm off the crest plane

    def pose(t):
        x = open_x if t < .5 else open_x + (closed_x - open_x) * (t - .5) / .5 if t < 1. else closed_x
        dz = 0. if t < 1.25 else min(.1 * (t - 1.25), .1)
        return [((-x, 0., z0 + dz), (0., 0., 0., 1.)), ((x, 0., z0 + dz), (0., 0., 0., 1.))]
    bodies = [dict(name=name, position=[x, 0, z0], half_extents=list(half), density=500., friction=.8)
              for name, x in (('finger_l', -open_x), ('finger_r', open_x))]
    raw = dict(schema_version=1, bodies=bodies, solver='mujoco', vbd_backend=backend, control_hz=60, substeps=8,
               solver_iterations=20, ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.8),
               cloths=[towel], statics=[table()],
               one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=10))
    e = compile_at(root, raw, device, cache)
    try:
        Kinematic(e, pose)
        s = Samples(e, [TABLE])
        frames = 165
        for k in range(frames):
            e.step()
            q, _, _ = s.read()
            inside = sum(int((box_distance(q, p, qq, half) < 0).sum()) for p, qq in pose((k + 1) / 60))
            s.values['pass_through_vertices'] = max(s.values['pass_through_vertices'], inside)
        q = e.state_0.particle_q.numpy()
        lifted = float((q[:, 2] > TOP + .05).mean())
        return dict(s.values, lifted_fraction=lifted, grasped=lifted > .2,
                    vertices_in_hull_end=sum(int((box_distance(q, p, qq, half) < 0).sum()) for p, qq in pose(frames / 60)))
    finally:
        e.close()


class FingerServo:
    """Critically damped PD wrench per finger body towards pose(t) (gravity compensated, upright), added to body_f in
    front of the one-way MuJoCo step: the fingers are dynamic bodies, so they feel what the coupling feeds back.
    Logs, per substep, the cloth wrench the coupling read on each finger (solver.load, one substep old)."""

    def __init__(self, e, ids, pose, wn=100., wr=60.):
        self.e, self.ids, self.pose, self.t = e, ids, pose, 0.
        model = e.model
        self.mass = model.body_mass.numpy()[ids]
        self.inertia = np.array([np.diag(i) for i in model.body_inertia.numpy()[ids]])
        self.kp, self.kd, self.wr = self.mass * wn ** 2, self.mass * 2 * wn, wr
        self.gravity = -float(model.gravity.numpy()[0][2])
        self.loads = []  # (t, [finger, 6])
        original = e.solver.rigid.step

        def step(state_in, state_out, control, contacts, dt):
            load = getattr(e.solver, 'load', None)
            if load is not None:
                self.loads.append((self.t, load.numpy()[ids].copy()))
            q, qd, f = state_in.body_q.numpy(), state_in.body_qd.numpy(), state_in.body_f.numpy()
            now, after = self.pose(self.t), self.pose(self.t + dt)
            for j, b in enumerate(ids):
                target, velocity = np.asarray(now[j][0]), (np.asarray(after[j][0]) - np.asarray(now[j][0])) / dt
                f[b, :3] += (self.kp[j] * (target - q[b, :3]) + self.kd[j] * (velocity - qd[b, :3])
                             + (0., 0., self.mass[j] * self.gravity))
                vec = q[b, 3:6] * (1. if q[b, 6] >= 0 else -1.)  # small-angle orientation error to identity
                f[b, 3:] += self.inertia[j] * (-self.wr ** 2 * 2 * vec - 2 * self.wr * qd[b, 3:])
            state_in.body_f.assign(f)
            self.t += dt
            original(state_in, state_out, control, contacts, dt)
        e.solver.rigid.step = step


def servo_grasp(backend, device, root, cache, coupling='one_way', relax=None):
    """Towel crest pinched by two servo-driven (dynamic) finger boxes and lifted 10 cm (one_way, 60 Hz, 2.75 s), with
    cloth_coupling `coupling`. Finger load = the coupling's cloth wrench on both fingers, z, mean and std over t > 2.4 s
    (holding); net_force only."""
    r = .003
    towel = dict(name='towel', position=[0, 0, TOP + r], surface=_crest(root / 'mesh'), areal_density=.45,
                 particle_radius=r, tri_ke=158., tri_ka=135., tri_kd=0., edge_ke=1e-2, edge_kd=0.)
    half = (.005, .025, .015)
    open_x, closed_x = .045, half[0] + .001
    z0 = TOP + 2 * r + .001 + half[2]  # finger bottoms 1 mm above the flat towel: dynamic fingers start free

    def pose(t):
        x = open_x if t < .5 else open_x + (closed_x - open_x) * (t - .5) / .5 if t < 1. else closed_x
        dz = 0. if t < 1.25 else min(.1 * (t - 1.25), .1)
        return [((-x, 0., z0 + dz), (0., 0., 0., 1.)), ((x, 0., z0 + dz), (0., 0., 0., 1.))]
    bodies = [dict(name=name, position=[x, 0, z0], half_extents=list(half), density=2000., friction=.8)
              for name, x in (('finger_l', -open_x), ('finger_r', open_x))]
    raw = dict(schema_version=1, bodies=bodies, solver='mujoco', vbd_backend=backend, control_hz=60, substeps=8,
               solver_iterations=20, ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.8),
               cloths=[towel], statics=[table()],
               one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=10))
    if coupling != 'one_way':
        raw['cloth_coupling'] = coupling
    if relax is not None:
        raw['cloth_coupling_relax'] = relax
    e = compile_at(root, raw, device, cache)
    try:
        names = list(e.model.body_label)
        ids = [next(i for i, n in enumerate(names) if n.endswith(k)) for k in ('finger_l', 'finger_r')]
        servo = FingerServo(e, ids, pose)
        s = Samples(e, [TABLE])
        frames, track, tilt = 165, [], 0.
        for k in range(frames):
            e.step()
            q, _, _ = s.read()
            bq = e.state_0.body_q.numpy()[ids]
            targets = pose((k + 1) / 60)
            track.append(max(float(np.linalg.norm(b[:3] - np.asarray(p))) for b, (p, _) in zip(bq, targets)))
            tilt = max(tilt, *(2 * math.asin(min(1., float(np.linalg.norm(b[3:6])))) for b in bq))
            inside = sum(int((box_distance(q, b[:3], b[3:], half) < 0).sum()) for b in bq)
            s.values['pass_through_vertices'] = max(s.values['pass_through_vertices'], inside)
        q = e.state_0.particle_q.numpy()
        bq = e.state_0.body_q.numpy()[ids]
        lifted = float((q[:, 2] > TOP + .05).mean())
        weight = float(e.model.particle_mass.numpy().sum()) * servo.gravity
        m = dict(s.values, coupling=coupling, relax=getattr(e.solver, 'relax', None), lifted_fraction=lifted,
                 grasped=lifted > .2, centroid_rise_m=float(q[:, 2].mean() - (TOP + r)), towel_weight_n=weight,
                 vertices_in_hull_end=sum(int((box_distance(q, b[:3], b[3:], half) < 0).sum()) for b in bq),
                 track_error_max_m=max(track), finger_tilt_max_rad=tilt)
        if servo.loads:
            t = np.array([t for t, _ in servo.loads])
            fz = np.array([w[:, 2].sum() for _, w in servo.loads])[t > 2.4]
            m.update(finger_load_z_mean_n=float(fz.mean()), finger_load_z_std_n=float(fz.std()),
                     load_over_weight=float(-fz.mean() / weight))
        return m
    finally:
        e.close()

"""Cloth self-contact under one_way (MuJoCo rigid solver + VBD or NeDO particles): a sheet folded onto itself lies on a
table next to a rigid box; the upper layer must rest on the lower one with self_contact and falls through it without.

Rig: a 16 x 16 cm terry sheet (ARS terry membrane, 4 mm grid, r = 1.6 mm) whose rest shape is already folded in two: a
flat lower half on the table, a half-circle fold of radius 5 mm, and the upper half 10 mm above the lower one. 1 s at
60 Hz x 8 substeps. Pass-through = vertices of the upper half (more than 3 cm from the fold) closer to the table than
one particle radius above the lower half's centres; they are what the upper layer looks like after falling through.
CUDA only (minutes on CPU). NeDO rows need torch, newton-neural, ARS_NEDO_CHECKPOINT and CUDA and skip otherwise.
"""
import json
import os
import sys
import unittest

import numpy as np

from ars.base.records.artifacts import RunContext

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
TOP, R, HALF, FOLD = .05, .0016, .08, .005  # table top, particle radius, half length, fold radius


def folded_sheet(width=.16, cell=.004):
    """Vertices and faces of the sheet folded about x = 0: lower half x in [0, HALF] at z = 0, fold, upper half at
    z = 2 * FOLD. Every edge keeps the flat sheet's length (arc length parametrisation)."""
    arc = np.pi * FOLD
    total = 2 * HALF + arc
    s = np.linspace(0., total, int(round(total / cell)) + 1)
    path = []
    for si in s:
        if si <= HALF:
            path.append((HALF - si, 0.))
        elif si <= HALF + arc:
            a = (si - HALF) / FOLD
            path.append((-FOLD * np.sin(a), FOLD - FOLD * np.cos(a)))
        else:
            path.append((si - HALF - arc, 2 * FOLD))
    ys = np.linspace(-width / 2, width / 2, int(round(width / cell)) + 1)
    vertices = np.array([[x, y, z] for x, z in path for y in ys])
    n, faces = len(ys), []
    for i in range(len(s) - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += [[a, a + n, a + n + 1], [a, a + n + 1, a + 1]]
    return vertices, np.array(faces), np.repeat(s, n)


def scene(backend, root, self_contact):
    from ars.world.assets.sources import digest
    vertices, faces, _ = folded_sheet()
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'sheet.npz', vertices=vertices, faces=faces)
    sheet = dict(name='sheet', position=[0., 0., TOP + R], areal_density=.45, particle_radius=R, tri_ke=158., tri_ka=135.,
                 tri_kd=0., edge_ke=3e-6, edge_kd=0.,
                 surface=dict(root=str(root), path='sheet.npz', sha256=digest(root / 'sheet.npz'), license='generated'))
    raw = dict(schema_version=1, solver='mujoco', vbd_backend=backend, control_hz=60, substeps=8, solver_iterations=20,
               ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.5),
               bodies=[dict(name='box', position=[.2, 0., TOP + .02], half_extents=[.02, .02, .02], density=500.)],
               statics=[dict(name='table', kind='box', position=[0., 0., TOP - .025], half_extents=[.3, .3, .025])],
               cloths=[sheet], one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=10))
    if self_contact:
        raw['self_contact'] = dict(distance=2 * R, topological_filter=2)
    return raw


def fold(backend, self_contact, device=DEVICE):
    """Readings after 1 s: pass-through vertex count of the upper half, its lowest height, finiteness."""
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    tag = f"{backend}-{'on' if self_contact else 'off'}"
    context = RunContext.create(task_id=f'one-way-self-contact-{tag}', candidate_commit='0' * 40)
    root = context.temporary / 'scene'
    raw = scene(backend, root, self_contact)
    (root / 'scene.json').write_text(json.dumps(raw))
    e = compile_scene(load_project(root / 'scene.json')[0], device=device, use_cuda_graph=False, cache=context.cache)
    try:
        _, _, s = folded_sheet()
        upper = s > HALF + np.pi * FOLD + .03
        through, finite = 0, True
        for _ in range(60):
            e.step()
            q = e.state_0.particle_q.numpy()
            finite &= bool(np.isfinite(q).all())
            through = max(through, int((q[upper, 2] < TOP + 2 * R).sum()))
        q = e.state_0.particle_q.numpy()
        values = dict(backend=backend, self_contact=self_contact, pass_through_vertices=through, upper=int(upper.sum()),
                      upper_lowest_mm=round(1e3 * float(q[upper, 2].min() - TOP), 3),
                      upper_median_mm=round(1e3 * float(np.median(q[upper, 2]) - TOP), 3), finite=finite)
        print('ARS_ONE_WAY_SELF_CONTACT ' + json.dumps(values), file=sys.stderr, flush=True)
        return values
    finally:
        e.close()


def _nedo_missing():
    try:
        import torch
        import newton_neural  # noqa: F401
    except ImportError as exc:
        return f'needs torch and newton-neural ({exc})'
    path = os.environ.get('ARS_NEDO_CHECKPOINT', '')
    if not path or not os.path.isfile(path):
        return 'needs ARS_NEDO_CHECKPOINT (NeDO weights)'
    if not torch.cuda.is_available():
        return 'NeDO needs CUDA'
    return None


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
class OneWaySelfContactVBD(unittest.TestCase):
    def test_folded_layer_rests_on_lower_layer(self):
        on = fold('vbd', True)
        self.assertTrue(on['finite'], on)
        self.assertEqual(on['pass_through_vertices'], 0, on)

    def test_without_self_contact_the_layer_falls_through(self):
        # Evidence that the rig detects pass-through: the default (self_contact off) lets the upper layer sink to the
        # table through the lower one.
        off = fold('vbd', False)
        self.assertGreater(off['pass_through_vertices'], off['upper'] // 2, off)


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
@unittest.skipIf(_nedo_missing(), _nedo_missing())
class OneWaySelfContactNeDO(unittest.TestCase):
    def test_folded_layer_rests_on_lower_layer(self):
        on = fold('nedo', True)
        self.assertTrue(on['finite'], on)
        self.assertEqual(on['pass_through_vertices'], 0, on)

    def test_without_self_contact_the_layer_falls_through(self):
        off = fold('nedo', False)
        self.assertGreater(off['pass_through_vertices'], off['upper'] // 2, off)


# ---------------------------------------------------------------- YAM pinch-lift under one_way with self-contact

YAM_FINGERS = ('lf_down', 'rf_down')  # finger bodies (pads and tips)
YAM_HULLS = ('lf_rot', 'lf_down', 'rf_rot', 'rf_down')  # every particle-colliding finger hull
# Gripper input: left_finger travel [m]. The pads are 72.5 mm apart open and 0.45 mm apart at travel 0, about 1.92 mm
# of gap per mm of travel. The pinch closes to YAM_PINCH, a 5.1 mm pad gap: the crest's two layers need 4 R = 6.4 mm
# (particle radius at each pad, self-contact distance 2 R between the layers), so they are squeezed by 1.3 mm and held
# by friction. one_way does not let the cloth stop the fingers: closing to travel 0 asks the cloth for a gap it cannot
# have, and VBD either leaves that contact unconverged (a lift that depends on the iteration count and the run) or,
# converged, pushes vertices into the fingers.
YAM_OPEN, YAM_PINCH = .037524, .0025


def crest_sheet(half=.1, cell=.005, rise=.04, alpha=np.radians(60)):
    """Flat sheet with a tent-shaped crest along y through x = 0 (its rest shape: no initial strain); rest lengths are
    the flat sheet's. As measure_native._crest at a 5 mm grid, under the 6 mm YAM pad half-width."""
    def xz(si):
        a = abs(si)
        if a <= rise:
            return np.copysign(a * np.cos(alpha), si), (rise - a) * np.sin(alpha)
        return np.copysign(rise * np.cos(alpha) + (a - rise), si), 0.
    s = np.linspace(-half, half, int(round(2 * half / cell)) + 1)
    vertices = np.array([[*xz(si)[:1], yj, xz(si)[1]] for si in s for yj in s])
    n, faces = len(s), []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += ([[a, a + n, a + n + 1], [a, a + n + 1, a + 1]] if (i + j) % 2 else
                      [[a, a + n, a + 1], [a + n, a + n + 1, a + 1]])
    return vertices, np.array(faces)


def yam_scene(backend, root, repo, crest_x=.32):
    from ars.world.assets.sources import digest
    vertices, faces = crest_sheet()
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'crest.npz', vertices=vertices, faces=faces)
    pack = repo / 'content/robots/arms/yam'
    # ARS terry membrane, edge_ke raised so that the crest stands until the pinch (35 mm high from the first frame to
    # the close). At 1e-2 it sagged to 15-20 mm within 0.3 s and toppled to a side picked by GPU rounding, 15-23 mm off
    # the pinch line, so the pads swept a fallen fold instead of pinching the crest.
    sheet = dict(name='sheet', position=[crest_x, 0., R], areal_density=.45, particle_radius=R, tri_ke=158., tri_ka=135.,
                 tri_kd=0., edge_ke=.1, edge_kd=0.,
                 surface=dict(root=str(root), path='crest.npz', sha256=digest(root / 'crest.npz'), license='generated'))
    return dict(schema_version=1, bodies=[], solver='mujoco', vbd_backend=backend, control_hz=60, substeps=8,
                solver_iterations=20, ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.8),
                robots=[dict(name='arm', pack=str(pack / 'manifest.json'),
                             source_root=str(repo / 'third_party/mujoco_menagerie'))],
                statics=[dict(name='table', kind='box', position=[.3, 0., -.025], half_extents=[.4, .4, .025])],
                cloths=[sheet], one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=40),
                self_contact=dict(distance=2 * R, topological_filter=2, vertex_capacity=64, edge_capacity=128))
    # soft_iterations 40: the friction on the squeezed two-layer contact holds only once VBD converges there (lifted
    # 0.09 / 0.38 at 10 iterations, 0.54 / 0.58 at 20, 0.77 / 0.78 at 40, two runs each).
    # (the pinch squeezes the crest's two sides together: before its body-DAT override kept Newton's self-contact DAT,
    # NeDO overflowed the default 32-row vertex buffer by 2)


def _top_down(tool, closing, across):
    """Orientation (xyzw) pointing the tool straight down with the jaws closing along the horizontal `across`."""
    from scipy.spatial.transform import Rotation
    world = np.array([[0., 0., -1.], [*across, 0.]])
    local = np.array([tool, closing])
    return Rotation.from_matrix(np.column_stack([*world, np.cross(*world)])
                                @ np.column_stack([*local, np.cross(*local)]).T).as_quat()


def _gripper_geometry(seed, descriptor):
    """Tool axis, closing direction and fingertip reach along the tool axis, in the TCP frame (rigid seed scene)."""
    from ars.world.physics.probes.cloth.intersection import _frame, finger_hulls
    from ars.world.robots.tcp import pose
    origin, rotation = _frame(pose(seed, descriptor))
    body_q = seed.state_0.body_q.numpy()
    tool = rotation.inv().apply(origin - body_q[descriptor['body_index']][:3])
    tool /= np.linalg.norm(tool)
    reach, centres = -np.inf, {}
    for b, local, corners, _ in finger_hulls(seed.model, YAM_FINGERS):
        p, r = _frame(body_q[b]); lp, lr = _frame(local)
        world = rotation.inv().apply(p + r.apply(lp + lr.apply(corners)) - origin)
        reach = max(reach, float((world @ tool).max()))
        centres.setdefault(b, []).append(world.mean(0))
    a, b = (np.mean(c, axis=0) for c in centres.values())
    closing = (b - a) - ((b - a) @ tool) * tool
    return tool, closing / np.linalg.norm(closing), reach


def yam_pinch(backend, device=DEVICE, crest_x=.32, clearance=.008, lift=.10):
    """A YAM parallel gripper pinches the crest from above, closing across it, and lifts it `lift` (one_way,
    self-contact on). Returns the cloth-penetration rows (pass-through edges while closed, vertices inside a finger
    at the end, and the most vertices inside a finger at any frame with the deepest one), the lifted fraction and the
    pinch height."""
    from pathlib import Path
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.world.robots.tcp import TcpSolver, descriptors
    from ars.world.physics.probes.cloth.intersection import finger_hulls, inside_depth, pass_through, vertices_inside
    repo = Path(__file__).resolve().parents[2]
    context = RunContext.create(task_id=f'one-way-yam-pinch-{backend}', candidate_commit='0' * 40)
    root = context.temporary / 'scene'
    raw = yam_scene(backend, root, repo, crest_x)

    def compile_(name, data):
        (root / name).write_text(json.dumps(data))
        return compile_scene(load_project(root / name)[0], device=device, use_cuda_graph=False, cache=context.cache)
    seed = compile_('rigid.json', {k: v for k, v in raw.items()
                                   if k not in ('cloths', 'soft_contact', 'one_way', 'self_contact', 'vbd_backend')})
    try:
        descriptor = descriptors(seed)[0]
        tool, closing, reach = _gripper_geometry(seed, descriptor)
        ik = TcpSolver(seed, 'arm')
        down = _top_down(tool, closing, [1., 0.])  # jaws close along x, across the crest
        pinch_z = reach + clearance
        commands, warm = {}, None
        for name, z in (('park', pinch_z + .12), ('pinch', pinch_z), ('lift', pinch_z + lift)):
            solved = ik.solve([crest_x, 0., z, *down], previous=warm, budget_s=2.)
            warm = commands[name] = solved['inputs']
        raw['robots'][0]['initial_joints'] = dict(zip(ik.local.problem.joints,
                                                      [commands['park'][a] for a in ik.local.problem.actuators]))
        e = compile_('scene.json', raw)
    finally:
        seed.close()
    try:
        hulls = finger_hulls(e.model, YAM_HULLS)
        edges = np.unique(np.sort(e.model.tri_indices.numpy()[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        thickness = 2 * R
        through, finite, previous, inside, depth = 0, True, commands['park'], 0, 0.
        for phase, goal, n, grip in (('settle', 'park', 30, YAM_OPEN), ('descend', 'pinch', 60, YAM_OPEN),
                                     ('close', 'pinch', 60, None), ('lift', 'lift', 90, YAM_PINCH),
                                     ('hold', 'lift', 30, YAM_PINCH)):
            target = commands[goal]
            for k in range(n):
                t = min(1., (k + 1) / (.75 * n))
                command = {a: q + t * (target[a] - q) for a, q in previous.items()}
                g = YAM_OPEN + t * (YAM_PINCH - YAM_OPEN) if grip is None else grip
                e.robots.set_actuator_controls('arm', {**command, 'gripper': g})
                e.step()
                q = e.state_0.particle_q.numpy()
                finite &= bool(np.isfinite(q).all())
                body_q = e.state_0.body_q.numpy()
                inside = max(inside, vertices_inside(q, body_q, hulls))
                depth = max(depth, inside_depth(q, body_q, hulls))
                if phase in ('close', 'lift', 'hold'):
                    through = max(through, pass_through(q, edges, e.state_0.body_q.numpy(), hulls, thickness))
            previous = command
        q = e.state_0.particle_q.numpy()
        values = dict(backend=backend, pass_through_edges=int(through),
                      vertices_in_hull_end=int(vertices_inside(q, e.state_0.body_q.numpy(), hulls)),
                      inside_any_frame_vertices=int(inside), inside_any_frame_depth_m=round(depth, 7),
                      lifted_fraction=round(float((q[:, 2] > .05).mean()), 3), pinch_z_mm=round(1e3 * pinch_z, 1),
                      finite=finite)
        print('ARS_ONE_WAY_YAM_PINCH ' + json.dumps(values), file=sys.stderr, flush=True)
        return values
    finally:
        e.close()


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
class OneWayYamPinchVBD(unittest.TestCase):
    """Imported robot + cloth + self-contact under one_way: cloth-penetration rule and a lift."""

    def test_pinch_lift(self):
        r = yam_pinch('vbd')
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['pass_through_edges'], 0, r)
        self.assertEqual(r['vertices_in_hull_end'], 0, r)
        self.assertGreater(r['lifted_fraction'], .1, r)  # 0.68-0.80 in 24 runs, 3 per GPU
        self.assertEqual(r['inside_any_frame_vertices'], 0, r)


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
@unittest.skipIf(_nedo_missing(), _nedo_missing())
class OneWayYamPinchNeDO(unittest.TestCase):
    def test_pinch_lift(self):
        r = yam_pinch('nedo')
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['pass_through_edges'], 0, r)
        self.assertEqual(r['vertices_in_hull_end'], 0, r)
        self.assertGreater(r['lifted_fraction'], .1, r)
        self.assertEqual(r['inside_any_frame_vertices'], 0, r)


# ---------------------------------------------------------------- object pack draped with cloth under one_way

def drape(backend, device=DEVICE):
    """A free convex-mesh object pack (tests/fixtures/ex_s1_fixtures 'mesh-wedge', an 8 x 6 x 4 cm prism) rests on the
    table; a 16 x 16 cm terry sheet falls onto it from 2 cm above and drapes over it (one_way, self-contact on).
    Returns the vertices inside the object at the end, whether the sheet both covers the object and reaches the
    table, and how far the object moved."""
    import importlib.util
    from pathlib import Path
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.world.physics.probes.cloth.intersection import finger_hulls, vertices_inside
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('ex_s1_fixtures', repo / 'tests/fixtures/ex_s1_fixtures.py')
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    context = RunContext.create(task_id=f'one-way-drape-{backend}', candidate_commit='0' * 40)
    root = context.temporary / 'scene'
    root.mkdir(parents=True, exist_ok=True)
    packs = fx.build(root / 'fixtures')
    # The wedge body sits 5 cm above the instance origin and is 4 cm tall: instance z = TOP - 3 cm puts it on the table.
    wedge = fx.instance(packs, 'mesh-wedge', 'wedge', position=(0., 0., TOP - .03 + .0005))
    sheet = dict(name='sheet', position=[-.08, -.08, TOP + .04 + .02], size=[.16, .16], cells=[32, 32], areal_density=.45,
                 particle_radius=R, tri_ke=158., tri_ka=135., tri_kd=0., edge_ke=3e-6, edge_kd=0., zero_rest_angle=True)
    raw = dict(schema_version=1, bodies=[], solver='mujoco', vbd_backend=backend, control_hz=60, substeps=8,
               solver_iterations=20, ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.5),
               objects=[wedge], cloths=[sheet],
               statics=[dict(name='table', kind='box', position=[0., 0., TOP - .025], half_extents=[.3, .3, .025])],
               one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=10),
               self_contact=dict(distance=2 * R, topological_filter=2))
    (root / 'scene.json').write_text(json.dumps(raw))
    e = compile_scene(load_project(root / 'scene.json')[0], device=device, use_cuda_graph=False, cache=context.cache)
    try:
        hulls = finger_hulls(e.model, ('wedge',))
        start = e.state_0.body_q.numpy()[hulls[0][0], :3].copy()
        inside, finite = 0, True
        for _ in range(90):
            e.step()
            q = e.state_0.particle_q.numpy()
            finite &= bool(np.isfinite(q).all())
            inside = max(inside, vertices_inside(q, e.state_0.body_q.numpy(), hulls))
        q = e.state_0.particle_q.numpy()
        moved = float(np.linalg.norm(e.state_0.body_q.numpy()[hulls[0][0], :3] - start))
        values = dict(backend=backend, hull_shapes=len(hulls), vertices_inside_max=int(inside),
                      top_mm=round(1e3 * float(q[:, 2].max() - TOP), 2), lowest_mm=round(1e3 * float(q[:, 2].min() - TOP), 2),
                      object_moved_mm=round(1e3 * moved, 2), finite=finite)
        print('ARS_ONE_WAY_DRAPE ' + json.dumps(values), file=sys.stderr, flush=True)
        return values
    finally:
        e.close()


def _drape_checks(case, r):
    case.assertTrue(r['finite'], r)
    case.assertEqual(r['hull_shapes'], 1, r)
    case.assertEqual(r['vertices_inside_max'], 0, r)
    case.assertGreater(r['top_mm'], 40., r)  # rests on the 4 cm object
    case.assertLess(r['lowest_mm'], 2 * R * 1e3 + .5, r)  # and its edges reach the table
    case.assertLess(r['object_moved_mm'], 5., r)  # the object stays where it was (one_way: the cloth does not push it)


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
class OneWayDrapeVBD(unittest.TestCase):
    def test_sheet_drapes_over_object_pack(self):
        _drape_checks(self, drape('vbd'))


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
@unittest.skipIf(_nedo_missing(), _nedo_missing())
class OneWayDrapeNeDO(unittest.TestCase):
    def test_sheet_drapes_over_object_pack(self):
        _drape_checks(self, drape('nedo'))


if __name__ == '__main__':
    unittest.main()

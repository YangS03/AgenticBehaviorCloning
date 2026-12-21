"""Evidence for widened solver scopes (base.contracts.solvers SolverInfo.scope_evidence): each class runs the
combination a row admits and measures it."""
import json
import os
import sys
import unittest

import numpy as np

from ars.base.records.artifacts import RunContext

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
TOP = .05  # table top [m]


def build(raw, task):
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.scene.compiler import compile_scene
    context = RunContext.create(task_id=task, candidate_commit='0' * 40)
    return compile_scene(SceneConfig.from_dict(json.loads(json.dumps(raw))), device=DEVICE, use_cuda_graph=False,
                         cache=context.cache)


def report(tag, values):
    print(f'ARS_SOLVER_SCOPE_{tag} ' + json.dumps(values), file=sys.stderr, flush=True)
    return values


def rotation(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q)


def tet_volumes(e, points):
    tets = e.model.tet_indices.numpy()
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    return np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a) / 6


def table():
    return dict(name='table', kind='box', position=[0., 0., TOP - .025], half_extents=[.4, .4, .025])


def sponge(name='sponge', position=(0., 0., .2), size=(.06, .06, .02), cells=(4, 4, 2), r=.002):
    """The examples/soft-goods/deformables/sponge material; position = centre of the bottom face."""
    return dict(name=name, position=list(position), density=60., young=2e4, poisson=.25, stiffness_damping=.005,
                particle_radius=r, size=list(size), cells=list(cells))


def sheet(position, size=(.12, .12), cells=(24, 24), r=.0016):
    """ARS terry membrane (tests/integration/test_one_way_self_contact); position = a corner."""
    return dict(name='sheet', position=list(position), size=list(size), cells=list(cells), areal_density=.45,
                particle_radius=r, tri_ke=158., tri_ka=135., tri_kd=0., edge_ke=3e-6, edge_kd=0.)


def run(e, steps, hulls=None):
    """Steps; returns particle and body trajectories, the most particles inside the hulls at once and finiteness."""
    from ars.world.physics.probes.cloth.intersection import vertices_inside
    qs, bodies, inside, finite = [], [], 0, True
    for _ in range(steps):
        e.step()
        body = e.state_0.body_q.numpy().copy() if e.model.body_count else np.zeros((0, 7))
        bodies.append(body)
        if e.model.particle_count:
            q = e.state_0.particle_q.numpy().copy()
            finite &= bool(np.isfinite(q).all())
            qs.append(q)
            if hulls:
                inside = max(inside, vertices_inside(q, body, hulls))
    return np.array(qs), np.array(bodies), inside, finite


def fixtures(root, **models):
    """tests/fixtures/ex_s1_fixtures packs built under root, plus one pack per extra MJCF text (pack id = keyword)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('ex_s1_fixtures', Path(__file__).resolve().parents[1]
                                                  / 'fixtures/ex_s1_fixtures.py')
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    for name, text in models.items():
        fx.MODELS[f'{name}/{name}.xml'] = text
        fx.PACKS[name] = (f'{name}/{name}.xml', {'home': 'default'})
    return fx, fx.build(root / 'fixtures')


def cuda_lane(cls):
    return unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')(cls)


# ==== section: one_way
# ---------------------------------------------------------------- one_way: cloth and tet volume in one scene

def one_way_scene(cloth=True, soft=True, backend='vbd', coupling='one_way'):
    """Two 4 cm boxes on a table; a sheet falls 2 cm onto one and drapes over it, a sponge falls 2 cm onto the other
    (MuJoCo + one_way; backend: vbd_backend, coupling: cloth_coupling). Without either deformable the same rig is
    rigid-only."""
    raw = dict(schema_version=1, solver='mujoco', control_hz=60, substeps=8, solver_iterations=20, ground_height=-1,
               contact_gap=.001, soft_contact=dict(ke=1e4, kd=100., friction=.5),
               bodies=[dict(name='left', position=[-.15, 0., TOP + .02], half_extents=[.02, .02, .02], density=500.),
                       dict(name='right', position=[.15, 0., TOP + .02], half_extents=[.02, .02, .02], density=500.)],
               statics=[table()], one_way=dict(full_surface=True, soft_contact_margin=.01, soft_iterations=10))
    if cloth:
        raw['cloths'] = [sheet(position=(-.21, -.06, TOP + .06))]
    if soft:
        raw['softs'] = [sponge(position=(.15, 0., TOP + .06))]
    if not (cloth or soft):
        del raw['one_way']
    elif backend != 'vbd' or coupling != 'one_way':
        raw.update(vbd_backend=backend, cloth_coupling=coupling)
    return raw


def one_way_mixed(steps=90, backend='vbd', coupling='one_way'):
    """The mixed scene against a cloth-only, a sponge-only and a rigid-only run of the same rig; reset."""
    from ars.world.physics.probes.cloth.intersection import finger_hulls
    runs = {}
    for tag, cloth, soft in (('mixed', True, True), ('cloth', True, False), ('soft', False, True), ('rigid', False, False)):
        e = build(one_way_scene(cloth, soft, backend, coupling), f'scope-one-way-{tag}')
        try:
            initial = e.state_0.particle_q.numpy().copy() if e.model.particle_count else None
            hulls = finger_hulls(e.model, ('left', 'right'))
            q, body, inside, finite = run(e, steps, hulls)
            runs[tag] = dict(q=q, body=body, inside=inside, finite=finite, hulls=len(hulls))
            if tag == 'mixed':
                runs[tag].update(topology=[(t['name'], t['start'], t['end'])
                                           for t in e.topology_snapshot()['entities']],
                                 volumes=(tet_volumes(e, initial), tet_volumes(e, q[-1])))
                e.reset()
                runs[tag]['reset_error'] = float(np.abs(e.state_0.particle_q.numpy() - initial).max())
        finally:
            e.close()
    mixed, n = runs['mixed'], runs['cloth']['q'].shape[1]
    end, (v0, v) = mixed['q'][-1], mixed['volumes']
    return report('ONE_WAY_MIXED', dict(
        backend=backend, coupling=coupling, finite=mixed['finite'], hull_shapes=mixed['hulls'], vertices_inside_max=int(mixed['inside']),
        topology=mixed['topology'], cloth_particles=n,
        soft_vs_soft_only_mm=round(1e3 * float(np.abs(mixed['q'][:, n:] - runs['soft']['q']).max()), 4),
        cloth_vs_cloth_only_mm=round(1e3 * float(np.abs(mixed['q'][:, :n] - runs['cloth']['q']).max()), 4),
        body_vs_rigid_only_mm=round(1e3 * float(np.abs(mixed['body'][..., :3] - runs['rigid']['body'][..., :3]).max()), 4),
        cloth_top_mm=round(1e3 * float(end[:n, 2].max() - TOP), 2),
        cloth_only_top_mm=round(1e3 * float(runs['cloth']['q'][-1][:, 2].max() - TOP), 2),
        cloth_lowest_mm=round(1e3 * float(end[:n, 2].min() - TOP), 2),
        soft_lowest_mm=round(1e3 * float(end[n:, 2].min() - TOP), 2),
        soft_volume_change=round(float(abs(v.sum() / v0.sum() - 1)), 4), soft_min_tet_ratio=round(float((v / v0).min()), 4),
        reset_error=mixed['reset_error']))


@cuda_lane
class OneWayMixedDomains(unittest.TestCase):
    """one_way steps cloths and tet volumes of one scene in one VBD particle solve (SolverInfo ONE_WAY 'one_way')."""

    def check(self, r):
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['hull_shapes'], 2, r)
        self.assertEqual(r['vertices_inside_max'], 0, r)
        n = r['cloth_particles']
        self.assertEqual([list(t[1:]) for t in r['topology']], [[0, n], [n, n + 75]], r)  # entity spans: cloth first
        # The sponge follows the sponge-only run (0.0029-0.0084 mm, as two sponge-only runs differ: 0.0027). The
        # sheet's drape is chaotic on CUDA (two cloth-only runs differ by up to 15.8 mm; mixed vs cloth-only
        # 14.0-19.4 mm): its rest height is compared instead.
        self.assertLess(r['soft_vs_soft_only_mm'], .05, r)
        self.assertLess(abs(r['cloth_top_mm'] - r['cloth_only_top_mm']), 2., r)  # 42.73 / 42.80, 42.76 / 42.41
        self.assertGreater(r['cloth_top_mm'], 40., r)  # on the 4 cm box
        self.assertLess(r['cloth_lowest_mm'], 2 * 1.6 + .5, r)  # 1.6: its edges reach the table
        self.assertTrue(40. + 2. - .5 < r['soft_lowest_mm'] < 40. + 2. + 1., r)  # 41.98: on the box, r = 2 mm
        self.assertLess(r['soft_volume_change'], .01, r)  # 0.0004
        self.assertEqual(r['reset_error'], 0., r)

    def test_cloth_and_tet_in_one_scene(self):
        r = one_way_mixed()
        self.check(r)
        self.assertLess(r['body_vs_rigid_only_mm'], 1e-3, r)  # 0.0: the particles never move the boxes

    def test_cloth_and_tet_under_net_force(self):
        r = one_way_mixed(coupling='net_force')
        self.check(r)
        self.assertLess(r['body_vs_rigid_only_mm'], .1, r)  # 0.0011: the sheet's net force on its box


# ==== section: vbd_statics
# ---------------------------------------------------------------- native vbd: tet volume onto static obstacles

def static_sdf(shape, points):
    """Signed distance of points to a static box, sphere or cylinder (negative inside; cylinder axis = local z)."""
    local = rotation(shape.get('quaternion', (0., 0., 0., 1.))).inv().apply(points - np.asarray(shape['position']))
    if shape['kind'] == 'sphere':
        return np.linalg.norm(local, axis=1) - shape['radius']
    if shape['kind'] == 'box':
        d = np.abs(local) - np.asarray(shape['half_extents'])
    else:
        d = np.stack([np.linalg.norm(local[:, :2], axis=1) - shape['radius'], np.abs(local[:, 2]) - shape['half_height']], 1)
    return np.linalg.norm(np.maximum(d, 0.), axis=1) + np.minimum(d.max(1), 0.)


# Obstacles whose top is 10 cm up, translated and (box, cylinder) rotated; the cylinder lies along y.
STATICS = {
    'box': dict(name='support', kind='box', position=[.01, 0., .05], half_extents=[.05, .05, .05],
                quaternion=[0., 0., .0871557, .9961947]),
    'sphere': dict(name='support', kind='sphere', position=[.01, 0., .05], radius=.05),
    'cylinder': dict(name='support', kind='cylinder', position=[.01, 0., .05], radius=.05, half_height=.08,
                     quaternion=[.7071068, 0., 0., .7071068]),
}


def vbd_tet_static(kind, steps=100):
    """The examples/soft-goods/deformables/sponge block (12 x 8 x 4 cm, 4 x 4 x 2 cells, r = 2 mm) falls 5 cm onto a static
    obstacle under solver vbd and settles: depth into the obstacle, volume, rest speed, reset."""
    shape = STATICS[kind]
    raw = dict(schema_version=1, bodies=[], solver='vbd', control_hz=50., substeps=8, solver_iterations=10,
               contact_gap=.002, soft_contact=dict(ke=1e4, kd=100., friction=.4),
               softs=[sponge(position=(.01, 0., .15), size=(.12, .08, .04))], statics=[shape])
    e = build(raw, f'scope-vbd-tet-{kind}')
    try:
        p0 = e.state_0.particle_q.numpy().copy()
        v0 = tet_volumes(e, p0)
        q, _, _, finite = run(e, steps)
        depth = max(float(-static_sdf(shape, p).min()) for p in q)
        p, v = q[-1], e.state_0.particle_qd.numpy()
        vol, sdf = tet_volumes(e, p), static_sdf(shape, p)
        e.reset()
        return report('VBD_TET_STATIC', dict(
            kind=kind, finite=finite, max_depth_mm=round(1e3 * depth, 3), touching=int((sdf < .004).sum()),
            speed_max_end=round(float(np.abs(v).max()), 4), lowest_mm=round(1e3 * float(p[:, 2].min()), 2),
            volume_change=round(float(abs(vol.sum() / v0.sum() - 1)), 4), min_tet_ratio=round(float((vol / v0).min()), 4),
            reset_error=float(np.abs(e.state_0.particle_q.numpy() - p0).max())))
    finally:
        e.close()


@cuda_lane
class VBDTetOnStatics(unittest.TestCase):
    """Solver vbd simulates static obstacles under tet volumes (SolverInfo VBD condition 'statics')."""

    def test_sponge_rests_on_box_sphere_and_cylinder(self):
        for kind in STATICS:
            with self.subTest(kind):
                r = vbd_tet_static(kind)
                self.assertTrue(r['finite'], r)
                self.assertLess(r['max_depth_mm'], 0., r)  # -1.20 / -0.70 / -1.06: every particle centre clear of it
                self.assertGreater(r['touching'], 0, r)  # 17 / 4 / 10 particles within 2 r: it rests on it
                self.assertGreater(r['lowest_mm'], 50., r)  # 101.5 / 76.8 / 84.3: held above the ground
                self.assertLess(r['speed_max_end'], .01, r)  # 0.0 / 0.0011 / 0.0011 m/s
                self.assertLess(r['volume_change'], .005, r)  # 0.0008 / 0.0010 / 0.0009 (ground drop: 0.0004)
                self.assertGreater(r['min_tet_ratio'], .95, r)  # 0.9937 / 0.9761 / 0.9817
                self.assertEqual(r['reset_error'], 0., r)


# ==== section: vbd_bodies
# ---------------------------------------------------------------- native vbd: free box on cloth

def vbd_box(deformable='cloth', steps=100):
    """A 4 cm, 500 kg/m3 free box falls 3 cm onto a 16 x 16 cm sheet (r = 2 mm) lying on the ground ('cloth') or onto
    a 6 x 6 x 2 cm sponge on the ground ('soft'), solver vbd: the box must come to rest on it, no particle inside the
    box, the deformable under it pressed down."""
    from ars.world.physics.probes.cloth.intersection import finger_hulls
    r = .002
    raw = dict(schema_version=1, solver='vbd', control_hz=50., substeps=8, solver_iterations=10, contact_gap=.002,
               soft_contact=dict(ke=1e4, kd=100., friction=.5))
    if deformable == 'cloth':
        surface = r + r  # sheet centres 2 mm up plus their radius
        raw['cloths'] = [sheet(position=(-.08, -.08, r), size=(.16, .16), cells=(32, 32), r=r)]
    else:
        surface = r + .02 + r  # sponge bottom particles 2 mm up, 2 cm tall, plus the radius
        raw['softs'] = [sponge(position=(0., 0., r))]
    raw['bodies'] = [dict(name='box', position=[0., 0., surface + .02 + .03], half_extents=[.02, .02, .02], density=500.)]
    e = build(raw, f'scope-vbd-box-{deformable}')
    try:
        hulls = finger_hulls(e.model, ('box',))
        p0, b0 = e.state_0.particle_q.numpy().copy(), e.state_0.body_q.numpy().copy()
        volumes = tet_volumes(e, p0) if deformable == 'soft' else None
        q, body, inside, finite = run(e, steps, hulls)
        bottom = body[:, 0, 2] - .02
        under = (np.abs(q[-1][:, 0] - body[-1, 0, 0]) < .015) & (np.abs(q[-1][:, 1] - body[-1, 0, 1]) < .015)
        speed = float(np.linalg.norm(e.state_0.body_qd.numpy()[0]))
        values = dict(deformable=deformable, finite=finite, hull_shapes=len(hulls), vertices_inside_max=int(inside),
                      surface_mm=round(1e3 * surface, 3), box_bottom_min_mm=round(1e3 * float(bottom.min()), 3),
                      box_bottom_end_mm=round(1e3 * float(bottom[-1]), 3),
                      box_drift_xy_mm=round(1e3 * float(np.linalg.norm(body[-1, 0, :2] - b0[0, :2])), 3),
                      box_tilt_deg=round(float(np.degrees(rotation(body[-1, 0, 3:7]).magnitude())), 3),
                      box_speed_end=round(speed, 4), under_count=int(under.sum()),
                      under_height_mm=round(1e3 * float(q[-1][under, 2].min()), 3))
        if volumes is not None:
            v = tet_volumes(e, q[-1])
            values.update(volume_change=round(float(abs(v.sum() / volumes.sum() - 1)), 4),
                          min_tet_ratio=round(float((v / volumes).min()), 4))
        e.reset()
        values['reset_error'] = float(max(np.abs(e.state_0.particle_q.numpy() - p0).max(),
                                          np.abs(e.state_0.body_q.numpy() - b0).max()))
        return report('VBD_BOX', values)
    finally:
        e.close()


@cuda_lane
class VBDFreeBox(unittest.TestCase):
    """Solver vbd simulates free boxes with its cloths and tet volumes, two-way (SolverInfo VBD entity 'bodies')."""

    def check(self, r):
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['hull_shapes'], 1, r)
        self.assertEqual(r['vertices_inside_max'], 0, r)
        self.assertGreater(r['under_count'], 0, r)
        self.assertLess(r['box_speed_end'], .01, r)  # 0.0
        self.assertLess(r['box_tilt_deg'], 1., r)  # 0.0
        self.assertEqual(r['reset_error'], 0., r)

    def test_box_rests_on_sheet(self):
        r = vbd_box('cloth')
        self.check(r)
        # the box bottom rests on the sheet 4 mm up (3.998), never lower (3.997); the 36 particles under it are
        # pressed onto the ground (1.999)
        self.assertTrue(3.5 < r['box_bottom_min_mm'] and r['box_bottom_end_mm'] < 4.5, r)
        self.assertLess(r['under_height_mm'], 2.5, r)

    def test_box_rests_on_sponge(self):
        r = vbd_box('soft')
        self.check(r)
        # on the sponge top (24 mm), pressing it 1.3 mm (22.73); the dip on landing reaches 21.32
        self.assertTrue(20. < r['box_bottom_min_mm'] and r['box_bottom_end_mm'] < r['surface_mm'] + .5, r)
        self.assertLess(r['volume_change'], .04, r)  # 0.019: compressed under the 32 g box (Poisson 0.25)
        self.assertGreater(r['min_tet_ratio'], .9, r)  # 0.943


# ==== section: vbd_rods
# ---------------------------------------------------------------- native vbd: particles on an anchored rod

def capsules(model):
    """(body, local transform, radius, half height) of every capsule on a body (rod segments; axis = local z)."""
    import newton
    kinds, bodies = model.shape_type.numpy(), model.shape_body.numpy()
    local, scale = model.shape_transform.numpy(), model.shape_scale.numpy()
    return [(int(bodies[i]), local[i], float(scale[i][0]), float(scale[i][1])) for i in range(model.shape_count)
            if int(kinds[i]) == int(newton.GeoType.CAPSULE) and bodies[i] >= 0]


def capsule_depth(points, body_q, shapes):
    """Deepest particle centre inside a capsule [m] (negative: the closest one's clearance) and the count inside."""
    worst, inside = -np.inf, np.zeros(len(points), bool)
    for b, local, radius, half in shapes:
        turn = rotation(body_q[b][3:7])
        centre = body_q[b][:3] + turn.apply(local[:3])
        axis = (turn * rotation(local[3:7])).apply([0., 0., 1.])
        t = np.clip((points - centre) @ axis, -half, half)
        d = np.linalg.norm(points - (centre + t[:, None] * axis), axis=1)
        worst = max(worst, float((radius - d).max()))
        inside |= d < radius
    return worst, int(inside.sum())


def vbd_rod(deformable='cloth', steps=100, offset=0., cells=4):
    """examples/soft-goods/deformables/span (a rod anchored at both ends, 30 cm up) with a 12 cm sheet ('cloth') or a 6 x 6 x 2 cm
    sponge ('soft', `cells` along x and y) dropped 3 cm onto its middle, `offset` off the rod's line in y (solver vbd):
    no particle centre may enter a capsule, the anchors hold, the rod sags under the load, both come back on reset.
    '': the rod alone. 'soft' is refused (KG-CLOTH-013, probe rod_tet)."""
    rod = dict(name='span', start=[-.2, 0., .3], direction=[1., 0., 0.], length=.4, segments=8, radius=.008,
               density=350., stretch_ke=2e5, stretch_kd=1., bend_ke=.04, bend_kd=.06, contact_ke=1e4, contact_kd=.1,
               friction=2., contact_gap=.01, anchors=['start', 'end'])
    raw = dict(schema_version=1, bodies=[], solver='vbd', control_hz=50., substeps=8, solver_iterations=10,
               contact_gap=.002, soft_contact=dict(ke=1e4, kd=100., friction=.5), rods=[rod])
    if deformable == 'cloth':
        raw['cloths'] = [sheet(position=(-.06, -.06, .3 + .03), r=.002)]
    elif deformable == 'soft':
        raw['softs'] = [sponge(position=(0., float(offset), .3 + .03), cells=(int(cells), int(cells), max(2, int(cells) // 2)))]
    e = build(raw, f'scope-vbd-rod-{deformable or "alone"}')
    try:
        p0 = e.state_0.particle_q.numpy().copy() if deformable else None
        b0 = e.state_0.body_q.numpy().copy()
        shapes = capsules(e.model)
        q, body, _, finite = run(e, steps)
        values = dict(deformable=deformable, finite=finite, capsules=len(shapes),
                      rod_sag_mm=round(1e3 * float(b0[:, 2].min() - body[-1, :, 2].min()), 3),
                      rod_sag_peak_mm=round(1e3 * float(b0[:, 2].min() - body[:, :, 2].min()), 3),
                      anchor_motion_mm=round(1e3 * float(max(np.linalg.norm(body[:, 0, :3] - b0[0, :3], axis=1).max(),
                                                             np.linalg.norm(body[:, -1, :3] - b0[-1, :3], axis=1).max())), 4))
        if deformable:
            depths = [capsule_depth(qq, bb, shapes) for qq, bb in zip(q, body)]
            values.update(max_depth_into_rod_mm=round(1e3 * max(d for d, _ in depths), 3),
                          vertices_inside_max=max(n for _, n in depths),
                          lowest_mm=round(1e3 * float(q[-1][:, 2].min()), 2), top_mm=round(1e3 * float(q[-1][:, 2].max()), 2),
                          rod_lowest_mm=round(1e3 * float(body[-1, :, 2].min()), 2),
                          centre_end=[round(float(x), 4) for x in q[-1].mean(0)])
        e.reset()
        values['reset_error'] = float(max(np.abs(e.state_0.particle_q.numpy() - p0).max() if deformable else 0.,
                                          np.abs(e.state_0.body_q.numpy() - b0).max()))
        return report('VBD_ROD', values)
    finally:
        e.close()


@cuda_lane
class VBDRodParticles(unittest.TestCase):
    """Solver vbd simulates rods together with cloths (SolverInfo VBD entity 'rods'; with softs refused, see
    rod_tet)."""

    def test_sheet_hangs_over_rod(self):
        r = vbd_rod('cloth')
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['capsules'], 8, r)
        self.assertEqual(r['vertices_inside_max'], 0, r)
        self.assertLess(r['max_depth_into_rod_mm'], 0., r)  # -1.64 to -1.86: clear by about one radius
        self.assertLess(r['anchor_motion_mm'], 3., r)  # 1.73-1.83 (rod alone 0.24): the anchors hold
        self.assertEqual(r['reset_error'], 0., r)
        self.assertGreater(r['lowest_mm'], 200., r)  # 266.0: held up by the rod, 30 cm above the ground
        self.assertGreater(r['rod_sag_mm'], 15., r)  # 22.1 against 11.0 alone: the sheet's weight loads the rod


# ==== section: fba_objects
# ---------------------------------------------------------------- FBA one_way: passive object packs; two substeps

FBA = dict(contact_stiffness=1000., rayleigh_alpha=4., memory_budget_bytes=1 << 30)


def fba_scene(rigid, deformable, substeps=4):
    """A rigid ('wedge': the 8 x 6 x 4 cm ex_s1 mesh-wedge object pack, 'block': an 8 x 6 x 4 cm free box) on a table
    and a 16 cm sheet (r = 3 mm) or a 6 x 5 x 2 cm sponge (r = 3 mm) dropped 2 cm onto it, MuJoCo + FBA one_way.
    deformable '' leaves the rigid-only scene."""
    raw = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=60, substeps=substeps, solver_iterations=50,
               ground_height=-1, contact_gap=.001, soft_contact=dict(ke=1000., kd=10., friction=.5),
               statics=[table()], fba=dict(FBA), fba_coupling=dict(direction='one_way'))
    if rigid == 'block':
        raw['bodies'] = [dict(name='block', position=[0., 0., TOP + .02], half_extents=[.04, .03, .02], density=500.)]
    if deformable == 'cloth':
        raw['cloths'] = [sheet(position=(-.08, -.08, TOP + .06), size=(.16, .16), cells=(16, 16), r=.003)]
    elif deformable == 'soft':
        raw['softs'] = [dict(sponge(position=(0., 0., TOP + .06), size=(.06, .05, .02), r=.003), stiffness_damping=0.)]
    else:
        del raw['fba'], raw['fba_coupling']
    return raw


def fba_one_way(rigid='wedge', deformable='cloth', substeps=4, steps=90):
    """fba_scene against its rigid-only run: particles inside the rigid, rigid deviation, where the deformable rests."""
    from ars.world.physics.probes.cloth.intersection import finger_hulls
    out = {}
    for tag in (deformable, ''):
        context = RunContext.create(task_id=f'scope-fba-{rigid}-{tag}', candidate_commit='0' * 40)
        raw = fba_scene(rigid, tag, substeps)
        if rigid == 'wedge':
            fx, packs = fixtures(context.temporary)
            # The wedge body sits 5 cm above the instance origin and is 4 cm tall: z = TOP - 3 cm puts it on the table.
            raw['objects'] = [fx.instance(packs, 'mesh-wedge', 'wedge', position=(0., 0., TOP - .03 + .0005))]
        e = build(raw, f'scope-fba-{rigid}-{tag}-{substeps}')
        try:
            hulls = finger_hulls(e.model, (rigid,))
            p0 = e.state_0.particle_q.numpy().copy() if tag else None
            q, body, inside, finite = run(e, steps, hulls)
            out[tag] = dict(q=q, body=body, inside=inside, finite=finite, hulls=len(hulls))
            if tag:
                out[tag]['volumes'] = (tet_volumes(e, p0), tet_volumes(e, q[-1])) if tag == 'soft' else None
                e.reset()
                out[tag]['reset_error'] = float(np.abs(e.state_0.particle_q.numpy() - p0).max())
        finally:
            e.close()
    d, end = out[deformable], out[deformable]['q'][-1]
    values = dict(rigid=rigid, deformable=deformable, substeps=substeps, finite=d['finite'], hull_shapes=d['hulls'],
                  vertices_inside_max=int(d['inside']),
                  body_vs_rigid_only_mm=round(1e3 * float(np.abs(d['body'][..., :3] - out['']['body'][..., :3]).max()), 4),
                  top_mm=round(1e3 * float(end[:, 2].max() - TOP), 2), lowest_mm=round(1e3 * float(end[:, 2].min() - TOP), 2),
                  reset_error=d['reset_error'], end=end.tolist())
    if d['volumes'] is not None:
        v0, v = d['volumes']
        values.update(volume_change=round(float(abs(v.sum() / v0.sum() - 1)), 4), min_tet_ratio=round(float((v / v0).min()), 4))
    report('FBA_ONE_WAY', {k: v for k, v in values.items() if k != 'end'})
    return values


@cuda_lane
class FBAOneWayPassivePacks(unittest.TestCase):
    """MuJoCo object packs drive FBA particles one way (SolverInfo MUJOCO rules 'object_cloths', 'object_softs')."""

    def check(self, r, rests_on):
        self.assertTrue(r['finite'], r)
        self.assertEqual(r['hull_shapes'], 1, r)
        self.assertEqual(r['vertices_inside_max'], 0, r)
        self.assertLess(r['body_vs_rigid_only_mm'], 1e-3, r)  # 0.0: one way, the object never feels the particles
        self.assertGreater(r['top_mm'], rests_on, r)
        self.assertEqual(r['reset_error'], 0., r)

    def test_sheet_drapes_over_object(self):
        r = fba_one_way('wedge', 'cloth')
        self.check(r, 40.)  # top 44.7-46.4 over the 4 cm wedge
        self.assertLess(r['lowest_mm'], 3. + .5, r)  # 3.0: its edges reach the table (r = 3 mm)

    def test_sponge_lands_on_object(self):
        r = fba_one_way('wedge', 'soft')
        self.check(r, 60.)  # top 63.0: the 2 cm sponge on the 4 cm wedge
        self.assertGreater(r['lowest_mm'], 40. + 3. - .5, r)  # 42.7: on the wedge's top face (r = 3 mm)
        self.assertLess(r['volume_change'], .01, r)  # 0.0009


# ==== section: fba_substeps
@cuda_lane
class FBAOneWayTwoSubsteps(unittest.TestCase):
    """FBA one_way runs at two substeps: the delayed exchange whose stability needs four applies no reaction one way
    (SolverInfo FBA rule 'coupling_substeps')."""

    def test_two_substeps_match_four(self):
        for deformable in ('soft', 'cloth'):
            with self.subTest(deformable):
                two, four = (fba_one_way('block', deformable, substeps) for substeps in (2, 4))
                for r in (two, four):
                    self.assertTrue(r['finite'], r)
                    self.assertEqual(r['vertices_inside_max'], 0, r)
                    self.assertLess(r['body_vs_rigid_only_mm'], 1e-3, r)  # 0.0 at both
                    self.assertEqual(r['reset_error'], 0., r)
                # sponge top 62.95 / 62.98 mm, sheet top 44.19 / 44.20 mm; sheet particles 0.36 mm apart on average
                self.assertLess(abs(two['top_mm'] - four['top_mm']), 1., (two, four))
                self.assertLess(abs(two['lowest_mm'] - four['lowest_mm']), 1., (two, four))
                gap = np.linalg.norm(np.asarray(two['end']) - np.asarray(four['end']), axis=1)
                self.assertLess(float(gap.mean()), 2e-3, (gap.mean(), gap.max()))


# ==== section: host_cylinder
# ---------------------------------------------------------------- Host: static cylinder mirror

def host_static(kind='cylinder', offset=0., steps=100):
    """The examples/soft-goods/deformables/host/tet.json sponge (12 x 8 x 4 cm, 2 x 2 x 2 cells) falls 5 cm onto a static
    obstacle (STATICS: translated, rotated; the cylinder lies along y) under Host. offset shifts the drop along x: it
    must slide off to that side (the contact normal). Depth into the obstacle and where the sponge rests."""
    shape = STATICS[kind]
    raw = dict(schema_version=1, solver='mujoco', control_hz=50., substeps=8, solver_iterations=10, contact_gap=.002,
               soft_contact=dict(ke=1e4, kd=100., friction=.4),
               bodies=[dict(name='plate', position=[.4, .4, .02], half_extents=[.045, .045, .008], density=80.)],
               softs=[sponge(position=(.01 + float(offset), 0., .15), size=(.12, .08, .04), cells=(2, 2, 2))],
               statics=[shape], host=dict(substeps=4, feedback='auto', threads=1))
    e = build(raw, f'scope-host-{kind}')
    try:
        q, _, _, finite = run(e, steps)
        p = q[-1]
        return report('HOST_STATIC', dict(
            kind=kind, offset=float(offset), finite=finite,
            max_depth_mm=round(1e3 * max(float(-static_sdf(shape, x).min()) for x in q), 3),
            lowest_mm=round(1e3 * float(p[:, 2].min()), 2), centre_end=[round(float(x), 4) for x in p.mean(0)]))
    finally:
        e.close()


@cuda_lane
class HostCylinderMirror(unittest.TestCase):
    """Host mirrors static cylinders (SolverInfo HOST rule 'mirror', removed): the tessellated SDF mirror holds a tet
    sponge like the exact sphere and box mirrors."""

    def test_sponge_rests_on_cylinder(self):
        r = host_static('cylinder')
        self.assertTrue(r['finite'], r)
        # 1.09 mm (penalty contact on a 24-gon, flats 0.43 mm inside the true surface); the exact sphere mirror reads
        # 2.02 mm and the box 0.0 in the same rig
        self.assertLess(r['max_depth_mm'], 1.5, r)
        self.assertTrue(95. < r['lowest_mm'] < 101., r)  # 98.7: on the top line (z = 100 mm) of the lying cylinder
        self.assertLess(np.hypot(r['centre_end'][0] - .01, r['centre_end'][1]), .005, r)  # stays centred on it

    def test_off_centre_drop_slides_off_along_the_normal(self):
        r = host_static('cylinder', .04)
        self.assertTrue(r['finite'], r)
        self.assertLess(r['max_depth_mm'], 1.5, r)  # 0.05
        self.assertGreater(r['centre_end'][0], .1, r)  # 0.147: off the +x side (sphere mirror: 0.159)
        self.assertLess(abs(r['centre_end'][1]), .005, r)  # no sideways drift along the axis


# ==== section: probes
# ---------------------------------------------------------------- probes of scopes that stay refused

PLATE = """<mujoco model="plate">
  <worldbody>
    <body name="plate" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="plate_geom" type="box" size="0.045 0.045 0.008" density="80" friction="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""


def host_feedback(owner='body', feedback='contact_points', gap=.002, steps=60):
    """examples/soft-goods/deformables/host/tet.json with the plate set `gap` above the sponge top (feedback torque_max 0.1, as
    test_host_exchange_checkpoints). owner 'body': the scene body (the qualified case); 'robot': the same plate as an
    imported model robot (refused: HOST rule 'contact_points'). KG-CLOTH-011: the reference itself is not stable."""
    from pathlib import Path
    raw = json.loads((Path(__file__).resolve().parents[2] / 'examples/soft-goods/deformables/host/tet.json').read_text())
    raw['host'].update(feedback=feedback, **({} if feedback in ('off', 'auto') else dict(torque_max=.1)))
    soft, plate = raw['softs'][0], raw['bodies'][0]
    plate['position'][2] = soft['position'][2] + soft['size'][2] + plate['half_extents'][2] + float(gap)
    if owner == 'robot':
        context = RunContext.create(task_id='scope-host-robot', candidate_commit='0' * 40)
        fx, packs = fixtures(context.temporary, plate=PLATE)
        raw['model_robots'], raw['bodies'] = [fx.instance(packs, 'plate', 'plate', position=plate['position'])], []
    e = build(raw, f'scope-host-feedback-{owner}')
    try:
        index = next(i for i, label in enumerate(e.model.body_label) if str(label).endswith('plate'))
        z, top = [], soft['position'][2] + soft['size'][2]
        for _ in range(steps):
            e.step()
            z.append(e.state_0.body_q.numpy()[index].copy())
        z = np.array(z)
        bottom = z[:, 2] - plate['half_extents'][2] - top
        return report('HOST_FEEDBACK', dict(
            owner=owner, feedback=feedback, sink_mm=round(-1e3 * float(bottom.min()), 2),
            rebound_mm=round(1e3 * float(bottom[np.argmin(bottom):].max()), 2),
            thrown_mm=round(1e3 * float(np.linalg.norm(z[:, :2], axis=1).max()), 1), z_mm=np.round(1e3 * z[:, 2], 2).tolist()))
    finally:
        e.close()


def rod_tet(cells=4, offset=0., steps=100):
    """The vbd_rod sponge, refused (KG-CLOTH-013): the rod meets only particle centres, so it passes between them and
    cuts through the sponge. centre_end[1] near 0 with lowest_mm near 2 means the sponge went through the rod onto
    the ground beneath it."""
    return vbd_rod('soft', int(steps), float(offset), int(cells))


def tet_stack(self_contact=1, steps=100):
    """Two sponges (6 x 6 x 2 cm, 4 x 4 x 2 cells, r = 2 mm): the upper one falls 3 cm onto the lower one on the
    ground (solver vbd). Upper particles below the lower sponge's highest particle, and both sponges' volume. With
    self_contact (refused for tet volumes: KG-CLOTH-012) they stack but the contact squeezes them."""
    raw = dict(schema_version=1, bodies=[], solver='vbd', control_hz=50., substeps=8, solver_iterations=10,
               contact_gap=.002, soft_contact=dict(ke=1e4, kd=100., friction=.4),
               softs=[sponge('lower', position=(0., 0., .002)), sponge('upper', position=(.01, .01, .002 + .02 + .03))])
    if int(self_contact):
        raw['self_contact'] = dict(distance=.004, topological_filter=2)
    e = build(raw, 'scope-tet-stack')
    try:
        p0 = e.state_0.particle_q.numpy().copy()
        n, v0 = len(p0) // 2, tet_volumes(e, p0)
        q, _, _, finite = run(e, steps)
        v = tet_volumes(e, q[-1])
        return report('TET_STACK', dict(self_contact=bool(int(self_contact)), finite=finite,
                                        below_max=max(int((x[n:, 2] < x[:n, 2].max()).sum()) for x in q),
                                        upper_lowest_mm=round(1e3 * float(q[-1][n:, 2].min()), 3),
                                        volume_change=round(float(abs(v.sum() / v0.sum() - 1)), 4),
                                        min_tet_ratio=round(float((v / v0).min()), 4)))
    finally:
        e.close()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in globals():
        print(json.dumps(globals()[sys.argv[1]](*(float(a) if a.replace('.', '', 1).isdigit() else a
                                                  for a in sys.argv[2:]))))
    else:
        unittest.main()

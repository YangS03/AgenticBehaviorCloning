"""Physics acceptance: the Franka tabletop scene must stay at rest, keep its objects still near a moving arm and hold
a pressed book stack with stiff contacts (docs/testing/physics-acceptance.md).

One deterministic run per device lane (ARS_TEST_DEVICE, CPU = MuJoCo C, CUDA = MuJoCo-Warp) under the scene's
default solver options, through the generic backend (compile_scene + CommandService), in a fixed sequence:

  rest   settle 1 s with no input, then 2 s more: per free body position/rotation drift, speeds (last 1 s), contact
         penetration of every contact with a free body
  sweep  the TCP target passes 12-22 cm above the tumbler, ring, bowl and cube stack at 0.5 m/s: no robot-object
         contact, nothing on the table may move
  press  gripper closed, TCP target 30 mm below the top of the two-book stack (descent 0.3 m/s), held 3 s (last 1 s
         measured): finger->book, book->book and book->table penetration, hand jitter and creep, press force, the
         stack stays together and on the table
  health over the whole run: no NaN/Inf, no execution fault, no contact or constraint capacity overflow

Thresholds and their measured values, margin rules and rationale live in one table,
tests/fixtures/physics_tabletop/acceptance.json; this module only measures and compares. The desk is the checked-in
collision fixture tests/fixtures/physics_tabletop/desk_collision.json (see build_fixture.py there).
Set ARS_PHYSICS_ACCEPTANCE_OUT=<file> to also write the measured metrics as JSON.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests' / 'fixtures' / 'physics_tabletop'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
LOWER = 0.42          # metres; the scene is moved down like the demo's scene-low.json (editor framing, no physics effect)
SETTLE, REST = 100, 200   # control steps (100 Hz): settle window, then the measured rest window
SPEED_TAIL = 100      # control steps at the end of the rest window used for the speed metrics
TCP_SPEED, TRAVEL_SPEED = 0.3, 0.5  # m/s of the scripted TCP target: press descent, free travel (sweep, transfer)
HOLD, HOLD_TAIL = 300, 100  # control steps the press is held, and its measured tail (the press settles in ~1.5 s)
PRESS_DEPTH = 0.03    # metres the TCP target goes below the top of the upper book
HOP_SPEED = 1e-3      # m/s: upward speed of a resting free body that counts as a hop (the rest.lin_speed_mm_s bound)
LIMITS = json.loads((FIXTURE / 'acceptance.json').read_text(encoding='utf-8'))
CONTACT_ATTRS = ('priority', 'condim', 'friction', 'solref', 'solimp')  # MJCF geom contact attributes the fixture declares


def cuda_available():
    import warp as wp
    wp.init()
    return wp.get_cuda_device_count() > 0


def obj_text(vertices):
    import trimesh
    hull = trimesh.convex.convex_hull(vertices)
    return ''.join('v %.7g %.7g %.7g\n' % tuple(v) for v in hull.vertices) + ''.join(
        'f %d %d %d\n' % tuple(f + 1) for f in hull.faces)


def write_scene(root, bodies=None, robot=True, plain_free=False):
    """Desk MJCF (collision geoms only) as a pinned Git source, its object pack and the ARS scene; returns scene.json.

    bodies: desk body names to keep (default: all except the table's excluded_bodies); robot: add the Franka;
    plain_free: drop the declared contact attributes of free bodies (MuJoCo defaults, condim 3)."""
    spec = json.loads((FIXTURE / 'desk_collision.json').read_text(encoding='utf-8'))
    keep = bodies or [b['name'] for b in spec['bodies'] if b['name'] not in LIMITS['excluded_bodies']]
    spec['bodies'] = [b for b in spec['bodies'] if b['name'] in keep]
    used = {g['mesh'] for b in spec['bodies'] for g in b['geoms'] if g['type'] == 'mesh'}
    spec['meshes'] = {k: v for k, v in spec['meshes'].items() if k in used}
    q = spec['vertex_quantum_m']
    source = root / 'source'
    meshes = source / 'desk' / 'meshes'
    meshes.mkdir(parents=True)
    fmt = lambda values: ' '.join('%.7g' % v for v in values)
    assets, bodies = [], []
    for name, flat in spec['meshes'].items():
        (meshes / f'{name}.obj').write_text(obj_text(np.asarray(flat, float).reshape(-1, 3) * q), encoding='ascii')
        assets.append(f'    <mesh name="{name}" file="meshes/{name}.obj"/>')
    for body in spec['bodies']:
        bodies.append(f'    <body name="{body["name"]}" pos="{fmt(body["pos"])}">')
        if body['free']:
            bodies.append(f'      <freejoint name="{body["name"]}_root"/>')
        for g in body['geoms']:
            shape = f'type="mesh" mesh="{g["mesh"]}"' if g['type'] == 'mesh' else f'type="{g["type"]}" size="{fmt(g["size"])}"'
            extra = f' density="{body["density"]}"' if body['free'] else ''
            extra += ''.join(f' {k}="{g[k]}"' for k in CONTACT_ATTRS if k in g and not (plain_free and body['free']))
            bodies.append(f'      <geom name="{g["name"]}" {shape} pos="{fmt(g["pos"])}" group="3"{extra}/>')
        bodies.append('    </body>')
    xml = '\n'.join(['<mujoco model="renderer_desk">', '  <compiler angle="radian" meshdir="."/>', '  <asset>', *assets,
                     '  </asset>', '  <worldbody>', *bodies, '  </worldbody>', '</mujoco>', ''])
    (source / 'desk' / 'desk.xml').write_text(xml, encoding='utf-8')
    from ars.base.contracts.scene.repo import git_command
    git = git_command(source)
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-test', '-c', 'user.email=test@invalid', 'commit', '-q', '-m', 'physics tabletop']):
        subprocess.run([*git, *args], check=True, capture_output=True)
    pack = root / 'pack'
    pack.mkdir()
    (pack / 'semantics.json').write_text('{}\n', encoding='utf-8')
    manifest = dict(schema_version=2, id='renderer-desk', source='physics-acceptance-test', entry='desk/desk.xml',
                    semantics='semantics.json', semantics_sha256=hashlib.sha256((pack / 'semantics.json').read_bytes()).hexdigest())
    (pack / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    top = spec['table_top'] - LOWER
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                 ground_height=-LOWER, contact_gap=0,
                 robots=[] if not robot else [dict(name='arm', pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'),
                              source_root=str(ROOT / 'third_party/mujoco_menagerie'), position=[0., 0.42, top],
                              quaternion=[0., 0., -0.70710678, 0.70710678],
                              # The scripted TCP speeds (0.3 / 0.5 m/s) and the 3 s press assume the Panda's full
                              # datasheet joint and gripper speed (control stack; the default 0.2 lags the script).
                              speed_fraction=1.)],
                 objects=[dict(name='desk', pack=str(pack / 'manifest.json'),
                               pack_sha256=hashlib.sha256((pack / 'manifest.json').read_bytes()).hexdigest(),
                               source_root=str(source), position=[0., 0., -LOWER], quaternion=[0., 0., 0., 1.])])
    path = root / 'scene.json'
    path.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    return path


class Tabletop:
    """The compiled scene plus MuJoCo-level probes (contacts, velocities, overflow) on either backend."""

    def __init__(self, device):
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.app.runtime.session.commands import CommandService
        from ars.world.scene.compiler import compile_scene
        import mujoco
        self.mujoco = mujoco
        ctx = RunContext.create(task_id='physics-tabletop', candidate_commit='0' * 40)
        config = load_project(write_scene(ctx.temporary))[0]
        t = time.perf_counter()
        self.e = compile_scene(config, device=device, use_cuda_graph=False, cache=ctx.cache)
        self.compile_s = time.perf_counter() - t
        self.svc = CommandService(self.e, RunContext.create(task_id='physics-tabletop-svc', candidate_commit='0' * 40))
        self.seq = 0
        self.health_rows = []
        s = self.e.solver
        self.m = m = s.mj_model
        self.cuda = not s.use_mujoco_cpu
        self.md = mujoco.MjData(m) if self.cuda else None
        name = lambda kind, i: mujoco.mj_id2name(m, kind, i) or ''
        self.body_names = [name(mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        self.free = {}  # short name -> (body id, qpos adr, dof adr)
        for i, n in enumerate(self.body_names):
            if 'worldbody_' in n and m.body_jntnum[i] and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE:
                j = m.body_jntadr[i]
                self.free[n.split('worldbody_')[-1]] = (i, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
        self.robot = {i for i, n in enumerate(self.body_names) if n.startswith('arm_')}
        self.hand = [i for i, n in enumerate(self.body_names) if n.startswith('arm_') and n.endswith('_hand')][0]
        geoms = [name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
        self.top_geom = [g for g, n in enumerate(geoms) if 'walnut_tabletop_collision' in n][0]
        self.desc = self.descriptor()
        self.overflow = dict(events=0, nacon_max=0, nefc_max=0)

    def descriptor(self):
        from ars.world.robots.tcp import descriptors
        return descriptors(self.e)[0]

    def call(self, name, payload):
        self.seq += 1
        r = self.svc.execute(dict(schema='ars.command.v1', request_id=f'r{self.seq}', generation=self.e.generation, name=name, payload=payload))
        if r['status'] != 'APPLIED':
            raise AssertionError(f'{name}: {r}')
        return r.get('data')

    def data(self):
        if self.cuda:
            import mujoco_warp
            mujoco_warp.get_data_into(self.md, self.m, self.e.solver.mjw_data)
            d = self.e.solver.mjw_data
            nacon, nefc = int(d.nacon.numpy()[0]), int(d.nefc.numpy().max())
            self.overflow['nacon_max'] = max(self.overflow['nacon_max'], nacon)
            self.overflow['nefc_max'] = max(self.overflow['nefc_max'], nefc)
            self.overflow['naconmax'], self.overflow['njmax'] = int(d.naconmax), int(d.njmax)
            self.overflow['events'] += int(nacon > int(d.naconmax) or nefc > int(d.njmax))
            return self.md
        md = self.e.solver.mj_data
        W = self.mujoco.mjtWarning
        self.overflow['nacon_max'] = max(self.overflow['nacon_max'], int(md.ncon))
        self.overflow['nefc_max'] = max(self.overflow['nefc_max'], int(md.nefc))
        self.overflow['events'] = sum(int(md.warning[w].number) for w in (W.mjWARN_CONTACTFULL, W.mjWARN_CNSTRFULL))
        return md

    def step(self, n=1):
        self.e.step(n)
        self.health_rows.append(self.e.health_signals())
        if self.e.fault is not None:
            raise AssertionError(f'execution fault: {self.e.fault}')

    def snapshot(self):
        d = self.data()
        return dict(xpos=d.xpos.copy(), xquat=d.xquat.copy(), qvel=d.qvel.copy(),
                    finite=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()))

    def contacts(self, d):
        """[(body1, body2, dist, geom1, geom2)] of the active contacts."""
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            out.append((int(self.m.geom_bodyid[g1]), int(self.m.geom_bodyid[g2]), float(c.dist), g1, g2, i))
        return out

    def tcp(self):
        from ars.world.robots.tcp import pose
        return np.asarray(pose(self.e, self.desc), float)

    def drive(self, waypoints, quaternion):
        """Move the TCP target along straight segments [(end point, speed m/s)] through the command service, then end the drag."""
        pts = [self.tcp()[:3]]
        for w, speed in waypoints:
            p0 = pts[-1]
            n = max(2, int(math.ceil(np.linalg.norm(w - p0) / (speed / 30))) + 1)
            pts += [(1 - t) * p0 + t * np.asarray(w, float) for t in np.linspace(0, 1, n)[1:]]
        self.seq += 1
        tx = f'drive-{self.seq}'
        target = lambda p: dict(instance=self.desc['instance'], position=[float(v) for v in p], quaternion=[float(v) for v in quaternion])
        self.call('interaction_begin', dict(transaction_id=tx, action=dict(name='tcp_target', payload=target(pts[1]))))
        steps = 0
        for i, p in enumerate(pts[1:]):
            self.call('interaction_update', dict(transaction_id=tx, sequence=i, action=dict(name='tcp_target', payload=target(p))))
            n = 3 if i % 3 else 4  # 10 target points per 0.1 s of motion
            self.call('step', dict(count=n))
            steps += n
            yield steps
        self.call('interaction_end', dict(transaction_id=tx))


class Hops:
    """Bounce events of the free bodies, checked every control step. An event is a body that has touched something and
    then has no contact at all (it left its support), or, when speed is checked, a body moving upward faster than
    HOP_SPEED (a hop seen while still in contact, e.g. between two samples of a bounce cycle)."""

    def __init__(self, s):
        self.s, self.touched, self.events, self.bodies = s, set(), 0, set()

    def check(self, speed):
        s = self.s
        d = s.data()
        touching = {b for c in s.contacts(d) for b in c[:2]}
        for name, (i, _, dof) in s.free.items():
            if i in touching:
                self.touched.add(i)
            if (i in self.touched and i not in touching) or (speed and float(d.qvel[dof + 2]) > HOP_SPEED):
                self.events += 1
                self.bodies.add(name)

    def steps(self, n, speed):
        for _ in range(n):
            self.s.step(1)
            self.check(speed)


def run(device):
    """The fixed rest -> sweep -> press sequence; returns the metrics dict (units in the key names)."""
    t0 = time.perf_counter()
    s = Tabletop(device)
    mj = s.mujoco
    m, free = s.m, s.free
    metrics = dict(device=device, compile_s=round(s.compile_s, 2), free_bodies=sorted(free))
    finite = True

    def drift(a, b):
        lin = max(float(np.linalg.norm(b['xpos'][i] - a['xpos'][i])) for i, _, _ in free.values()) * 1e3
        rot = max(math.degrees(2 * math.acos(min(1., abs(float(np.dot(a['xquat'][i], b['xquat'][i]))))))
                  for i, _, _ in free.values())
        return lin, rot

    def worst_body(a, b):
        return max(free, key=lambda k: float(np.linalg.norm(b['xpos'][free[k][0]] - a['xpos'][free[k][0]])))

    # ---- rest: no input at all
    phase = time.perf_counter()
    hops = Hops(s)
    hops.steps(SETTLE, speed=False)  # bodies land during the settle window: only contact loss after the first touch counts
    settle_hops, settle_bodies = hops.events, sorted(hops.bodies)
    start = s.snapshot()
    pen, pair, lin_v, ang_v, lin_d, rot_d = 0., '', 0., 0., 0., 0.
    speed_body = ''  # the body with the largest linear speed in the speed window (diagnostic)
    free_ids = {i for i, _, _ in free.values()}
    for k in range(0, REST, 10):
        hops.steps(10, speed=True)
        snap = s.snapshot()
        finite &= snap['finite']
        a, b = drift(start, snap)
        lin_d, rot_d = max(lin_d, a), max(rot_d, b)
        if k + 10 > REST - SPEED_TAIL:
            for body, (_, _, dof) in free.items():
                v = float(np.linalg.norm(snap['qvel'][dof:dof + 3]))
                if v > lin_v:
                    lin_v, speed_body = v, body
                ang_v = max(ang_v, float(np.linalg.norm(snap['qvel'][dof + 3:dof + 6])))
        for b1, b2, dist, g1, g2, _ in s.contacts(s.md if s.cuda else s.e.solver.mj_data):
            if (b1 in free_ids or b2 in free_ids) and -dist > pen:
                pen, pair = -dist, f'{s.body_names[b1]}|{s.body_names[b2]}'
    end = snap
    metrics['rest'] = dict(drift_mm=lin_d, rot_drift_deg=rot_d, lin_speed_mm_s=lin_v * 1e3, ang_speed_deg_s=math.degrees(ang_v),
                           penetration_mm=pen * 1e3, penetration_pair=pair, worst_body=worst_body(start, end),
                           speed_body=speed_body, bounce_events=hops.events, bounce_bodies=sorted(hops.bodies),
                           settle_bounce_events=settle_hops, settle_bounce_bodies=settle_bodies)

    metrics['rest']['wall_s'] = time.perf_counter() - phase
    # ---- sweep: TCP target passes above the objects near the arm, no scripted contact
    phase = time.perf_counter()
    home = s.tcp()
    top = m.geom_size[s.top_geom][2] + s.data().geom_xpos[s.top_geom][2]
    xy = lambda n: s.data().xpos[free[n][0]][:2].copy()
    path = [(np.r_[xy('glass_tumbler'), top + 0.22], TRAVEL_SPEED), (np.r_[xy('copper_ring'), top + 0.12], TRAVEL_SPEED),
            (np.r_[xy('glass_bowl'), top + 0.15], TRAVEL_SPEED), (np.r_[xy('red_cube'), top + 0.21], TRAVEL_SPEED)]
    before = s.snapshot()
    robot_object = 0
    hops = Hops(s)
    hops.touched = set(i for i, _, _ in free.values())  # everything rests before the sweep
    for i, _ in enumerate(s.drive(path, home[3:])):
        hops.check(speed=True)
        if i % 3:
            continue
        d = s.data()
        finite &= bool(np.isfinite(d.qpos).all())
        robot_object += sum(1 for b1, b2, *_ in s.contacts(d) if {b1, b2} & s.robot and {b1, b2} & free_ids)
    hops.steps(30, speed=True)
    after = s.snapshot()
    finite &= after['finite']
    lin, rot = drift(before, after)
    metrics['sweep'] = dict(object_drift_mm=lin, object_rot_drift_deg=rot, robot_object_contacts=robot_object,
                            worst_body=worst_body(before, after), bounce_events=hops.events, bounce_bodies=sorted(hops.bodies))

    metrics['sweep']['wall_s'] = time.perf_counter() - phase
    # ---- press: gripper closed, TCP target PRESS_DEPTH below the top of the upper book, held
    grip = s.desc['channels']['gripper']['actuators'][0]
    s.call('actuators', dict(instance=s.desc['instance'], values={grip: 0.}))
    d = s.data()
    B, SB = free['book'][0], free['second_book'][0]
    geom_of = lambda b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]][0]
    h_b, h_sb = m.geom_size[geom_of(B)][2], m.geom_size[geom_of(SB)][2]
    sb0, b0 = d.xpos[SB].copy(), d.xpos[B].copy()
    sb_top = sb0[2] + h_sb
    phase = time.perf_counter()
    for _ in s.drive([(np.r_[sb0[:2], sb_top + 0.08], TRAVEL_SPEED), (np.r_[sb0[:2], sb_top - PRESS_DEPTH], TCP_SPEED)], home[3:]):
        pass
    hand, fb, bb, bt, force = [], 0., 0., 0., 0.
    f6 = np.zeros(6)
    for k in range(HOLD):
        s.step(1)
        if k < HOLD - HOLD_TAIL or k % 2:
            continue
        d = s.data()
        finite &= bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        hand.append(d.xpos[s.hand].copy())
        f = 0.
        for b1, b2, dist, g1, g2, i in s.contacts(d):
            pair = {b1, b2}
            if pair & s.robot and pair & {B, SB}:
                fb = max(fb, -dist)
                mj.mj_contactForce(m, d, i, f6)
                f += f6[0]
            elif pair == {B, SB}:
                bb = max(bb, -dist)
            elif pair & {B, SB} and s.top_geom in (g1, g2):
                bt = max(bt, -dist)
        force = max(force, f)
    # Jitter: per-axis scatter about a straight-line fit over the tail (oscillation); creep: that line's speed.
    hand = np.asarray(hand)
    tail_t = np.arange(len(hand)) * 0.02  # seconds: every 2nd control step at 100 Hz
    fit = np.polyfit(tail_t, hand, 1)
    jitter = float((hand - (np.outer(tail_t, fit[0]) + fit[1])).std(axis=0).max())
    d = s.data()
    metrics['press'] = dict(
        finger_book_penetration_mm=fb * 1e3, book_book_penetration_mm=bb * 1e3, book_table_penetration_mm=bt * 1e3,
        hand_jitter_um=jitter * 1e6, hand_creep_mm_s=float(np.linalg.norm(fit[0])) * 1e3, press_force_n=force,
        book_lift_mm=abs(float(d.xpos[B][2] - h_b - top)) * 1e3,
        second_book_on_book_mm=abs(float(d.xpos[SB][2] - h_sb - (d.xpos[B][2] + h_b))) * 1e3,
        book_slide_mm=float(max(np.linalg.norm(d.xpos[B][:2] - b0[:2]), np.linalg.norm(d.xpos[SB][:2] - sb0[:2]))) * 1e3,
        tcp_z_above_target_mm=float(s.tcp()[2] - (sb_top - PRESS_DEPTH)) * 1e3, wall_s=time.perf_counter() - phase)
    metrics['health'] = dict(finite=finite, overflow_events=s.overflow['events'], fault=s.e.fault,
                             **{k: v for k, v in s.overflow.items() if k != 'events'})
    from ars.base.sim.health import grade, Thresholds
    metrics['health']['grade'] = grade(s.health_rows, 1, Thresholds(settle_s=1.0))
    s.e.close()
    metrics['wall_s'] = round(time.perf_counter() - t0, 2)
    return metrics


def check(metrics, lane):
    """[(scenario.metric, measured, bound, kind)] for every bound violated in this lane."""
    failures = []
    for row in LIMITS['metrics']:
        value = metrics[row['scenario']][row['metric']]
        bound = row['threshold']
        if isinstance(bound, dict):
            bound = bound[lane]
        bad = value > bound if row['kind'] == 'max' else value < bound
        if bad:
            failures.append((f"{row['scenario']}.{row['metric']}", value, bound, row['kind'], row['unit']))
    return failures


@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class TabletopAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run(DEVICE)
        cls.lane = 'cpu' if DEVICE == 'cpu' else 'cuda'
        line = json.dumps(cls.metrics, default=float, sort_keys=True)
        print('ARS_PHYSICS_ACCEPTANCE ' + line, file=sys.stderr, flush=True)
        if os.environ.get('ARS_PHYSICS_ACCEPTANCE_OUT'):
            Path(os.environ['ARS_PHYSICS_ACCEPTANCE_OUT']).write_text(line + '\n', encoding='utf-8')

    def assert_scenario(self, scenario):
        failures = [f for f in check(self.metrics, self.lane) if f[0].startswith(scenario + '.')]
        self.assertEqual(failures, [], '\n'.join(f'{n} = {v:.4g} {u}, {k} {b:.4g}' for n, v, b, k, u in failures))

    def test_health(self):
        h = self.metrics['health']
        self.assertEqual(h['grade']['severity'], 'OK', h['grade'])
        self.assertTrue(h['finite'], 'NaN/Inf in qpos/qvel')
        self.assertIsNone(h['fault'])
        self.assertEqual(h['overflow_events'], 0, f'contact/constraint capacity overflow: {h}')

    def test_rest(self):
        self.assert_scenario('rest')

    def test_sweep(self):
        self.assert_scenario('sweep')

    def test_press(self):
        self.assert_scenario('press')


class Regressions(unittest.TestCase):
    """Fixed physics bugs of this scene, each with its bound in LIMITS['regressions']. An open bug gets a test here
    under @unittest.expectedFailure (its bodies in LIMITS['excluded_bodies'], its bound in LIMITS['known_issues'])
    until it is fixed."""

    @unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
    def test_sphere_rests_on_mesh_tray(self):
        # The gold ball alone on the tray's flat 312-vertex convex floor. Newton's MJCF importer used to cap every
        # mesh hull at 64 vertices (MJCF's default is unlimited); the decimated hull had an 11 deg facet across the
        # floor, the contact normal tilted 1.4 deg and the ball rolled off at 122 mm/s with no input. The ball keeps
        # MuJoCo's default contact here (no rolling friction), so this checks the hull geometry alone.
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        ctx = RunContext.create(task_id='physics-tabletop-sphere', candidate_commit='0' * 40)
        config = load_project(write_scene(ctx.temporary, bodies=['table', 'tray', 'gold_ball'], robot=False, plain_free=True))[0]
        e = compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e.close)
        ball = [i for i, n in enumerate(e.model.body_label) if n.endswith('/gold_ball')][0]
        where = []
        for n in (SETTLE, 10):  # mean speed over the 0.1 s after the settle window
            e.step(n)
            with e.read_state() as state:
                where.append(state.body_q.numpy()[ball][:3].copy())
        speed = float(np.linalg.norm(where[1] - where[0])) / 0.1
        print(f'ARS_PHYSICS_ACCEPTANCE_REGRESSION sphere_on_mesh_tray device={e.model.device} ball_speed_mm_s={speed * 1e3:.3f}',
              file=sys.stderr, flush=True)
        self.assertLess(speed * 1e3, LIMITS['regressions']['sphere_on_mesh_tray']['max_speed_mm_s'])

    @unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
    def test_declared_ball_contact_reaches_mujoco(self):
        # The balls' declared MJCF contact (condim 6, slide/torsion/roll friction, priority, solimp) must reach the
        # compiled MuJoCo model on both backends and govern their contacts with the tray; without it they creep.
        import mujoco
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        spec = json.loads((FIXTURE / 'desk_collision.json').read_text(encoding='utf-8'))
        declared = {g['name']: g for b in spec['bodies'] if b['name'] in ('chrome_ball', 'gold_ball') for g in b['geoms']}
        ctx = RunContext.create(task_id='physics-tabletop-ball-contact', candidate_commit='0' * 40)
        config = load_project(write_scene(ctx.temporary, bodies=['table', 'tray', 'chrome_ball', 'gold_ball'], robot=False))[0]
        e = compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e.close)
        s = e.solver
        m = s.mj_model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(m.ngeom)]
        ids = {n: [g for g, full in enumerate(names) if n in full.split('/')[-1]][0] for n in declared}
        arrays = [(m.geom_condim, m.geom_friction, m.geom_priority, m.geom_solimp)]
        if not s.use_mujoco_cpu:
            w = s.mjw_model
            arrays.append((w.geom_condim.numpy(), w.geom_friction.numpy().reshape(-1, m.ngeom, 3)[0], w.geom_priority.numpy(),
                           w.geom_solimp.numpy().reshape(-1, m.ngeom, 5)[0]))
        for name, g in ids.items():
            want = declared[name]
            for condim, friction, priority, solimp in arrays:
                self.assertEqual(int(condim[g]), want['condim'], name)
                self.assertEqual(int(priority[g]), want['priority'], name)
                np.testing.assert_allclose(friction[g], [float(v) for v in want['friction'].split()], rtol=1e-6, err_msg=name)
                np.testing.assert_allclose(solimp[g][:3], [float(v) for v in want['solimp'].split()], rtol=1e-6, err_msg=name)
        e.step(SETTLE)
        if s.use_mujoco_cpu:
            d = s.mj_data
        else:
            import mujoco_warp
            d = mujoco.MjData(m)
            mujoco_warp.get_data_into(d, m, s.mjw_data)
        seen = set()
        for c in d.contact[:d.ncon]:
            for name, g in ids.items():
                if g in (int(c.geom[0]), int(c.geom[1])):
                    seen.add(name)
                    self.assertEqual(int(c.dim), declared[name]['condim'], name)
                    want = [float(v) for v in declared[name]['friction'].split()]
                    np.testing.assert_allclose(c.friction, [want[0], want[0], want[1], want[2], want[2]], rtol=1e-6, err_msg=name)
        self.assertEqual(seen, set(declared), 'each ball rests on the tray')


class AcceptanceTable(unittest.TestCase):
    def test_table_is_complete_and_documented(self):
        doc = (ROOT / 'docs' / 'testing' / 'physics-acceptance.md').read_text(encoding='utf-8')
        for row in LIMITS['metrics']:
            for key in ('scenario', 'metric', 'unit', 'kind', 'threshold', 'measured', 'margin', 'rationale'):
                self.assertIn(key, row, row)
            self.assertIn(row['kind'], ('max', 'min'))
            self.assertIn(f"`{row['scenario']}.{row['metric']}`", doc, 'every threshold has a row in physics-acceptance.md')


if __name__ == '__main__':
    unittest.main()

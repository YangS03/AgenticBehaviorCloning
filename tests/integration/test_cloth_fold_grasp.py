"""Cloth acceptance: a towel dropped crumpled on a table; Z1+Dex1 pinches its highest wrinkle crest from above and
lifts until the towel hangs free (contact and friction only, nothing attached).

Scene: examples/soft-goods/cloth-grasp. Two-way FBA, 60 Hz x 4 substeps; CUDA lane (minutes per run)."""
import importlib.util
import json
import os
import time
from pathlib import Path
import unittest

import numpy as np

from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
GRIP = 'gripper__fingers_actuator'
FINGERS = ('Dex1_finger_link_1', 'Dex1_finger_link_2')
CLEARANCE = .003  # fingertips stop this far above the table


def example():
    spec = importlib.util.spec_from_file_location('cloth_grasp', ROOT/'examples/soft-goods/cloth-grasp/scene.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gripper_geometry(seed, descriptor):
    """Tool axis (TCP body origin to TCP), closing direction and fingertip reach along the tool axis, in the TCP
    frame, from the rigid seed scene."""
    from ars.world.physics.probes.cloth.intersection import _frame, finger_hulls
    from ars.world.robots.tcp import pose
    origin, rotation = _frame(pose(seed, descriptor))
    with seed.read_state() as state:
        body_q = state.body_q.numpy()
    tool = rotation.inv().apply(origin-body_q[descriptor['body_index']][:3])
    tool /= np.linalg.norm(tool)
    reach, centres = -np.inf, {}
    for b, local, corners, _ in finger_hulls(seed.model, FINGERS):
        p, r = _frame(body_q[b]); lp, lr = _frame(local)
        world = rotation.inv().apply(p+r.apply(lp+lr.apply(corners))-origin)
        reach = max(reach, float((world@tool).max()))
        centres.setdefault(b, []).append(world.mean(0))
    a, b = (np.mean(c, axis=0) for c in centres.values())
    closing = (b-a)-((b-a)@tool)*tool
    return tool, closing/np.linalg.norm(closing), reach


def top_down(tool, closing, across):
    """Orientation (xyzw) pointing the tool straight down with the jaws closing along the horizontal `across`."""
    from scipy.spatial.transform import Rotation
    world = np.array([[0., 0., -1.], [*across, 0.]]); world[1] /= np.linalg.norm(world[1])
    local = np.array([tool, closing])
    return Rotation.from_matrix(np.column_stack([*world, np.cross(*world)])@np.column_stack([*local, np.cross(*local)]).T).as_quat()


def crest(points, table_top):
    """The policy's grasp choice: the highest wrinkle point at least 30 mm inside the towel's outline (corners and
    edges curl up), nearest the towel centre among near-ties, and the wrinkle's direction there."""
    from scipy.spatial import ConvexHull
    xy, z = points[:, :2], points[:, 2]
    hull = ConvexHull(xy)
    inside = -(xy@hull.equations[:, :2].T+hull.equations[:, 2]).max(axis=1)
    height = np.where(inside > .03, z, -np.inf)
    top = np.flatnonzero(height > height.max()-.002)
    pick = top[np.argmin(np.linalg.norm(xy[top]-xy.mean(0), axis=1))]
    near = np.flatnonzero((np.linalg.norm(xy-xy[pick], axis=1) < .03) & (z > z[pick]-.004))
    ridge = np.linalg.svd(xy[near]-xy[near].mean(0))[2][0] if len(near) > 2 else np.array([1., 0.])
    return points[pick], ridge, float(z[pick]-table_top)


def hanging_length(rest, edges, index):
    """Longest path along the cloth from particle `index` at rest: how far the towel can hang below a pinch there."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    w = np.linalg.norm(rest[edges[:, 0]]-rest[edges[:, 1]], axis=1)
    graph = coo_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(rest),)*2)
    return float(dijkstra(graph.tocsr(), indices=index).max())


def grasp(device, work, log=None, lift=.28, clearance=CLEARANCE, **towel):
    """Drop the towel, pick the crest, close, lift until it hangs free, hold; return per-phase readings. The lift goes at
    least `lift` high, and higher when the towel can hang further below the pinch."""
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    from ars.world.robots.tcp import TcpSolver, descriptors
    from ars.world.physics.probes.cloth.observation import contact_rows
    from ars.world.physics.probes.cloth.intersection import _frame, finger_hulls, pass_through, vertices_inside
    ex = example()
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    data = ex.scene(ROOT/'content/robots/assemblies/unitree-z1-dex1', work, **towel)
    # speed_fraction 1: the scripted phases (close in 35 steps, lift, hold) assume the Z1+Dex1 full datasheet speed
    # through the control stack.
    data['robots'][0]['speed_fraction'] = 1.

    def compile_(name, scene):
        (work/name).write_text(json.dumps(scene))
        return compile_scene(load_project(work/name)[0], device=device, use_cuda_graph=False, cache=work/'cache')
    rigid = {k: v for k, v in data.items() if k not in ('cloths', 'soft_contact', 'fba', 'fba_coupling')}
    seed = compile_('rigid.json', rigid)  # kinematics for the policy; open until the grasp is planned
    try:
        descriptor = descriptors(seed)[0]
        tool, closing, reach = gripper_geometry(seed, descriptor)
        ik = TcpSolver(seed, 'arm')
        down = top_down(tool, closing, [0., 1.])
        park = ik.solve([*ex.CENTER, .30, *down], budget_s=2.)['inputs']
        data['robots'][0]['initial_joints'] = dict(zip(ik.local.problem.joints, [park[a] for a in ik.local.problem.actuators]))
        e = compile_('scene.json', data)
    except BaseException:
        seed.close(); raise
    hulls = finger_hulls(e.model, FINGERS)
    thickness = 2*float(e.model.particle_radius.numpy().max())  # cloth thickness
    edges = np.unique(np.sort(e.model.tri_indices.numpy().reshape(-1, 3)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    rest = e.state_0.particle_q.numpy().astype(np.float64)
    out, commands = {}, {'park': park}

    def fingers():
        q = e.state_0.body_q.numpy()
        return np.mean([_frame(q[b])[0]+_frame(q[b])[1].apply(_frame(local)[0]) for b, local, _, _ in hulls], axis=0)
    try:
        previous, phases = park, [('drop', 'park', 60, False), ('approach', 'approach', 30, False),
                                  ('descend', 'pinch', 40, False), ('close', 'pinch', 35, True),
                                  ('lift', 'lift', 120, True), ('hold', None, 45, True)]
        for phase, goal, n, closed in phases:
            force, faces, through, inside, times = {f: 0. for f in FINGERS}, 0, 0, 0, []
            target = commands.get(goal, previous)
            if goal == 'lift':n = int(round(n*height_up/.28))  # same lift speed at any height
            for k in range(n):
                t = min(1., (k+1)/(n*.75)) if goal != 'lift' else min(1., (k+1)/n)
                command = {a: q+t*(target[a]-q) for a, q in previous.items()}
                grip = (1.-t if phase == 'close' else 0.) if closed else 1.  # the jaws close at a finite speed
                e.robots.set_actuator_controls('arm', {GRIP: grip, **command})
                wp.synchronize_device(device); start = time.perf_counter()
                e.step()
                wp.synchronize_device(device); times.append(time.perf_counter()-start)
                points = e.state_0.particle_q.numpy()
                if not np.isfinite(points).all():
                    out[phase] = dict(nan_step=k); return out
                now = {f: 0. for f in FINGERS}
                for row in contact_rows(e, 0, len(points), points)[0]:
                    for f in FINGERS:
                        if str(row['body']).endswith(f):now[f] = max(now[f], row['normal_N'])
                force = {f: max(force[f], now[f]) for f in FINGERS}
                # Strict triangle-hull intersections, chords across a pad edge included: reported, not asserted.
                faces = max(faces, int(e.health_signals()['cloth_intersecting_triangles'][0]))
                if closed:
                    body_q = e.state_0.body_q.numpy()
                    through = max(through, pass_through(points, edges, body_q, hulls, thickness))
                    inside = max(inside, vertices_inside(points, body_q, hulls))
                if phase == 'lift' and points[:, 2].min()-ex.TABLE_TOP > .03 and all(now.values()):
                    break  # the towel hangs free from the fingers: stop rising
            out[phase] = dict(max_finger_N=[round(force[f], 3) for f in FINGERS], intersecting_faces=faces,
                              pass_through_edges=through, vertices_inside=inside, steps=k+1, ms_per_step=round(1e3*float(np.median(times)), 1))
            if phase == 'drop':
                top, ridge, height = crest(points, ex.TABLE_TOP)
                across = np.array([-ridge[1], ridge[0]])*(1. if ridge[0] >= 0. else -1.)
                quat = top_down(tool, closing, across)  # close across the wrinkle
                yaw = np.degrees(np.arctan2(ridge[1], ridge[0]))
                pinch = ex.TABLE_TOP+reach+clearance
                warm = park
                pick = int(np.argmin(np.linalg.norm(points-top, axis=1)))
                height_up = max(lift, hanging_length(rest, edges, pick)+.04)  # the whole towel can clear the table
                for name, z in (('approach', pinch+.08), ('pinch', pinch), ('lift', pinch+height_up)):
                    solved = ik.solve([*top[:2], z, *quat], previous=warm, budget_s=2.)
                    warm = commands[name] = solved['inputs']
                    out[name+'_ik_error_mm'] = round(1e3*float(solved['position_error_m']), 1)
                out.update(lift_mm=round(1e3*height_up), crest_mm=round(1e3*height, 1), crest_xy_mm=[round(1e3*float(c), 1) for c in top[:2]],
                           ridge_deg=round(float(yaw), 1))
            if phase == 'close':
                near = np.linalg.norm(points[:, :2]-top[:2], axis=1) < .015
                start_z, start_f = points[:, 2].copy(), fingers()[2]
            if phase == 'lift':
                lift_z, lift_f = points[:, 2].copy(), fingers()[2]
            out[phase]['lowest_above_table_mm'] = round(1e3*float(points[:, 2].min()-ex.TABLE_TOP), 1)
            if log:
                print(phase, out[phase], flush=True, file=log)
            previous = command
        rise = points[:, 2]-start_z
        out.update(grasped=int(near.sum()), finger_rise_mm=round(1e3*float(fingers()[2]-start_f), 1),
                   grasp_rise_mm=round(1e3*float(np.median(rise[near])), 1) if near.any() else 0.,
                   hold_slip_mm=round(1e3*float(fingers()[2]-lift_f-np.median(points[near, 2]-lift_z[near])), 1) if near.any() else 0.)
        return out
    finally:
        e.close(); seed.close()


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA lane')
class ClothFoldGrasp(unittest.TestCase):
    def test_pinch_crest_and_lift_until_it_hangs(self):
        context = RunContext.create(task_id='cloth-fold-grasp', candidate_commit='0'*40)
        r = grasp(DEVICE, context.temporary/'fold')
        print('CLOTH_FOLD_GRASP '+json.dumps(r), flush=True)
        (context.temporary/'result.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
        self.assertGreater(r['crest_mm'], 8., r)  # the drop leaves a wrinkle to pinch
        self.assertGreater(r['grasped'], 0, r)
        self.assertGreater(r['hold']['lowest_above_table_mm'], 10., r)  # the towel hangs free of the table
        self.assertGreater(r['grasp_rise_mm'], r['finger_rise_mm']-20., r)  # friction carries the pinched cloth up
        self.assertLess(abs(r['hold_slip_mm']), 5., r)  # and holds it: the pinched cloth moves with the fingers
        self.assertTrue(all(f > 0. for f in r['hold']['max_finger_N']), r)
        for phase in ('close', 'lift', 'hold'):
            self.assertEqual(r[phase]['pass_through_edges'], 0, r)
        self.assertEqual(r['hold']['vertices_inside'], 0, r)


if __name__ == '__main__':
    unittest.main()

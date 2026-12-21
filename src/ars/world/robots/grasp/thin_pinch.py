"""Search staged grasps of flat parts. The support is part of the search, so these plans are pose specific."""
import mujoco
import numpy as np

from ars.world.robots.grasp.kinematics import HandObjectProbe, solve_multi_fingertip_ik
from ars.world.robots.grasp.thin_motion import PinchPlan, PinchRun, PinchWorld, Z


def _oppositions(model, hand, pair, target, samples, edge):
    """Use the segment between closest pad surfaces as a pinch axis, then rank by approach clearance."""
    rng = np.random.default_rng(1234)
    d = mujoco.MjData(model)
    pads = []
    for finger in pair:
        geoms = [g for g, body in enumerate(model.geom_bodyid)
                 if body == finger.tip_body_id and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not geoms:
            return []
        pads.append(max(geoms, key=lambda g: np.linalg.norm(model.geom_pos[g])))
    margins = model.geom_margin[pads]
    hits = []
    ab = np.empty(6)
    lower, upper = (.001, .012) if edge else (target-.006, target+.006)
    limit = (.04 if edge else upper+.001) + sum(margins)
    for _ in range(samples):
        c = hand.cage_ctrl.copy()
        for finger in pair:
            for a in finger.actuator_ids:
                c[a] = rng.uniform(*model.actuator_ctrlrange[a])
        d.qpos[:] = hand.ctrl_to_qpos(model, model.qpos0, c)
        mujoco.mj_fwdPosition(model, d)
        distance = mujoco.mj_geomDistance(model, d, *pads, limit, ab)
        gap = distance - sum(margins)
        if d.ncon or not lower < gap < upper:
            continue
        p, R = hand.palm_pose_world(d)
        axis = (ab[:3]-ab[3:])/distance
        mid = (ab[:3]+ab[3:]+(margins[1]-margins[0])*axis)/2
        for sign in (1, -1):
            top, low = pair[::sign]
            z = sign*axis
            y = np.cross(z, p-mid)
            y /= np.linalg.norm(y)
            x = np.cross(y, z)
            for angle in (-.8, 0., .8):
                u = x*np.cos(angle)+y*np.sin(angle)
                rot = np.array([u, np.cross(z, u), z])
                pts = (d.geom_xpos-mid) @ rot.T
                ids = model.geom_contype > 0
                if edge:
                    ids &= pts[:, 2] < .016
                else:
                    # Across the rim, hold the opposition axis horizontal and the palm above the pads.
                    rot = np.array([-z, np.cross(z, u), u])
                clearance = np.min(pts[ids, 0]-model.geom_rbound[ids])
                cost = abs(gap-target)-(.5 if edge else 1.)*clearance
                hits.append((cost, c, rot@(p-mid), rot@R, top, low, gap))
    return sorted(hits, key=lambda h: h[0])


def _plan(model, probe, support, strategy, seed, x):
    obj, hand = probe.obj, probe.hand
    origin = obj.world_pos.copy()
    origin[2] = obj.support_z_world
    rim = np.max((obj.points_world-origin) @ x)
    thickness = np.ptp(obj.points_world[:, 2])
    _, ctrl, offset, rotation, top, low, gap = seed
    basis = np.column_stack((x, np.cross(Z, x), Z))
    p, R = origin+basis@offset, basis@rotation
    q = hand.ctrl_to_qpos(model, model.qpos0, ctrl)
    probe.penetration_m(q, p, R)
    d = probe.mj_data
    pos, ref = hand.palm_pose_world(d)

    def shift(f, delta):
        tip = p+R@ref.T@(hand.tip_world_pos(d, f)-pos)
        ik = solve_multi_fingertip_ik(model, hand, p, R, {f.name: tip+delta}, seed_ctrl=ctrl,
                                      tol_m=.0002, max_iters=10)
        return {a: ik.ctrl[a] for a in f.actuator_ids}, ik.mean_residual_m

    def stage(dx, dz, controls, seconds):
        return p+x*dx+Z*dz, ctrl | controls, seconds

    if strategy == 'rim':
        # Level the two actual pad bottoms independently before squeezing across the top edges.
        floor = probe.support_penetration_m()
        a, b = (probe.finger_distances_m(f, support_margin=True)[2] for f in (top, low))
        if floor+max(a, b) > .014:
            return
        dz = floor+.001
        half = (np.ptp(obj.points_world@x)-gap)/2
        gains = model.actuator_gainprm[list(top.actuator_ids+low.actuator_ids), 0]
        kp = np.median(gains)
        squeeze = np.clip(.018/kp, .004, .018)
        preload = min(.001, .0003*kp)
        left, _ = shift(top, -x*(half+.003)-Z*(a+dz))
        right, _ = shift(low, x*(half+.003)-Z*(b+dz))
        held, _ = shift(top, x*(squeeze-half)-Z*(a+dz+preload))
        pressed, _ = shift(low, x*(half-squeeze)-Z*(b+dz+preload))
        grip = held | pressed
        stages = [stage(0, dz+.014, {}, .02), stage(0, dz, left | right, .14),
                  stage(0, dz, grip, .21), stage(0, dz+.09, grip, .45), stage(0, dz+.09, grip, .28)]
        return PinchPlan(strategy, (top.name, low.name), R, stages)

    p = p+gap/2*Z
    start = rim-.004
    end = support.edge_m+.015
    opened, error = shift(low, x*(end-start+.004)-Z*.009)
    if error > .006:
        return
    pressed, _ = shift(top, Z*(thickness-gap-.002))
    aligned, _ = shift(low, -Z*.004)
    closed, _ = shift(low, Z*.005)
    stages = [stage(start, .005, opened, .04), stage(start, 0, opened | pressed, .16),
              stage(end, 0, opened | pressed, .32), stage(end, 0, aligned | pressed, .18)]
    grip = closed | pressed
    stages.extend([stage(end, 0, grip, .15), stage(end, .09, grip, .45), stage(end, .09, grip, .28)])
    return PinchPlan(strategy, (top.name, low.name), R, stages)


def _rim_clears_table(run):
    """Screen excessive penetration during closure and loss of contact by mid-lift."""
    world = run.world
    lift = len(run.targets)-2
    while run.stage < lift:
        run.step()
        if run.tick % 10 == 0:
            for contact in run.data.contact:
                if contact.dist < -.001 and (world.support_gid in contact.geom or
                                             set(contact.geom) & world.obj_geom_ids):
                    return False
    for _ in range(run.targets[lift][2]//2):
        run.step()
    return run.data.xpos[world.obj_bid, 2] >= world.obj.world_pos[2]+.01


def synthesize_thin_pinch(model, hand, obj, support, *, fingers=('thumb', 'index'), samples=8000, attempts=32):
    """Yield the first verified plan for each feasible strategy, best-supported first."""
    pair = hand.select_fingers(fingers)
    if len(pair) != 2:
        raise ValueError("a thin pinch needs two fingers")
    for strategy in support.strategies(obj):
        edge = strategy == 'edge'
        probe = HandObjectProbe(hand, obj, distmax=.02 if edge else .05)
        x = support.axis
        if not edge and support.wall_m is not None:
            x = np.cross(x, Z)
        target = np.ptp(obj.points_world@(Z if edge else x))
        seeds = _oppositions(model, hand, pair, target, samples if edge else min(samples, 5000), edge)
        world = PinchWorld(hand, obj, support)
        for rank, seed in enumerate(seeds[:attempts], 1):
            plan = _plan(model, probe, support, strategy, seed, x)
            if plan is None:
                continue
            run = PinchRun(model, world, plan)
            if any(c.dist < -.0001 and not set(c.geom) <= world.obj_geom_ids | {world.support_gid}
                   for c in run.data.contact):
                continue
            if not edge and not _rim_clears_table(run):
                continue
            result = run.execute()
            if result['passed']:
                result['seed_rank'] = rank
                yield plan, world, result
                break

"""Stability checks for mobile and standing composition roots."""
import json

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ars.base.contracts.robots.parts import value
from ars.world.robots.parts.checks import (G, KAPPA, SF_TIPPING, _contact_rows, _model, _row, _tree,
                                    arm_frames, arm_rating, is_arm, rated_objects)
from ars.world.robots.parts.compose import own_frames


def edge_moments(points, masses, edge, inward):
    """Positive inward lever arms restore. Negative arms overturn the same edge."""
    lever = (np.asarray(points)[:, :2] - edge) @ inward
    moments = G * np.asarray(masses) * lever
    return float(moments.clip(min=0).sum()), float(-moments.clip(max=0).sum())


def rated_edge_moments(points, masses, edge, inward, body_count):
    cases = (edge_moments(points[:n], masses[:n], edge, inward) for n in (body_count, len(masses)))
    return min(cases, key=lambda pair: pair[0] - SF_TIPPING * KAPPA * pair[1])


class NoStretchedPose(ValueError):
    pass


def stretched_pose(model, data, provenance, semantics, direction):
    """Stretch all mounted arms toward one edge at the specified working height. The tool keeps its working
    orientation turned about world Z by the yaw that points the arm at the edge. The frames of one instance stretch in
    order of how far their TCP points against the direction, so an arm that has to turn round moves before the others."""
    instances, root, edges, _ = _tree(provenance)
    children = [child for _, _, child in edges]
    for name, record in instances.items():
        if not is_arm(record) and name != root:
            continue
        mujoco.mj_forward(model, data)
        def along(frame):
            pivot = data.xanchor[model.joint(frame['joints'][0]).id, :2]
            return float((data.site_xpos[model.site(frame['site']).id, :2] - pivot) @ direction)
        frames = sorted(arm_frames(own_frames(semantics, name, root, children)).values(), key=along)
        for frame in frames:
            site = model.site(frame["site"]).id
            joints = [model.joint(j).id for j in frame["joints"]]
            adr = model.jnt_qposadr[joints]
            lower, upper = model.jnt_range[joints].T
            lower = np.where(model.jnt_limited[joints], lower, -np.pi)
            upper = np.where(model.jnt_limited[joints], upper, np.pi)
            mujoco.mj_forward(model, data)
            home = data.qpos[adr].copy()
            height = data.site_xpos[site, 2]
            desired = Rotation.from_matrix(data.site_xmat[site].reshape(3, 3))
            config = record.get('stretch', {})
            if 'grasp_position_m' in config:
                from ars.base.contracts.robots.acceptance import LIFT_M
                body = model.body(record['mount_body']).id
                rotation = Rotation.from_matrix(data.xmat[body].reshape(3, 3))
                grasp = np.array(value(config['grasp_position_m']), dtype=float)
                grasp[2] += LIFT_M
                height = (data.xpos[body] + rotation.apply(grasp))[2]
                if 'grasp_quaternion_xyzw' in config:
                    desired = rotation * Rotation.from_quat(value(config['grasp_quaternion_xyzw']))
            pivot = data.xanchor[joints[0], :2].copy()
            reach = data.site_xpos[site, :2] - pivot
            yaw = np.arctan2(direction[1], direction[0]) - np.arctan2(reach[1], reach[0])
            yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
            desired = Rotation.from_rotvec([0, 0, yaw]) * desired
            def place(q):
                data.qpos[adr] = q
                mujoco.mj_kinematics(model, data)
            def cost(q):
                place(q)
                xy = data.site_xpos[site, :2]
                return -float(xy @ direction)
            def constraint(q):
                place(q)
                rot = Rotation.from_matrix(data.site_xmat[site].reshape(3, 3))
                return np.r_[data.site_xpos[site, 2] - height, (desired.inv() * rot).as_rotvec()]
            aimed = home.copy()
            aimed[0] = np.clip(home[0] + yaw * data.xaxis[joints[0], 2], lower[0], upper[0])
            valid = []
            for seed in (aimed, home, (upper + lower)/2, np.clip(np.zeros_like(home), lower, upper)):
                fit = minimize(cost, seed, bounds=list(zip(lower, upper)), method="SLSQP",
                               constraints={"type":"eq", "fun":constraint}, options={"maxiter":150,"ftol":1e-9})
                if not fit.success or np.linalg.norm(constraint(fit.x)) >= .001:
                    continue
                mujoco.mj_forward(model, data)
                if (data.site_xpos[site, :2] - pivot) @ direction <= 0:
                    continue
                if all(r["passed"] for r in _contact_rows(model, data, provenance, self_arm=name)):
                    valid.append((cost(fit.x), fit.x.copy()))
            if not valid:
                raise NoStretchedPose(f"no collision-free stretched pose for {name} toward {direction.tolist()}")
            data.qpos[adr] = min(valid, key=lambda pair:pair[0])[1]
    mujoco.mj_forward(model, data)


def tipping(pack, provenance):
    model, data = _model(pack / "manifest.json")
    home = data.qpos.copy()
    semantics = json.loads((pack / "semantics.json").read_bytes())
    polygon = np.array(value(provenance["support"]["support_polygon_m"]))
    mujoco.mj_forward(model, data)
    from ars.world.robots.virtual_base import PREFIX
    chassis, = np.flatnonzero(model.body_parentid[1:] == 0) + 1
    while model.body(chassis).name.startswith(PREFIX):
        chassis, = np.flatnonzero(model.body_parentid == chassis)
    polygon = polygon @ data.xmat[chassis].reshape(3,3)[:2,:2].T + data.xpos[chassis,:2]
    from ars.world.robots.parts.faces import _frame
    loads = [({'site': site}, kg) for site, kg in rated_objects(pack)]
    instances, _, edges, _ = _tree(provenance)
    for name, record in instances.items():
        if 'payload_frame' in record and not any(p == name and port == record['flange'] for p, port, _ in edges):
            loads.append((record['payload_frame'], arm_rating(record)))
    extended = home.copy()
    for record in instances.values():
        for name in record.get('lift_slides', ()):
            joint = model.joint(name)
            extended[joint.qposadr] = joint.range[1]
    masses = np.r_[model.body_mass[1:], [kg for _, kg in loads]]
    rows = []
    postures = [('', home)]
    if not np.array_equal(home, extended):
        postures.append(('extended.', extended))
    for label, posture in postures:
        for i, edge in enumerate(polygon):
            v = polygon[(i+1) % len(polygon)] - edge
            inward = np.array([-v[1], v[0]]) / np.linalg.norm(v)
            if inward @ (polygon.mean(axis=0)-edge) < 0:
                inward *= -1
            data.qpos[:] = posture
            try:
                stretched_pose(model, data, provenance, semantics, -inward)
            except NoStretchedPose as error:
                row = _row(f"tipping.{label}edge_{i}.pose", None, "N m", None, False, "derived",
                           "collision-free stretched pose toward the edge; without one the edge margin is not measured")
                rows.append(dict(row, margin=None, reason=str(error), outward=(-inward).tolist()))
                continue
            points = np.vstack([data.xipos[1:], *(_frame(model, data, frame)[1] for frame, _ in loads)])
            restoring, overturning = rated_edge_moments(points, masses, edge, inward, model.nbody - 1)
            demand = SF_TIPPING * KAPPA * overturning
            row = _row(f"tipping.{label}edge_{i}", demand, "N m", restoring, demand <= restoring,
                       "derived", "SF_TIPPING * KAPPA * overturning moment <= restoring moment about the edge")
            row.update(margin=restoring-demand, restoring_Nm=restoring, overturning_Nm=overturning,
                       rated_loads=[dict(frame=f, kg=m) for f, m in loads],
                       outward=(-inward).tolist(), stretched_qpos=data.qpos.tolist())
            rows.append(row)
    return rows
def stand_feedforward(model, data, free_joint, floor, leg_ids):
    """Balance the stand-key gravity load on the feet using the existing leg actuators."""
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    mujoco.mj_forward(model, probe)
    plane = next(iter(floor))
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] and
             ((model.geom_contype[i] & model.geom_conaffinity[plane]) or
              (model.geom_conaffinity[i] & model.geom_contype[plane]))]
    gap = min(mujoco.mj_geomDistance(model,probe,plane,i,10.,None) for i in geoms)
    # Sample the sole contact patches on private kinematic data.
    probe.qpos[model.jnt_qposadr[free_joint]+2] -= gap + 1e-5
    mujoco.mj_forward(model, probe)
    contacts = [c for c in probe.contact if plane in c.geom]
    if not contacts:
        raise ValueError("stance_hold found no supporting foot contacts")
    points = np.array([c.pos.copy() for c in contacts])
    trunk = model.jnt_bodyid[free_joint]
    offsets = points[:,:2] - probe.subtree_com[trunk,:2]
    balance = np.vstack((np.ones(len(points)), offsets.T))
    fractions = minimize(lambda w: .5*w@w, np.ones(len(points))/len(points),
                         jac=lambda w:w, method="SLSQP", bounds=[(0.,1.)]*len(points),
                         constraints={"type":"eq","fun":lambda w:balance@w-[1.,0.,0.],
                                      "jac":lambda w:balance},options={"ftol":1e-12})
    if not fractions.success:
        raise ValueError("standing centre of mass is outside the foot support polygon")
    weight = model.body_subtreemass[trunk] * (-model.opt.gravity[2])
    tau = probe.qfrc_bias - probe.qfrc_passive
    foot_torques = []
    jac = np.empty((3,model.nv))
    for c, point, fraction in zip(contacts,points,fractions.x):
        foot = model.geom_bodyid[c.geom2 if c.geom1==plane else c.geom1]
        mujoco.mj_jac(model,probe,jac,None,point,foot)
        foot_torques.append(-jac[2].copy() * weight)
        tau += foot_torques[-1] * fraction
    actuators, dofs, gains = [], [], []
    for a in range(model.nu):
        j = model.actuator_trnid[a,0]
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or (
                j not in leg_ids and model.actuator_biasprm[a, 1] >= 0):
            continue
        gain = model.actuator_gainprm[a,0]*model.actuator_gear[a,0]
        if j in leg_ids:
            actuators.append(a)
            dofs.append(model.jnt_dofadr[j])
            gains.append(gain)
        data.ctrl[a] += tau[model.jnt_dofadr[j]]/gain
        if model.actuator_ctrllimited[a]:
            data.ctrl[a] = np.clip(data.ctrl[a], *model.actuator_ctrlrange[a])
    # Shift the centre of pressure to stabilize the horizontal inverted pendulum.
    home_com = probe.subtree_com[trunk].copy()
    omega = np.sqrt(-model.opt.gravity[2] / (home_com[2] - points[:, 2].mean()))
    distribution = np.linalg.pinv(balance)[:, 1:]
    commands = data.ctrl[actuators].copy()
    influences = np.array(foot_torques)[:, dofs].T / np.array(gains)[:, None]
    lower = np.where(model.actuator_ctrllimited[actuators], model.actuator_ctrlrange[actuators, 0], -np.inf)
    upper = np.where(model.actuator_ctrllimited[actuators], model.actuator_ctrlrange[actuators, 1], np.inf)
    local_up = probe.xmat[trunk].reshape(3, 3).T[:, 2]
    angular = np.empty_like(jac)
    height = home_com[2] - points[:, 2].mean()

    def hold():
        mujoco.mj_jacSubtreeCom(model, data, jac, trunk)
        shift = 2 * (data.subtree_com[trunk, :2] - home_com[:2] + jac[:2] @ data.qvel / omega)
        up = data.xmat[trunk].reshape(3, 3) @ local_up
        mujoco.mj_jacBody(model, data, None, angular, trunk)
        rate = np.cross(angular @ data.qvel, up)
        shift += height * (up[:2] + rate[:2] / omega)
        delta = distribution @ shift
        unloading = delta < 0
        if np.any(unloading):
            delta *= min(1., np.min(-fractions.x[unloading] / delta[unloading]))
        data.ctrl[actuators] = np.clip(commands + influences @ delta, lower, upper)
        mujoco.mj_step(model, data)
    return hold


def stance_hold(pack, provenance):
    """Free-root stance on a level floor, at assembly home and with the arms stretched."""
    manifest = json.loads((pack / "manifest.json").read_bytes())
    path = pack / manifest["entry"]
    spec = mujoco.MjSpec.from_file(str(path))
    spec.modelfiledir = str(path.parent)
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms):
        spec.worldbody.add_geom(name="stance_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0,0,.01])
    model = spec.compile()
    root_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(root_joints) != 1:
        raise ValueError("stance_hold requires the physical free root and its standing key")
    trunk = model.jnt_bodyid[root_joints[0]]
    semantics = json.loads((pack / "semantics.json").read_bytes())
    frames = semantics.get("tcp_frames", {})
    sites = {name:model.site(frame["site"]).id for name,frame in frames.items()}
    leg_joints = {j for group,joints in semantics.get("joint_groups",{}).items()
                  if "leg" in group for j in joints}
    leg_ids = [model.joint(j).id for j in leg_joints]
    leg_motors = [a for a in range(model.nu) if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                  and model.actuator_trnid[a,0] in leg_ids and model.actuator_forcelimited[a]]
    # Set the stretched arms' position servos to their measured extension, preserving the stand key's leg commands.
    arm_servos = {model.actuator(a).id for frame in frames.values() for a in frame["actuators"]}
    floor = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
    rows = []
    for posture in ("home", "stretched"):
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("assembly_home").id)
        mujoco.mj_forward(model, data)
        if posture == "stretched":
            try:
                stretched_pose(model, data, provenance, semantics, np.array([1.,0.]))
            except NoStretchedPose as error:
                row = _row("stance_hold.stretched.pose", None, "m", .001, False, "derived",
                           "collision-free stretched pose toward +x; without one the stretched stance is not measured")
                rows.append(dict(row, margin=None, reason=str(error)))
                continue
            for a in arm_servos:
                if model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and model.actuator_biasprm[a,1] < 0:
                    data.ctrl[a] = data.actuator_length[a]
        hold = stand_feedforward(model, data, root_joints[0], floor, leg_ids)
        def markers():
            return np.array([data.xpos[trunk], *(data.site_xpos[s] for s in sites.values())])
        for _ in range(round(1/model.opt.timestep)):
            hold()
        origin = markers()
        peak = np.zeros(len(origin))
        saturation = 0.
        min_limit = None
        trunk_contact = False
        for _ in range(round(5/model.opt.timestep)):
            hold()
            peak = np.maximum(peak, np.linalg.norm(markers()-origin, axis=1))
            for c in data.contact:
                if floor.intersection(c.geom) and trunk in model.geom_bodyid[c.geom] and c.dist <= 0:
                    trunk_contact = True
            for a in leg_motors:
                lo,hi = model.actuator_forcerange[a]
                saturation = max(saturation, data.actuator_force[a]/(hi if data.actuator_force[a]>=0 else lo))
            for j in leg_ids:
                if model.jnt_limited[j]:
                    lo,hi = model.jnt_range[j]
                    q = data.qpos[model.jnt_qposadr[j]]
                    gap = min(q-lo,hi-q)
                    min_limit = gap if min_limit is None else min(min_limit,gap)
        for name,dist in zip(["trunk",*sites],peak):
            row = _row(f"stance_hold.{posture}.{name}",dist,"m",.001,bool(dist<=.001 and not trunk_contact),
                       "measured","maximum displacement from the end of the 1 s settle over the next 5 s")
            row.update(margin=.001-dist, trunk_floor_contact=trunk_contact, max_leg_torque_fraction=saturation,
                       min_leg_limit_margin_rad=min_limit)
            rows.append(row)
    return rows


def support_checks(pack, provenance):
    category = provenance["support"]["class"]
    return tipping(pack,provenance) if category == "support.mobile_base" else stance_hold(pack,provenance)

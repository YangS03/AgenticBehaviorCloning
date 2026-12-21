# SPDX-License-Identifier: Apache-2.0
"""MuJoCo geometry in the frame conventions consumed by the shared OmniReset families.

Body indices exclude the world (as Backend.view and StateLayout do). Poses given to the
family algorithms are xyz + xyzw. A generated reset file retains MuJoCo's xyz + wxyz.
"""
import numpy as np


class MujocoResetGeometry:
    def __init__(self, model, attached_flex=None):
        # A MuJoCo MjModel (not Newton data): named mj_model so the newton_reads seam rule does not misread it.
        self.mj_model = model
        self.attached_flex = dict(attached_flex or {})

    def body_geometry(self, body):
        """Collision hull inputs for one body's solid geoms, in the body frame."""
        import mujoco
        m = self.mj_model
        b = body + 1
        shapes = []
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            # Explicit pairs can enable contact on geoms whose dynamic masks are zero.
            if not (m.geom_contype[g] or m.geom_conaffinity[g] or g in m.pair_geom1 or g in m.pair_geom2):
                continue
            kind = mujoco.mjtGeom(int(m.geom_type[g])).name.removeprefix('mjGEOM_').lower()
            shape = dict(kind=kind, local=np.r_[m.geom_pos[g], m.geom_quat[g][[1, 2, 3, 0]]])
            if kind == 'mesh':
                mesh = m.geom_dataid[g]
                start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                shape['vertices'] = m.mesh_vert[start:start + count].copy()
            else:
                shape['scale'] = m.geom_size[g].copy()
            shapes.append(shape)
        return shapes

    def place(self, q, body, position, rotation):
        """Write the world pose of a free body into MuJoCo's native qpos array."""
        import mujoco
        m, b = self.mj_model, body + 1
        j = m.body_jntadr[b]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f'{m.body(b).name}: placement requires a free joint')
        if body in self.attached_flex:
            self._move_flex(q, b, position, rotation, self.attached_flex[body])
        start = m.jnt_qposadr[j]
        q[start:start + 7] = np.r_[position, rotation.as_quat()[[3, 0, 1, 2]]]

    def _move_flex(self, q, head, position, rotation, flex):
        """Transform independent three-slide flex point bodies with a free rigid head."""
        import mujoco
        from scipy.spatial.transform import Rotation
        m = self.mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        old_rotation = Rotation.from_quat(d.xquat[head][[1, 2, 3, 0]])
        turn = rotation * old_rotation.inv()
        first, count = m.flex_vertadr[flex], m.flex_vertnum[flex]
        for b in np.unique(m.flex_vertbodyid[first:first + count]):
            if b == head:
                continue
            first_joint = m.body_jntadr[b]
            joints = np.arange(first_joint, first_joint + m.body_jntnum[b])
            if (m.body_parentid[b] != 0 or len(joints) != 3 or
                    np.any(m.jnt_type[joints] != mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f'{m.body(b).name}: expected a world-parented three-slide flex point')
            target = position + turn.apply(d.xpos[b] - d.xpos[head])
            q[m.jnt_qposadr[joints]] += np.linalg.solve(d.xaxis[joints].T, target - d.xpos[b])

    @staticmethod
    def family_poses(body_q):
        """Backend poses in the xyzw convention used by omnireset._pose."""
        return np.asarray(body_q).reshape(-1, 7)[:, [0, 1, 2, 4, 5, 6, 3]]


class MujocoFamilyWorld:
    """Single backend-owned build world. FK and IK run on scratch MuJoCo data; stepping runs on the backend."""
    board = None

    def __init__(self, backend, *, arm, objects, seed, base, approach, pad_geoms, tcp_offset_m=None):
        import mujoco
        from ars.world.physics.control.ik import MujocoDifferentialIK
        if backend.worlds != 1:
            raise ValueError('a family build needs its own one-world backend')
        self.b, self.m, self.seed = backend, backend.m, seed
        self.geometry = (backend.reset_geometry() if hasattr(backend, 'reset_geometry')
                         else MujocoResetGeometry(self.m))
        self.d = mujoco.MjData(self.m)
        self.layout = backend.layout()
        self.labels = [self.m.body(i).name for i in range(1, self.m.nbody)]
        self.objects = [self.labels.index(n) for n in objects]
        self.free = {body: dict(com=self.m.body_ipos[body+1]) for body in self.objects}
        self.robot_bodies = {i for i, n in enumerate(self.labels) if n.startswith(('left__','right__'))}
        self.act = backend.actuation('robot', arm, None)
        self.sp = self.act.setpoints
        self.names = list(self.sp.names)
        arm_names = [n for n in self.names if n.startswith(arm+'__') and not n.endswith('gripper')]
        self.tcp = dict(actuators=arm_names)
        self.actuators = list(range(self.m.nu))
        self.arm_u = [self.act.actuators[n] for n in arm_names]
        self.grip = [n for n in self.names if n.startswith(arm+'__') and n.endswith('gripper')]
        self.closed, self.open = ({n: self.act.ranges[n][k] for n in self.grip} for k in (0, 1))
        joint_names = [self.m.joint(int(self.m.actuator_trnid[self.act.actuators[n], 0])).name for n in arm_names]
        self.ik = MujocoDifferentialIK(self.m, arm+'__grasp_site', joint_names)
        self.arm_q = self.ik.qpos
        self.lower, self.upper = self.ik.lower.numpy(), self.ik.upper.numpy()
        self.tcp_offset = np.zeros(3) if tcp_offset_m is None else np.asarray(tcp_offset_m, float)
        if self.tcp_offset.shape != (3,) or not np.isfinite(self.tcp_offset).all():
            raise ValueError('tcp_offset_m: three finite metres in the grasp-site frame')
        self.approach = np.asarray(approach, float)
        self.approach /= np.linalg.norm(self.approach)
        self.pads = [self.m.geom(n).id for n in pad_geoms]
        self.base = base
        self.activate(base)
        self.source_poses = self.body_q()

    def activate(self, row):
        import torch
        self.source = row
        cols = {k: torch.as_tensor(row[k], device=self.b.device)[None] for k in self.b.columns}
        self.b.write_rows(cols, worlds=torch.tensor([0], device=self.b.device))
        if 'control_state' in row:
            saved = np.asarray(row['control_state']).T
            from ars.app.learning.init_state.control_state import FIELDS
            self.sp.restore({name: np.ascontiguousarray(values, dtype=np.int32 if name in ('step','steps') else np.float32)
                             for name, values in zip(FIELDS, saved)})

    def write(self, q, ctrl, qd=None):
        source = self.source
        reset = dict(source, joint_q=q, ctrl=ctrl, joint_qd=np.zeros(self.m.nv) if qd is None else qd)
        reset.pop('control_state', None)   # write_rows holds the new candidate commands
        self.activate(reset)
        self.source = source

    def columns(self, row):
        self.source = row  # candidate writes retain this source state's lock, strain, warm start, etc.
        return row

    def row(self):
        return self.b.reset_row(0), None

    def joint_positions(self):
        return self.b.view()['joint_q'][0].detach().cpu().numpy().copy()

    def _fk(self):
        import mujoco
        self.d.qpos[:] = self.joint_positions()
        mujoco.mj_kinematics(self.m, self.d)
        return self.d

    def tcp_pose(self):
        from scipy.spatial.transform import Rotation
        d = self._fk()
        site = self.ik.site
        rotation = Rotation.from_matrix(d.site_xmat[site].reshape(3, 3))
        return np.r_[d.site_xpos[site] + rotation.apply(self.tcp_offset), rotation.as_quat()]

    def body_q(self):
        d = self._fk()
        return self.geometry.family_poses(np.column_stack((d.xpos[1:], d.xquat[1:])))

    def body_geometry(self, body):
        return self.geometry.body_geometry(body)

    def place(self, q, body, position, rotation):
        self.geometry.place(q, body, position, rotation)

    def down(self, rng, tilt_deg):
        from ars.app.learning.init_state.reset_sets import Builder
        return Builder.down(self, rng, tilt_deg)

    def solve(self, position, rotation, previous=None):
        import torch
        from ars.world.robots.ik.problem import ORIENTATION_SUCCESS_RAD, POSITION_SUCCESS_M
        from ars.app.learning.init_state.reset_sets import Rejected
        position = np.asarray(position) - rotation.apply(self.tcp_offset)
        q = self.joint_positions()
        start = q[self.arm_q] if previous is None else [previous[n] for n in self.tcp['actuators']]
        target = torch.tensor(np.r_[position, rotation.as_quat()], dtype=torch.float32)[None]
        joints, pos, ang, _ = self.ik.solve(q, torch.tensor(np.asarray(start))[None], target)
        if pos.item() <= POSITION_SUCCESS_M and ang.item() <= ORIENTATION_SUCCESS_RAD:
            return dict(zip(self.tcp['actuators'], joints[0].tolist()))
        # A clipped DLS step can stall at a joint limit. The build is offline: retry the same target
        # with a bounded trust-region fit to double-precision MuJoCo FK before rejecting it.
        import mujoco
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        data = self.ik.data
        data.qpos[:] = q
        def residual(values):
            data.qpos[self.arm_q] = values
            mujoco.mj_kinematics(self.m, data)
            actual = Rotation.from_matrix(data.site_xmat[self.ik.site].reshape(3, 3))
            return np.r_[data.site_xpos[self.ik.site] - position, (actual * rotation.inv()).as_rotvec()]
        for initial in (start, self.base['joint_q'][self.arm_q]):
            fit = least_squares(residual, np.clip(initial, self.lower, self.upper),
                                bounds=(self.lower, self.upper), max_nfev=64)
            pos_error = np.linalg.norm(fit.fun[:3])
            angle_error = np.linalg.norm(fit.fun[3:])
            if pos_error <= POSITION_SUCCESS_M and angle_error <= ORIENTATION_SUCCESS_RAD:
                return dict(zip(self.tcp['actuators'], fit.x.tolist()))
        raise Rejected('ik', position_error_m=float(pos_error), orientation_error_rad=float(angle_error))

    def arm(self, q, ctrl, inputs):
        for index, n in zip(self.arm_q, self.tcp['actuators']):
            q[index] = ctrl[self.act.actuators[n]] = inputs[n]

    def gripper(self, ctrl, values):
        for n, value in values.items():
            ctrl[self.act.actuators[n]] = value

    def command_gripper(self, values):
        targets = self.sp.target[0].detach().cpu().numpy().copy()
        for n, v in values.items():
            targets[self.names.index(n)] = v
        self.sp.set_world(0, targets)

    def step(self, steps):
        from ars.app.learning.init_state.reset_sets import Rejected
        while steps:
            block = min(10, steps)
            self.b.step(block)
            health = self.b.health()
            if health['faults'][0].item() or health['nonfinite'][0].item():
                raise Rejected('fault')
            steps -= block

    def penetration(self):
        import mujoco
        self.d.qpos[:] = self.joint_positions()
        mujoco.mj_forward(self.m, self.d)
        return max((max(0., -c.dist) for c in self.d.contact), default=0.)

    def gripper_facts(self):
        from scipy.spatial.transform import Rotation
        if not hasattr(self, '_gripper_facts'):
            # Measure the open aperture from actual pad geometry at the actuator's open endpoint.
            saved = self.b.reset_row()
            self.command_gripper(self.open)
            self.step(int(self.b.control_hz))
            d = self._fk()
            a, b = (d.geom_xpos[g].copy() for g in self.pads)
            axis = Rotation.from_quat(self.tcp_pose()[3:]).inv().apply(b-a)
            finger_q = [self.act.coordinates[j] for j in self.act.coordinates
                        if j.startswith(self.grip[0].split('__')[0]+'__') and self.act.coordinates[j] not in self.arm_q]
            self._gripper_facts = dict(aperture=float(np.linalg.norm(b-a)), closing=axis/np.linalg.norm(axis),
                                       finger_q=finger_q, open_q=d.qpos[finger_q].copy())
            self.activate(saved)
        return self._gripper_facts

    def reach(self, position, rotation, params, previous=None):
        target = np.asarray(position, float)
        for _ in range(2):
            previous = self.solve(target, rotation, previous=previous)
            self.command_gripper(previous)
            self.step(params['move_steps'] + params['dwell_steps'])
            target = target + position - self.tcp_pose()[:3]
        return previous

    def relative(self, body):
        from scipy.spatial.transform import Rotation
        tcp = self.tcp_pose()
        pose = self.body_q()[body]
        com = pose[:3] + Rotation.from_quat(pose[3:]).apply(self.free[body]['com'])
        return Rotation.from_quat(tcp[3:]).inv().apply(com-tcp[:3]), com

    def held(self, bodies):
        from scipy.spatial.transform import Rotation
        from ars.app.learning.init_state import grasps, perturbations
        from ars.app.learning.init_state.reset_sets import Rejected
        saved, source = self.b.reset_row(), self.source
        pos = self.tcp_pose()
        lift = perturbations.DEFAULTS['tcp_floor_m']
        before = self.body_q()
        try:
            self.command_gripper(self.solve(pos[:3] + [0, 0, lift], Rotation.from_quat(pos[3:])))
            self.step(round(perturbations.DEFAULTS['hold_s'] * self.b.control_hz))
            after = self.body_q()
            held = []
            tcp_body = int(self.m.site_bodyid[self.ik.site]) - 1
            for body in bodies:
                com = self.free[body]['com']
                hulls = grasps.hulls(self.body_geometry(body))
                radius = max(np.linalg.norm(h.points[h.vertices] - com, axis=1).max() for h in hulls)
                if perturbations.attached(before, after, tcp_body, body, com, radius, lift):
                    held.append(body)
            return held
        except Rejected as exc:
            if str(exc) == 'ik':
                return []
            raise
        finally:
            self.activate(saved)
            self.source = source

    def success(self):
        import torch
        view = self.b.view()
        candidate = bool(self.b.goal(view, 0.).success[0])
        if candidate and hasattr(self.b, 'confirm'):
            return bool(self.b.confirm(torch.zeros(1, dtype=torch.long, device=self.b.device))[0])
        return candidate

    def supported(self, body):
        """A contact with a non-robot support, including contacts on a flex carried by this head."""
        import mujoco
        self.d.qpos[:] = self.joint_positions()
        mujoco.mj_forward(self.m, self.d)
        flex = self.geometry.attached_flex.get(body)
        for c in self.d.contact:
            if c.dist > 0:
                continue
            owners = [int(self.m.geom_bodyid[g])-1 if g >= 0 else None for g in c.geom]
            for side, owner in enumerate(owners):
                if owner == body or (flex is not None and c.flex[side] == flex):
                    other = 1-side
                    if owners[other] not in self.robot_bodies and owners[other] != body and not (
                            flex is not None and c.flex[other] == flex):
                        return True
        return False

"""Overlap of one robot instance with the rest of the scene at a configuration of its TCP joints.

IK solves on the robot's own model (ars.world.robots.ik), which holds no scene. This reader places a configuration into the
live scene (every other coordinate keeps its live value, converted by the solver's own state sync) and runs MuJoCo
collision on the solver's model, with its geoms, contact filters and margins, on private data: the pairs it reports are
the ones physics would collide. Only pairs between this instance and anything else count (statics, objects, other
robots, ground); pairs inside the instance belong to the self-collision check. The solver's data is never written.
Two live-pose rules hold for both the TCP-joint and the base sweeps (`_live_state`):
- support: a robot geom the checked joints do not move, resting on static geometry at the robot's lowest level
  (wheels, feet on a ground plane, on a floor built from many static geoms, or on fixed scene objects, which the solver
  holds as mocap bodies) or on a free body there (a floor object with its own free joint), keeps touching that static
  geometry or those bodies at that level through the motion: those contacts are support, not collision; a contact
  above that level (a wall, a step) still is one (the base sweep moves the whole robot, wheels included, so there every
  robot geom may be support);
- carried: a free body that touches this robot and nothing else (a payload held in the gripper, a load on the chassis)
  moves rigidly with the robot body holding it; its contacts with the robot are not collisions, its contacts with the
  rest of the scene are.
"""
import math

import mujoco
import numpy as np

from ars.base.sim.solvers import mujoco_solver

# Joint-space spacing (rad or m) of the samples on the straight line from the measured to the checked configuration.
PATH_STEP = .05
# A robot geom closer than this to static geometry at the live pose rests on it (wheel/foot contact, not a collision).
GROUND_REST_M = .005


def _short(label):
    parts = str(label).split('/')
    return parts[0] if len(parts) == 1 else f'{parts[0]}/{parts[-1]}'


class SceneOverlap:
    """`check(q, start)` for one single-world instance; `supported(execution)` says whether it can be built."""

    @staticmethod
    def supported(execution):
        return mujoco_solver(getattr(execution, 'solver', None)) is not None and not hasattr(execution, 'layout')

    def __init__(self, execution, binding, joints):
        self.execution, self.rigid = execution, mujoco_solver(execution.solver)
        model, m = execution.model, self.rigid.mj_model
        self.data = mujoco.MjData(m)
        starts, mj = model.joint_q_start.numpy(), self.rigid.mj_q_start.numpy()
        self.scalar = {int(starts[j]): int(mj[j]) for j in range(model.joint_count) if starts[j + 1] - starts[j] == 1}
        self.address = np.array([self.scalar[binding.coordinates[name]] for name in joints], dtype=int)
        shape_body = model.shape_body.numpy()
        labels = []
        for shape in self.rigid.mjc_geom_to_newton_shape.numpy()[0]:
            body = int(shape_body[shape]) if shape >= 0 else -1
            labels.append(str(model.body_label[body]) if body >= 0 else str(model.shape_label[shape]) if shape >= 0 else 'world')
        self.names = [_short(label) for label in labels]
        self.own = np.array([label.startswith(binding.instance + '/') for label in labels])
        self.robot, self.support, self.floor, self.carried = self.own.copy(), {}, set(), []
        moving = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_qposadr[j] in self.address}
        def moved(body):
            while body > 0 and body not in moving:
                body = int(m.body_parentid[body])
            return body > 0
        self.rests = self.own & ~np.array([moved(int(b)) for b in m.geom_bodyid], dtype=bool)  # geoms that may be support

    def _live_state(self):
        """Support geoms and carried bodies at the live pose in self.data (kinematics computed). `support`: {robot geom:
        floor height} for the robot geoms resting within GROUND_REST_M on static geometry or a collidable free body at
        the robot's lowest level; `floor`: the root bodies of the free bodies they rest on there;
        `carried`: (free qpos address, holding robot body, its live xpos, xquat, live body qpos) per free body touching
        only this robot, whose geoms then count as the robot's (`robot`)."""
        m, d = self.rigid.mj_model, self.data
        weld = m.body_weldid[m.geom_bodyid]
        # Static: welded to the world, or a fixed scene object (a mocap weld root; the robot's own fixed base excepted).
        self.static = static = (weld == 0) | (~self.own & (m.body_mocapid[weld] >= 0))
        candidates = np.flatnonzero(~self.own & (static | ((m.geom_contype | m.geom_conaffinity) != 0)))
        rest, under = {}, []
        for a in np.flatnonzero(self.rests & ~static):  # pairs of two static geoms never collide
            gap = np.linalg.norm(d.geom_xpos[candidates] - d.geom_xpos[a], axis=1) - m.geom_rbound[candidates] - m.geom_rbound[a]
            for b in candidates[(gap < GROUND_REST_M) | (m.geom_type[candidates] == mujoco.mjtGeom.mjGEOM_PLANE)]:
                points = np.zeros(6)  # nearest point on b, then on a
                resting = mujoco.mj_geomDistance(m, d, int(b), int(a), GROUND_REST_M + .001, points) < GROUND_REST_M
                if resting and points[2] <= points[5] + GROUND_REST_M:  # b's nearest point is not above a's
                    rest[int(a)] = min(rest.get(int(a), np.inf), float(points[2]))
                    under.append((int(b), float(points[2])))
        lowest = min(rest.values(), default=0.)
        self.support = {a: z for a, z in rest.items() if z <= lowest + GROUND_REST_M}
        self.floor = {int(m.body_rootid[m.geom_bodyid[b]]) for b, z in under
                      if not static[b] and z <= lowest + GROUND_REST_M}
        mujoco.mj_collision(m, d)
        root = m.body_rootid[m.geom_bodyid]
        free = {int(m.jnt_bodyid[j]): int(m.jnt_qposadr[j]) for j in range(m.njnt)
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not self.own[m.geom_bodyid == m.jnt_bodyid[j]].any()}
        holders, others = {}, set()
        for contact in d.contact:
            a, b = map(int, contact.geom)
            if self.own[a] == self.own[b]:
                others.update((int(root[a]), int(root[b])) if root[a] != root[b] else ())
            else:
                a, b = (a, b) if self.own[a] else (b, a)
                holders[int(root[b])] = min(holders.get(int(root[b]), (np.inf, -1)), (float(contact.dist), int(m.geom_bodyid[a])))
        self.robot, self.carried = self.own.copy(), []
        for body, (_, holder) in holders.items():
            if body in free and body not in others:
                self.robot |= root == body
                adr = free[body]
                self.carried.append((adr, holder, d.xpos[holder].copy(), d.xquat[holder].copy(), d.qpos[adr:adr + 7].copy()))

    def _carry(self):
        """Carried bodies follow their holders to the pose in self.data (kinematics computed), then kinematics again."""
        m, d = self.rigid.mj_model, self.data
        for adr, holder, position, quat, start in self.carried:
            back, turn, offset = np.zeros(4), np.zeros(4), np.zeros(3)
            mujoco.mju_negQuat(back, quat)
            mujoco.mju_mulQuat(turn, d.xquat[holder], back)
            mujoco.mju_rotVecQuat(offset, start[:3] - position, turn)
            d.qpos[adr:adr + 3] = d.xpos[holder] + offset
            mujoco.mju_mulQuat(d.qpos[adr + 3:adr + 7], turn, start[3:])
        if self.carried:
            mujoco.mj_kinematics(m, d)

    def _is_support(self, robot_geom, other, height):
        """A contact of a support geom with static geometry (`static`) or with a free body it rests on at the live pose
        (`floor`), no higher than its floor (a wheel rolling onto the next tile)."""
        floor = self.support.get(robot_geom)
        m = self.rigid.mj_model
        return (floor is not None and (self.static[other] or int(m.body_rootid[m.geom_bodyid[other]]) in self.floor)
                and height <= floor + GROUND_REST_M)

    def _sync_live(self):
        self.sync(self.data)
        mujoco.mj_kinematics(self.rigid.mj_model, self.data)
        self._live_state()

    def sync(self, data):
        """Copy the live physics state to private MuJoCo data for this scene."""
        with self.execution.read_state() as state:
            self.rigid._update_mjc_data(data, self.execution.model, state)

    def _pairs(self, q):
        m, d = self.rigid.mj_model, self.data
        d.qpos[self.address] = q
        mujoco.mj_kinematics(m, d)
        self._carry()
        mujoco.mj_collision(m, d)
        pairs = {}
        if not d.ncon:
            return pairs
        contact = d.contact
        geom, dist = contact.geom, contact.dist
        hit = (dist < 0) & (self.robot[geom[:, 0]] != self.robot[geom[:, 1]])
        for (a, b), depth, height in zip(geom[hit], -dist[hit], contact.pos[hit, 2]):
            a, b = (int(a), int(b)) if self.robot[a] else (int(b), int(a))
            if self._is_support(a, b, height):
                continue
            key = (self.names[a], self.names[b])
            pairs[key] = max(pairs.get(key, 0.), float(depth))
        return pairs

    @staticmethod
    def _rows(pairs):
        return [dict(link=link, body=body, depth_m=depth) for (link, body), depth in sorted(pairs.items(), key=lambda kv: -kv[1])]

    def check_curve(self, curve, start):
        """Check the commanded joint samples and subdivide increments above PATH_STEP."""
        self._sync_live()
        swept = {}
        for q in curve:
            delta = q - start
            n = max(1, math.ceil(np.max(abs(delta))/PATH_STEP))
            for k in range(1,n+1):
                for key,depth in self._pairs(q if k==n else start+delta*(k/n)).items():
                    swept[key] = max(depth,swept.get(key,0.))
            start = q
        return self._rows(swept)

    def check(self, q, start):
        """Penetrating pairs at `q`, and along the joint-space line from `start` (both in TCP joint order).

        Returns (pairs at q, path): path is {samples, first_at, pairs} over samples s = k/n, k = 1..n (s = 1 is q),
        n = ceil(max|q - start| / PATH_STEP); first_at is the first colliding s or None. Pairs: {link, body, depth_m},
        deepest first; depth_m is the largest penetration over that pair's contacts (and samples)."""
        self._sync_live()
        q, start = np.asarray(q, dtype=float), np.asarray(start, dtype=float)
        n = max(1, math.ceil(float(np.max(np.abs(q - start), initial=0.)) / PATH_STEP))
        swept, first = {}, None
        for k in range(1, n + 1):
            pairs = self._pairs(q if k == n else start + (q - start) * (k / n))
            if pairs and first is None:
                first = k / n
            for key, depth in pairs.items():
                swept[key] = max(swept.get(key, 0.), depth)
        return self._rows(pairs), dict(samples=n, first_at=first, pairs=self._rows(swept))

class BaseSweep(SceneOverlap):
    """Collision poses use a private copy of the whole articulated robot and live scene."""
    def __init__(self, execution, binding, current, stance=None):
        from ars.world.robots.drives.live import rotation
        self.planar = binding.semantics['base']['kind'] == 'dynamic_planar'
        names = ('ars_base_x', 'ars_base_y', 'ars_base_yaw') if self.planar else ()
        super().__init__(execution, binding, names)
        self.sync(self.data)
        m = self.rigid.mj_model
        self.start = np.array(current)
        self.q0 = self.data.qpos.copy()
        mujoco.mj_forward(m, self.data)
        if self.planar:
            joints = [np.flatnonzero(m.jnt_qposadr == a)[0] for a in self.address]
            self.axes = self.data.xaxis[joints[:2], :2]
        else:
            robot_bodies = set(m.geom_bodyid[self.own])
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and any(m.body_rootid[b] == m.jnt_bodyid[j] for b in robot_bodies))
            self.free = m.jnt_qposadr[j]
        self.rests = self.own.copy()
        self._live_state()
        if stance and self.support:
            self._stance_feet(stance)

    def _stance_feet(self, stance):
        """A legged robot may start the move with a foot in the air. Its feet, the collidable geoms lowest with the joints
        at `stance` ({joint coordinate: q}) and the base at its live pose, also count as support at the live ground level."""
        m, d = self.rigid.mj_model, mujoco.MjData(self.rigid.mj_model)
        d.qpos[:] = self.data.qpos
        for coordinate, q in stance.items():
            d.qpos[self.scalar[coordinate]] = q
        mujoco.mj_kinematics(m, d)
        geoms = np.flatnonzero(self.own & ((m.geom_contype | m.geom_conaffinity) != 0))
        up = d.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2]  # world z of each geom frame axis
        low = d.geom_xpos[geoms, 2] + np.einsum('ij,ij->i', up, m.geom_aabb[geoms, :3]) \
            - np.einsum('ij,ij->i', np.abs(up), m.geom_aabb[geoms, 3:])
        floor = min(self.support.values())
        for g in geoms[low <= low.min() + GROUND_REST_M]:
            self.support.setdefault(int(g), floor)

    def pairs(self):
        d, m = self.data, self.rigid.mj_model
        # Only the contact list is read: kinematics and collision, not the rest of mj_fwdPosition (inertia,
        # factorization, constraint rows), which base_move would otherwise pay on the whole scene every control step.
        # Sleeping islands are kept by mj_fwdPosition, so a model with sleep enabled takes the full call.
        if m.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
            mujoco.mj_fwdPosition(m, d)
        else:
            mujoco.mj_kinematics(m, d)
            if m.nflex:
                mujoco.mj_flex(m, d)
            mujoco.mj_collision(m, d)
        rows = []
        if not d.ncon:
            return rows
        contact = d.contact
        geom, dist = contact.geom, contact.dist
        # The scene's resting contacts (objects on furniture) are most of the list: select robot-vs-rest
        # penetrations in numpy, in contact order, and test only those for support.
        for i in np.flatnonzero((dist < 0) & (self.robot[geom[:, 0]] != self.robot[geom[:, 1]])):
            a, b = map(int, geom[i])
            if not self.robot[a]:
                a, b = b, a
            if not self._is_support(a, b, contact.pos[i, 2]):
                rows.append(dict(a=self.names[a], b=self.names[b], depth_m=float(-dist[i])))
        return rows

    def at(self, target):
        delta = target-self.start
        if self.planar:
            self.data.qpos[self.address] = self.q0[self.address] + np.r_[self.axes @ delta[:2], delta[2]]
        else:
            a = self.free
            self.data.qpos[a:a+2] = self.q0[a:a+2] + delta[:2]
            angle = delta[2]/2
            mujoco.mju_mulQuat(self.data.qpos[a+3:a+7], np.array([np.cos(angle),0.,0.,np.sin(angle)]),
                               self.q0[a+3:a+7])
        mujoco.mj_kinematics(self.rigid.mj_model, self.data)
        self._carry()
        return self.pairs()

    def live(self):
        self.sync(self.data)
        return self.pairs()

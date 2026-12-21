"""Replay a staged pinch on an isolated free part with an externally driven wrist."""
from dataclasses import dataclass

import mujoco
import numpy as np

from ars.world.robots.grasp.verify import SimCheckConfig, VerificationWorld, _quat_from_mat_wxyz, _set_free_root_for_palm

Z = np.array([0., 0., 1.])


@dataclass(frozen=True)
class ThinSupport:
    """Local tabletop section. Distances measured from part centre along +direction (edge) and -direction (stop)."""
    direction: tuple[float, float] = (1., 0.)
    edge_m: float | None = None
    wall_m: float | None = None
    friction: float = .3

    @classmethod
    def from_scene(cls, model, data, obj, table, *, wall=None):
        """Read a horizontal box top and optional parallel box stop by geom name after mj_forward."""
        gid = model.geom(table).id
        axes = data.geom_xmat[gid].reshape(3, 3).T[:2]
        delta = obj.world_pos-data.geom_xpos[gid]
        sides = np.vstack((axes, -axes))
        distances = np.tile(model.geom_size[gid, :2], 2)-sides@delta
        mu = float(model.geom_friction[gid, 0])
        if wall is not None:
            wid = model.geom(wall).id
            normal = data.geom_xmat[wid].reshape(3, 3).T[np.argmin(model.geom_size[wid, :2])]
            offset = normal@(obj.world_pos-data.geom_xpos[wid])
            away = normal*np.sign(offset)
            stop = abs(offset)-min(model.geom_size[wid, :2])
            idx = np.argmax(sides@away)
            return cls(tuple(away[:2]), float(distances[idx]), float(stop), mu)
        idx = np.argmin(distances)
        return cls(tuple(sides[idx, :2]), float(distances[idx]), friction=mu)

    @property
    def axis(self):
        x = np.array([*self.direction, 0.])
        return x / np.linalg.norm(x)

    def strategies(self, obj):
        span = np.ptp(obj.points_world @ self.axis)
        drag = max(self.friction, obj.friction) * obj.mass_kg * 9.81
        if self.edge_m is not None and self.edge_m - span / 2 < .025 and span > .032 and drag < 1:
            yield 'edge'
        else:
            yield 'rim'


@dataclass
class PinchPlan:
    strategy: str
    fingers: tuple[str, str]
    rotation: np.ndarray
    # palm position, actuator map, transition duration
    stages: list[tuple[np.ndarray, dict[int, float], float]]


class PinchWorld(VerificationWorld):
    def __init__(self, hand, obj, support):
        self.support = support
        super().__init__(hand, obj, config=SimCheckConfig(dt=.001))

    def _add_support(self, spec, sup_z):
        s = self.support
        x = s.axis
        origin = self.obj.world_pos.copy()
        origin[2] = sup_z
        quat = _quat_from_mat_wxyz(np.column_stack((x, np.cross(Z, x), Z)))
        edge = s.edge_m if s.edge_m is not None else .2
        spec.worldbody.add_geom(name='_grasp_support', type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[.2, .25, .02], pos=origin + (edge - .2)*x - .02*Z, quat=quat,
                                friction=[s.friction, .001, .0001], rgba=[.46, .34, .22, 1])
        if s.wall_m is not None:
            spec.worldbody.add_geom(name='_stop', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.01, .2, .008],
                                    pos=origin - (s.wall_m + .01)*x + .008*Z, quat=quat)

    def contacts(self, data):
        fingers = set()
        for ct in data.contact:
            a, b = ct.geom
            if b in self.obj_geom_ids:
                a, b = b, a
            if a in self.obj_geom_ids and ct.efc_address >= 0 and data.efc_force[ct.efc_address] > 0:
                fingers.add(self.body_to_finger.get(self.mj_model.geom_bodyid[b]))
        return fingers


class PinchRun:
    """A fresh run resets the world. Checkpoints include the interpolation clock and MuJoCo warm start."""
    def __init__(self, model, world, plan):
        self.world, self.plan = world, plan
        m = world.mj_model
        d = self.data = mujoco.MjData(m)
        p, ctrl, _ = plan.stages[0]
        q = world.hand.ctrl_to_qpos(model, model.qpos0, ctrl)
        for name, adr in world.jnt_name_to_qadr.items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j >= 0:
                d.qpos[adr] = q[model.jnt_qposadr[j]]
        _set_free_root_for_palm(m, d, world.hand_free_qadr, world.palm_bid, p, plan.rotation)
        d.mocap_pos[world.mocap_id] = p
        d.mocap_quat[world.mocap_id] = _quat_from_mat_wxyz(plan.rotation)
        self.targets = []
        for pos, controls, duration in plan.stages:
            u = np.zeros(m.nu)
            for aid, target in controls.items():
                u[world.act_id_map[aid]] = target
            self.targets.append((pos, u, round(duration/m.opt.timestep)))
        d.ctrl[:] = self.targets[0][1]
        mujoco.mj_forward(m, d)
        self.stage = 0
        self.tick = 0
        self.minimum_lift = np.inf
        self.held = 0

    def checkpoint(self):
        m = self.world.mj_model
        flags = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(m, flags))
        mujoco.mj_getState(m, self.data, state, flags)
        return self.stage, self.tick, self.minimum_lift, self.held, state

    def restore(self, checkpoint):
        self.stage, self.tick, self.minimum_lift, self.held, state = checkpoint
        mujoco.mj_setState(self.world.mj_model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.world.mj_model, self.data)

    def step(self):
        a, b, _ = self.targets[max(0, self.stage-1)]
        p, u, n = self.targets[self.stage]
        self.tick += 1
        s = self.tick/n
        s = s*s*(3-2*s)
        self.data.mocap_pos[self.world.mocap_id] = a+s*(p-a)
        self.data.ctrl[:] = b+s*(u-b)
        mujoco.mj_step(self.world.mj_model, self.data)
        if self.stage == len(self.targets)-1:
            w = self.world
            self.minimum_lift = min(self.minimum_lift, self.data.xpos[w.obj_bid, 2] - w.obj.world_pos[2])
            if set(self.plan.fingers) <= w.contacts(self.data):
                self.held += 1
        if self.tick == n:
            self.stage += 1
            self.tick = 0

    def execute(self, frame=None):
        w, d = self.world, self.data
        while self.stage < len(self.targets):
            self.step()
            if frame:
                frame(w.mj_model, d)
        fraction = self.held/self.targets[-1][2]
        return dict(passed=bool(self.minimum_lift > .055 and fraction >= .9),
                    lift_m=float(self.minimum_lift), contact_fraction=fraction)

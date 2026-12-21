"""Model-level geometry in plain MuJoCo: object/world composition, states, geom meshes and sampling."""
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from ars.base.contracts.scene.config import implicit_ground_height

from ars.agent_workflows_verified.scene_tools.lib import xyzw_to_wxyz
from ars.world.assets.mjcf.surface import geom_local_mesh, geom_world_mesh, inside_geom, is_collision, is_visual, sample_geoms

HINGE, SLIDE, FREE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_FREE)
BALL = int(mujoco.mjtJoint.mjJNT_BALL)
QPOS_SIZE, DOF_SIZE = {FREE: 7, BALL: 4, HINGE: 1, SLIDE: 1}, {FREE: 6, BALL: 3, HINGE: 1, SLIDE: 1}
G = mujoco.mjtGeom


def load_spec(entry):
    spec = mujoco.MjSpec.from_file(str(entry))
    base = Path(entry).parent
    for key in ("meshdir", "texturedir"):  # make asset paths survive attachment into another spec
        value = getattr(spec, key) or ""
        if not Path(value).is_absolute():
            setattr(spec, key, str((base / value).resolve()))
    return spec


class ObjectModel:
    """One object compiled alone in its own frame, with its closed and open joint values."""

    def __init__(self, obj):
        self.obj = obj
        self.model = load_spec(obj.entry).compile()
        m = self.model
        home = obj.semantics.get("home")
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, home) if home else -1
        self.closed_qpos = m.key_qpos[key].copy() if key >= 0 else m.qpos0.copy()
        self.joints = []
        for j in range(m.njnt):
            if m.jnt_type[j] not in (HINGE, SLIDE):
                continue
            adr = m.jnt_qposadr[j]
            closed = float(self.closed_qpos[adr])
            lo, hi = (float(x) for x in m.jnt_range[j]) if m.jnt_limited[j] else (None, None)
            opened = None if lo is None else (hi if abs(hi - closed) >= abs(lo - closed) else lo)
            self.joints.append({"name": m.joint(j).name, "id": j, "type": int(m.jnt_type[j]), "adr": int(adr),
                                "body": m.body(m.jnt_bodyid[j]).name, "body_id": int(m.jnt_bodyid[j]),
                                "closed": closed, "open": opened, "range": (lo, hi), "limited": bool(m.jnt_limited[j])})

    def subtree(self, body_id):
        m = self.model
        ids, changed = {body_id}, True
        while changed:
            changed = False
            for b in range(m.nbody):
                if b not in ids and m.body_parentid[b] in ids and b != 0:
                    ids.add(b)
                    changed = True
        return ids

    def state(self, which="closed", override=None):
        """qpos with every hinge/slide joint closed or open; override maps joint name -> value."""
        q = self.closed_qpos.copy()
        for j in self.joints:
            if which == "open" and j["open"] is not None:
                q[j["adr"]] = j["open"]
            if override and j["name"] in override:
                q[j["adr"]] = override[j["name"]]
        return q


def geom_volume(m, g):
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_BOX:
        return float(8 * s[0] * s[1] * s[2])
    if t == G.mjGEOM_SPHERE:
        return float(4 / 3 * np.pi * s[0] ** 3)
    if t == G.mjGEOM_CYLINDER:
        return float(np.pi * s[0] ** 2 * 2 * s[1])
    if t == G.mjGEOM_CAPSULE:
        return float(np.pi * s[0] ** 2 * 2 * s[1] + 4 / 3 * np.pi * s[0] ** 3)
    if t == G.mjGEOM_ELLIPSOID:
        return float(4 / 3 * np.pi * s[0] * s[1] * s[2])
    if t == G.mjGEOM_MESH:
        import trimesh
        v, f = geom_local_mesh(m, g)
        return float(trimesh.Trimesh(v, f, process=False).convex_hull.volume)
    return 0.0


def build_world(ctx, objects=None, ground=True, robots=()):
    """All (or given) objects at their scene poses, optional ground plane and robots (scene_robots), compiled.

    Parent-child contact filtering is disabled so self-collision is visible.
    """
    model = world_spec(ctx, objects, ground, robots).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    return model


def world_spec(ctx, objects=None, ground=True, robots=()):
    """The MjSpec build_world compiles: objects and robots attached at their scene poses with prefix "<name>/"."""
    world = mujoco.MjSpec()
    height = implicit_ground_height(ctx.scene)
    if ground and height is not None:
        world.worldbody.add_geom(name="recon_ground", type=G.mjGEOM_PLANE, size=[0, 0, 1],
                                 pos=[0, 0, height])
    for obj in [*(objects if objects is not None else ctx.objects), *robots]:
        frame = world.worldbody.add_frame(pos=[float(x) for x in obj.position], quat=xyzw_to_wxyz([float(x) for x in obj.quaternion]))
        world.attach(load_spec(obj.entry), frame=frame, prefix=f"{obj.name}/")
    return world


def scene_robots(ctx):
    """The scene's robots (scene.json `robots`) with their pack entry MJCF, pose, home keyframe and initial_joints."""
    from ars.base.contracts.scene.repo import resolve_reference
    from ars.agent_workflows_verified.scene_tools.workspace import load_json
    out = []
    for item in ctx.scene.get("robots") or []:
        root = ctx.ws.scene_json.parent
        pack = resolve_reference(root, item["pack"])
        manifest = load_json(pack)
        out.append(SimpleNamespace(name=item["name"], entry=resolve_reference(root, item["source_root"]) / manifest["entry"],
                                   position=item["position"], quaternion=item["quaternion"],
                                   home=load_json(pack.parent / manifest["semantics"]).get("home"),
                                   initial_joints=item.get("initial_joints") or {},
                                   initial_ctrl=item.get("initial_ctrl") or {}))
    return out


def driven_joints(m, actuators):
    """Joint ids the given actuators move: their joint or tendon transmission, plus joints coupled to those by active
    joint equalities (mimic fingers)."""
    out = set()
    for a in actuators:
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            out.add(int(m.actuator_trnid[a, 0]))
        elif m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            t = int(m.actuator_trnid[a, 0])
            out |= {int(m.wrap_objid[w]) for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
                    if m.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT}
    while True:
        more = {int(j) for eq in range(m.neq) if m.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[eq]
                for j in (m.eq_obj1id[eq], m.eq_obj2id[eq]) if j >= 0 and ({int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])} & out)} - out
        if not more:
            return out
        out |= more


def held_drift(start, end, links):
    """Drift of an object in the frame of the robot link it moved least against (the link holding it): `start`/`end`
    are its (rotation, position) before and after the settle, `links` maps link name -> (start, end) poses. Returns
    {"by", "displacement_m", "rotation_deg"} or None without links. A held object creeping in its grip moves with the
    hand; one slipping out moves away from every link."""
    best = None
    for name, (l0, l1) in links.items():
        r0, p0 = l0[0].T @ start[0], l0[0].T @ (start[1] - l0[1])
        r1, p1 = l1[0].T @ end[0], l1[0].T @ (end[1] - l1[1])
        disp = float(np.linalg.norm(p1 - p0))
        if not np.isfinite(disp):
            continue
        rot = float(np.degrees(np.arccos(np.clip((np.trace(r0.T @ r1) - 1) / 2, -1.0, 1.0))))
        if best is None or disp < best["displacement_m"]:
            best = {"by": name, "displacement_m": disp, "rotation_deg": rot}
    return best


class RobotHold:
    """Scene robots fixed at their start pose in a build_world model: hinge, slide and ball joints at the home keyframe
    plus initial_joints (absolute qpos), free joints where the scene places them. Their dofs get a large armature, so
    contacts and gravity barely move them within a step, and `apply` writes the pose back after each step. The joints
    an `initial_ctrl` actuator drives (a gripper closed on an object the robot starts holding) are not held: they start
    at the same pose and their actuators act with that input, so the grasp holds the object by contact as in ARS."""
    ARMATURE = 1e6

    def __init__(self, m, robots):
        from ars.base.contracts.scene.initial_state import initial_keyframe
        qpos, released, self.ctrl = m.qpos0.copy(), set(), {}
        for robot in robots:
            alone = load_spec(robot.entry).compile()
            initial_ctrl = getattr(robot, "initial_ctrl", None) or {}
            start = initial_keyframe(alone, robot.home, robot.initial_joints, initial_ctrl)
            for j in range(alone.njnt):
                if alone.jnt_type[j] != FREE and alone.joint(j).name:
                    a, w = alone.jnt_qposadr[j], m.jnt_qposadr[m.joint(f"{robot.name}/{alone.joint(j).name}").id]
                    size = QPOS_SIZE[int(alone.jnt_type[j])]
                    qpos[w:w + size] = start.qpos[a:a + size]
            for a in range(alone.nu):
                self.ctrl[m.actuator(f"{robot.name}/{alone.actuator(a).name}").id] = float(start.ctrl[a])
            if initial_ctrl:
                actuators = [m.actuator(f"{robot.name}/{name}").id for name in initial_ctrl]
                released |= driven_joints(m, actuators)
        self.ctrl_ids = np.array(sorted(self.ctrl), dtype=int)
        self.ctrl_values = np.array([self.ctrl[a] for a in self.ctrl_ids], dtype=float)
        prefixes = tuple(f"{robot.name}/" for robot in robots)
        self.bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(prefixes)}
        self.released = sorted(released)
        self.released_adr = np.array([m.jnt_qposadr[j] + k for j in self.released for k in range(QPOS_SIZE[int(m.jnt_type[j])])], dtype=int)
        self.released_values = qpos[self.released_adr]
        joints = [j for j in range(m.njnt) if m.jnt_bodyid[j] in self.bodies and j not in released]
        self.qpos = np.array([m.jnt_qposadr[j] + k for j in joints for k in range(QPOS_SIZE[int(m.jnt_type[j])])], dtype=int)
        self.dofs = np.array([m.jnt_dofadr[j] + k for j in joints for k in range(DOF_SIZE[int(m.jnt_type[j])])], dtype=int)
        self.values = qpos[self.qpos]
        m.dof_armature[self.dofs] += self.ARMATURE
        mujoco.mj_setConst(m, mujoco.MjData(m))  # the step reads armature through the derived constants (dof_M0)

    def apply(self, d):
        d.qpos[self.qpos] = self.values
        d.qvel[self.dofs] = 0.0
        if len(self.ctrl_ids):
            d.ctrl[self.ctrl_ids] = self.ctrl_values

    def start(self, d):
        """The start pose of the released (actuated) joints; `Scene.set_state` calls it once after a reset."""
        d.qpos[self.released_adr] = self.released_values


class WorldIndex:
    """Name lookups for one object inside a composed world."""

    def __init__(self, model, obj):
        self.m, self.prefix = model, f"{obj.name}/"
        self.bodies = {model.body(b).name[len(self.prefix):]: b for b in range(model.nbody) if model.body(b).name.startswith(self.prefix)}
        self.geoms = {model.geom(g).name[len(self.prefix):]: g for g in range(model.ngeom) if model.geom(g).name.startswith(self.prefix)}
        self.geom_ids = [g for g in range(model.ngeom) if model.geom_bodyid[g] in set(self.bodies.values())]
        self.joints = {model.joint(j).name[len(self.prefix):]: j for j in range(model.njnt) if model.joint(j).name.startswith(self.prefix)}

    def set_state(self, d, om, qpos_local):
        """Copy an ObjectModel qpos (hinge/slide values) into the world qpos."""
        for j in om.joints:
            d.qpos[self.m.jnt_qposadr[self.joints[j["name"]]]] = qpos_local[j["adr"]]

    def subtree_geoms(self, body_name):
        root = self.bodies[body_name]
        ids, changed = {root}, True
        while changed:
            changed = False
            for b in self.bodies.values():
                if b not in ids and self.m.body_parentid[b] in ids:
                    ids.add(b)
                    changed = True
        return [g for g in self.geom_ids if self.m.geom_bodyid[g] in ids], ids


def body_aabb_in_frame(m, d, geoms, R, p):
    """AABB, in the frame (R, p), of the given geoms' tessellated vertices."""
    pts = [geom_world_mesh(m, d, g)[0] for g in geoms if geom_world_mesh(m, d, g) is not None]
    if not pts:
        return None
    local = (np.concatenate(pts) - p) @ R
    return local.min(0), local.max(0)


def world_aabb(m, d, geoms):
    pts = [geom_world_mesh(m, d, g)[0] for g in geoms if geom_world_mesh(m, d, g) is not None]
    if not pts:
        return None
    allp = np.concatenate(pts)
    return allp.min(0), allp.max(0)

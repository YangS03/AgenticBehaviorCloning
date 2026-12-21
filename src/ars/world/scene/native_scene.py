"""A plain MuJoCo copy of a scene for planning in scripts: ``native_scene(scene) -> NativeScene``.

Use it for kinematics, reach, clearance and collision-free path search (mujoco, mink). It is not a dynamics
reference: ARS steps the scene with Newton's MuJoCo solver (MuJoCo-Warp on CUDA), whose contacts differ from MuJoCo C,
so grasp holding, Goals and trial results come only from ARS (agent_workflows_verified/refs/motion.md#native-mujoco-planning).

The model is built the way ARS builds the scene: packs prepared by RobotManager (ARS overrides, free-body condim and
angular friction, initial joints, attachments), each attached at its pose with prefix "<instance>/", the scene's
ground, statics and free boxes, behaviour equalities and drives, and the scene's solver settings with the ARS contact
defaults (world.physics.core.assembly). Reading the scene never writes it; prepared packs go to the ARS model cache.
Not carried over: behaviour scripts, scene rules, axial constraints, cloth/soft/rod/particle entities, cameras.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ars.base.contracts.physics.mechanisms import RUNTIME_TYPES, NativeMechanisms, add_behavior_constraints, add_behavior_drives
from ars.base.contracts.scene.solver import FREE_ANGULAR_FRICTION, FREE_CONTACT_DIM
from ars.world.physics.core.assembly import _mujoco_options, multiccd_enabled, mujoco_contact_defaults, speculative_enabled

MUJOCO_ANGULAR_FRICTION = (.005, .0001)  # MuJoCo's geom default, for static shapes and the ground
GROUND_HALF_SIZE = 50.


def _wxyz(q):
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def _key(instance, label):
    """(instance, leaf) of an ARS or native name: '<instance>/.../<leaf>' or a bare leaf under ``instance``."""
    head, _, rest = str(label).partition('/')
    if instance is None:
        instance, rest = (head, rest) if rest else ('', head)
    elif head == instance and rest:
        pass
    else:
        rest = str(label)
    return instance, rest.rsplit('/', 1)[-1].replace('-', '_')


def _spec(xml):
    spec = mujoco.MjSpec.from_file(str(xml))
    base = Path(xml).parent
    for key in ('meshdir', 'texturedir'):  # asset paths must survive attachment into the scene spec
        value = getattr(spec, key) or ''
        if not Path(value).is_absolute():
            setattr(spec, key, str((base / value).resolve()))
    return spec


def _cache(cache):
    from ars.base.records.artifacts import artifact_home, checked_root
    if cache is None:
        cache = os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache'
    path = checked_root(cache)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _enum(kind, prefix, value):
    return int(getattr(kind, prefix + value.upper()))


@dataclass
class NativeScene:
    """model/data: the MuJoCo scene; one ARS control step is ``substeps`` x ``mujoco.mj_step``."""
    model: mujoco.MjModel
    data: mujoco.MjData
    substeps: int
    control_hz: float
    skipped: list = field(default_factory=list)  # scene parts with no native copy
    mechanisms: object = None  # NativeMechanisms: detents, ratchets and locks, run after every control step

    def __post_init__(self):
        m = self.model
        self._joints = {_key(None, m.joint(j).name): j for j in range(m.njnt)}
        self._bodies = {_key(None, m.body(b).name): b for b in range(1, m.nbody)}
        self._actuators = {_key(None, m.actuator(a).name): a for a in range(m.nu)}
        self._free = {int(m.jnt_bodyid[j]): j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}

    def body(self, label):
        """Native body id of an ARS body label ('<instance>/.../<body>'), or None."""
        return self._bodies.get(_key(None, label))

    def sync(self, *states):
        """Copy ARS positions into ``data`` and run mj_forward; returns what was set and what found no match.

        Each state is the ars_state result (joints, robots, free_bodies/bodies) or a published state / recorded
        episode sample (body_names, body_q, joint_q, model_robots, articulations); pass several to merge them
        (e.g. ars_state() and ars_state(entity=<object>)). Joint coordinates and free-body poses (xyzw, converted
        to MuJoCo's wxyz) are copied, robot inputs go to ctrl; velocities are set to zero.
        """
        m, d = self.model, self.data
        done = dict(joints=0, free_bodies=0, ctrl=0, unmatched=[])

        def joint(instance, label, value):
            j = self._joints.get(_key(instance, label))
            if j is None:
                done['unmatched'].append(f'{instance}/{label}' if instance else label)
            elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                pose(int(m.jnt_bodyid[j]), value)
            elif np.ndim(value) == 0:
                d.qpos[m.jnt_qposadr[j]] = float(value)
                done['joints'] += 1

        def pose(body, value):
            j = self._free.get(body)
            if j is None:
                return False
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 7] = [*map(float, value[:3]), *_wxyz(value[3:7])]
            done['free_bodies'] += 1
            return True

        def ctrl(instance, inputs):
            for name, value in (inputs or {}).items():
                a = self._actuators.get(_key(instance, name))
                if a is None:
                    done['unmatched'].append(f'{instance}/{name}')
                else:
                    d.ctrl[a] = float(value)
                    done['ctrl'] += 1

        for state in states:
            joint_q = state.get('joint_q') or []
            for robot in state.get('model_robots') or []:
                for name, index in (robot.get('coordinates') or {}).items():
                    joint(robot['instance'], name, joint_q[index])
                ctrl(robot['instance'], robot.get('inputs'))
            for entity in (state.get('articulations') or {}).get('entities', []):
                for j in entity.get('joints', []):
                    if j.get('q_count') == 1:
                        joint(entity['entity_id'], j['label'], joint_q[j['q_start']])
            for name, q in zip(state.get('body_names') or [], state.get('body_q') or []):
                b = self.body(name)
                if b is not None:
                    pose(b, q)
            for entity, values in (state.get('joints') or {}).items():  # ars_state
                for label, value in values.items():
                    joint(entity, label, value)
            for robot in state.get('robots') or []:
                ctrl(robot['instance'], robot.get('inputs'))
            for name, value in {**(state.get('bodies') or {}), **(state.get('free_bodies') or {})}.items():
                b = self.body(name)
                if b is not None:
                    pose(b, value['pose'] if isinstance(value, dict) else value)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        return done

    def control_step(self, steps=1):
        """Advance ``steps`` ARS control steps (substeps x mj_step each) with the current ctrl; behaviour mechanisms
        (detents, ratchets, locks) update after each control step as in ARS."""
        for _ in range(steps):
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
            if self.mechanisms is not None:
                self.mechanisms(self.data)


def native_scene(scene, *, cache=None):
    """Compile ``scene`` (a scene directory with scene.json, or a scene file) to a NativeScene at its initial state."""
    from ars.base.project.loading import load_project
    from ars.world.robots.adapters.verified import scene_with_verified_options
    from ars.world.robots.manager import build_manager, compose_attachment
    path = Path(scene)
    path = path / 'scene.json' if path.is_dir() else path
    cache = _cache(cache)
    config, _ = load_project(path)
    if config.model_robots:
        config = scene_with_verified_options(config, cache)
    if config.solver != 'mujoco':
        raise ValueError(f'native_scene needs a MuJoCo scene (solver is {config.solver})')
    skipped = [f'{kind}: {len(rows)}' for kind, rows in (
        ('cloths', config.cloths), ('softs', config.softs), ('rods', config.rods), ('robots (procedural)', config.robots),
        ('axial constraints', config.constraints), ('scene rules', config.rules)) if rows]
    world = mujoco.MjSpec()
    world.option.cone = _enum(mujoco.mjtCone, 'mjCONE_', _mujoco_options(config.solver_options)['cone'])
    world.option.impratio = float(_mujoco_options(config.solver_options)['impratio'])
    world.option.integrator = _enum(mujoco.mjtIntegrator, 'mjINT_', config.mujoco_integrator)  # no attach conflicts
    if config.implicit_ground:
        world.worldbody.add_geom(name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, config.ground_height],
                                 size=[GROUND_HALF_SIZE, GROUND_HALF_SIZE, 1],
                                 friction=[config.ground_friction, *MUJOCO_ANGULAR_FRICTION])
    kinds = {'box': mujoco.mjtGeom.mjGEOM_BOX, 'sphere': mujoco.mjtGeom.mjGEOM_SPHERE, 'cylinder': mujoco.mjtGeom.mjGEOM_CYLINDER}
    for s in config.statics:
        size = {'box': s.half_extents, 'sphere': (s.radius, 0, 0), 'cylinder': (s.radius, s.half_height, 0)}.get(s.kind, s.half_extents)
        world.worldbody.add_geom(name=s.name, type=kinds.get(s.kind, kinds['box']), pos=list(s.position), quat=_wxyz(s.quaternion),
                                 size=list(size), friction=[s.friction, *MUJOCO_ANGULAR_FRICTION])
        if s.contact_ke is not None or s.contact_kd is not None:
            skipped.append(f'static {s.name}: contact_ke/kd (native keeps the default contact)')
    for b in config.bodies:
        body = world.worldbody.add_body(name=b.name, pos=list(b.position), quat=_wxyz(b.quaternion))
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(b.half_extents), density=b.density,
                      friction=[b.friction, *FREE_ANGULAR_FRICTION], condim=FREE_CONTACT_DIM)
    managers, initial = {}, []
    for passive, instances in ((False, config.model_robots), (True, config.objects)):
        for instance in instances:
            manager = build_manager(managers, instance.source_root, cache)
            prepared = manager.prepare(instance.pack, instance.pack_sha256, passive=passive,
                                       initial_joints=instance.initial_joints, base_mode=instance.base,
                                       initial_ctrl=getattr(instance, 'initial_ctrl', None),
                                       controller_mode=instance.controller_mode)
            for attachment in instance.attachments:
                prepared = compose_attachment(manager, managers, cache, prepared, attachment)
            frame = world.worldbody.add_frame(pos=list(instance.position), quat=_wxyz(instance.quaternion))
            world.attach(_spec(prepared.xml), frame=frame, prefix=instance.name + '/')
            initial.append((instance, _spec(prepared.xml).compile(), prepared.ir.semantics.get('home')))
    behavior = config.behavior
    names = dict(joint={_key(None, j.name): j.name for j in world.joints},
                 body={_key(None, b.name): b.name for b in world.bodies if b.name})
    welds = add_behavior_constraints(world, behavior, lambda n: names['joint'][_key(None, n)],
                                     lambda n: names['body'][_key(None, n)]) if behavior is not None else []
    if behavior is not None and behavior.script is not None:
        skipped.append('behaviour script (object states and scripted forces)')
    if config.fluid is not None:
        _ellipsoids(world, config.fluid.ellipsoids)
        if config.fluid.liquids:
            skipped.append(f'fluid liquids: {len(config.fluid.liquids)} (buoyancy is an ARS stage)')
    m = world.compile()
    d = mujoco.MjData(m)
    for instance, alone, home in initial:
        name = instance.name
        key = mujoco.mj_name2id(alone, mujoco.mjtObj.mjOBJ_KEY, home) if home else -1
        qpos = alone.key_qpos[key] if key >= 0 else alone.qpos0
        ctrl = alone.key_ctrl[key] if key >= 0 else None
        for j in range(alone.njnt):
            native = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{name}/{alone.joint(j).name}')
            n = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(alone.jnt_type[j]), 1)
            if native >= 0:
                a, a0 = m.jnt_qposadr[native], alone.jnt_qposadr[j]
                if alone.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    mujoco.mju_mulPose(d.qpos[a:a + 3], d.qpos[a + 3:a + 7],
                                       np.asarray(instance.position), np.asarray(_wxyz(instance.quaternion)),
                                       qpos[a0:a0 + 3], qpos[a0 + 3:a0 + 7])
                else:
                    d.qpos[a:a + n] = qpos[a0:a0 + n]
        for a in range(alone.nu if ctrl is not None else 0):
            native = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{name}/{alone.actuator(a).name}')
            if native >= 0:
                d.ctrl[native] = ctrl[a]
    mujoco.mj_kinematics(m, d)
    mechanisms = None
    if behavior is not None:  # position drives toward the initial value
        native_joint = lambda n: names['joint'][_key(None, n)]
        springs = add_behavior_drives(m, d, behavior, native_joint)
        if behavior.velocity_drives or any(x.type in RUNTIME_TYPES for x in behavior.mechanisms):
            mechanisms = NativeMechanisms(m, d, behavior, springs, native_joint)
    for eq, n1, n2 in welds:  # without relpose a weld keeps body2's initial pose in body1 (as ARS does)
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, eq)
        b1, b2 = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in (n1, n2))
        inverse, pos, quat = np.zeros(4), np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(inverse, d.xquat[b1])
        mujoco.mju_rotVecQuat(pos, d.xpos[b2] - d.xpos[b1], inverse)
        mujoco.mju_mulQuat(quat, inverse, d.xquat[b2])
        m.eq_data[i, 3:10] = [*pos, *quat]
        m.eq_data[i, 11] = 0  # MuJoCo 3.17+: else mj_setConst recomputes the weld pose from qpos0
    _options(m, config)
    mujoco.mj_forward(m, d)
    return NativeScene(m, d, int(config.substeps), float(config.control_hz), skipped, mechanisms)


def _ellipsoids(world, shapes):
    """MuJoCo's ellipsoid fluid model on every geom of the named bodies and objects, as ARS's SolverMuJoCo sets it."""
    for row in shapes:
        for body in world.bodies:
            if body.name == row.entity or body.name.startswith(row.entity + '/'):
                for geom in body.geoms:
                    geom.fluid_ellipsoid = 1.
                    geom.fluid_coefs = list(row.coefficients)


def _options(m, config):
    """The scene's solver settings and the ARS contact defaults, as ARS's SolverMuJoCo applies them on MuJoCo C."""
    m.opt.timestep = 1. / (config.control_hz * config.substeps)
    m.opt.gravity[:] = (0., 0., config.gravity)
    m.opt.integrator = _enum(mujoco.mjtIntegrator, 'mjINT_', config.mujoco_integrator)
    m.opt.iterations = int(config.solver_iterations)
    values = _mujoco_options(config.solver_options)
    m.opt.cone = _enum(mujoco.mjtCone, 'mjCONE_', values['cone'])
    m.opt.impratio = float(values['impratio'])
    if 'solver' in values:
        m.opt.solver = _enum(mujoco.mjtSolver, 'mjSOL_', values['solver'])
    if 'jacobian' in values:
        m.opt.jacobian = _enum(mujoco.mjtJacobian, 'mjJAC_', values['jacobian'])
    for key in ('tolerance', 'ls_tolerance', 'ls_iterations', 'density', 'viscosity'):
        if key in values:
            setattr(m.opt, key, values[key])
    if 'wind' in values:
        m.opt.wind[:] = values['wind']
    options = config.solver_options
    if options is not None and options.noslip_iterations:
        m.opt.noslip_iterations = int(options.noslip_iterations)
        if options.noslip_tolerance is not None:
            m.opt.noslip_tolerance = float(options.noslip_tolerance)
    for name in (options.disable if options is not None else ()):
        m.opt.disableflags |= _enum(mujoco.mjtDisableBit, 'mjDSBL_', name)
    if not multiccd_enabled(options):
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    if speculative_enabled(options, cuda=False):
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
    mujoco_contact_defaults(m, config)

"""Embodiment-generic physical playtests through the existing command owner."""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.app.runtime.session.bus import SimBus
from ars.base.project.loading import load_project
from ars.base.contracts.robots.playtest_config import read_config, quantity
from ars.world.robots.parts.playtest.config import object_parameters, support_box
from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base
from ars.world.robots.parts.playtest.self_collision import SelfCollision
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import InProcessWorker
from ars.world.scene.compiler import compile_scene

from ars.base.contracts.robots.acceptance import (REST_M, REST_DEG, SLIP_M, PEN_M, PLACE_M, LIFT_M,
                                                  healthy)
from ars.world.robots.parts.playtest.reports import SCENARIOS, pack_coverage, write_json

CONTROL_HZ = 100


class Rig:
    def __init__(self, manifest, config, out, device, *, obj=None, render=True, initial=None, base=None, physics_options=None,
                 source_root=None):
        self.config, self.out = config, out
        out.mkdir(parents=True, exist_ok=True)
        self.ctx = ctx = RunContext.create(task_id='robot-playtest', candidate_commit='0' * 40,
                                          root=out / 'run', cache=out.parent / 'cache')
        # source_root: where the model files are read, for a manifest staged away from its pack (timestep.as_composed).
        source = Path(source_root) if source_root is not None else pack_source_root(manifest)
        base = base or [0., 0., 0., 0., 0., 0., 1.]
        robot = dict(name='arm', pack=str(manifest), source_root=str(source),
                     position=base[:3], quaternion=base[3:])
        robot['speed_fraction'] = 1.  # the scenarios' timings assume the pack's full datasheet speed (control stack)
        scene = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=2, solver_iterations=100,
                     contact_gap=0, bodies=[], ground_height=-1, robots=[robot])
        if 'physics_step' in config:
            scene['physics_step'] = config['physics_step']
        if physics_options is not None:
            from ars.world.robots.adapters.verified import scene_options
            scene['ground_height'] = config.get('ground_height', 0.)
            scene['control_hz'] = config.get('control_hz', CONTROL_HZ)
            scene.update(scene_options(physics_options, scene['control_hz']))
            scene.pop('physics_step', None)
        self.object = obj
        if obj:
            directory = ctx.temporary / 'object'
            (directory / 'probe').mkdir(parents=True)
            size = np.asarray(obj['size_m'])
            half = size / 2 if obj['shape'] == 'box' else np.array([size[0], size[1] / 2])
            position, table_half, table_centre = support_box(config, obj)
            xml = directory / 'probe/model.xml'
            xml.write_text('<mujoco model="playtest_object"><worldbody><body name="probe" pos="' +
                           ' '.join(map(str, position)) + '"><freejoint name="root"/><geom name="object" type="' +
                           obj['shape'] + '" size="' + ' '.join(map(str, half)) + '" mass="' + str(obj['mass_kg']) +
                           '" friction=".5 .005 .0001" rgba=".9 .35 .1 1"/></body></worldbody></mujoco>', encoding='utf-8')
            (directory / 'semantics.json').write_text('{}', encoding='utf-8')
            write_json(directory / 'provenance.json', dict(schema='ars.robot-provenance.v1', files={'probe/model.xml': digest(xml)}))
            obj_manifest = directory / 'manifest.json'
            write_json(obj_manifest, dict(schema_version=2, id='playtest-object', source='local_robot', entry='probe/model.xml',
                       semantics='semantics.json', semantics_sha256=digest(directory / 'semantics.json')))
            scene['objects'] = [dict(name='object', pack=str(obj_manifest), pack_sha256=digest(obj_manifest), source_root=str(directory), position=[0, 0, 0])]
            scene['statics'] = [dict(name='table', kind='box', half_extents=table_half, position=table_centre, friction=.5)]
        scene_path = ctx.temporary / 'scene.json'
        write_json(scene_path, scene)
        self.e = compile_scene(load_project(scene_path)[0], device=device, use_cuda_graph=False, cache=ctx.cache)
        self.svc = CommandService(self.e, ctx, realtime=True, recording_policy='operations')
        self.bus = SimBus()
        self.worker = InProcessWorker(self.svc, self.bus, 'playtest')
        self.svc.step_runner = self.worker.loop.paced_step
        self.seq = 0
        from ars.world.physics.probes.inspection import MuJoCoReadback
        self.readback = MuJoCoReadback(self.e)
        self.m = self.readback.mj_model
        self.tcps = [d['tcp'] for d in descriptors(self.e) if d['instance'] == 'arm']
        self.saturation = {}
        self.select(config.get('tcp', 'default' if 'default' in self.tcps or not self.tcps else self.tcps[0]))
        self.names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i) or '' for i in range(self.m.nbody)]
        self.robot_bodies = [i for i, name in enumerate(self.names) if name.startswith('arm_')]
        self.body = next((i for i, name in enumerate(self.names) if name.endswith('_probe')), None)
        self.phase = 'initial'
        self.finite = True
        self.pen = 0.
        self.pen_pair = None
        self.pen_phase = None
        self.self_contacts = set()
        self.contact_penetration = dict(robot_object=0., object_support=0., self_collision=0.)
        self.overflow = dict(events=0, nacon_max=0, nefc_max=0)
        self.max_force = 0.
        self.motions = []
        self.ik_seed = None
        self.recorder = None
        self.sample_callback = None
        self.initial_state_adjustments = []
        if initial:
            applied = {}
            for name, value in initial.items():
                joint = self.kin.local.backend.kin.model.joint(name)
                applied[name] = float(np.clip(value, *joint.range)) if joint.limited else float(value)
                if applied[name] != value:
                    self.initial_state_adjustments.append(dict(joint=name, recorded=value, applied=applied[name]))
            self.call('joint_positions', dict(instance='arm', values=applied))
        # Non-adjacent link overlap measured on the pack's own geometry, whatever its contact filters say.
        native = self.kin.local.backend.kin.model
        self.self_collision = SelfCollision(native, self.live_qpos())
        self.hinges = [(native.joint(j).name, int(native.jnt_qposadr[j])) for j in range(native.njnt)
                       if int(native.jnt_type[j]) in {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}]
        self.self_overlaps = {}
        d = self.data()
        bounds = d.xpos[self.robot_bodies]
        reach = max(.3, float(np.linalg.norm(bounds.max(axis=0) - bounds.min(axis=0))))
        if render:
            from ars.world.robots.parts.playtest.media import Recorder
            from ars.base.contracts.render.camera import Camera, CameraMount, CameraRig
            from ars.world.render.cameras import look_at_matrix, xform_from_matrix
            from ars.world.render.registry import RENDERERS
            self.renderer = RENDERERS['newton_warp'].create(self.e, ctx.temporary)
            lookat = np.array([base[0] + reach / 3, base[1], base[2] + reach / 3])
            focal = 180 / math.tan(math.radians(self.m.vis.global_.fovy) / 2)
            self.views = []
            cameras = []
            for name, azimuth in (('front', 90), ('side', 0)):
                az, el = math.radians(azimuth), math.radians(-20)
                forward = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
                transform = xform_from_matrix(look_at_matrix(lookat - 2.5 * reach * forward, lookat))
                cameras.append(Camera(name, 480, 360, (focal, focal, 239.5, 179.5),
                    CameraMount('world', tuple(map(float, transform[:3])), tuple(map(float, transform[3:])))))
                self.views.append(dict(width=480, height=360, intrinsics=dict(fx=focal, fy=focal, cx=239.5, cy=179.5)))
            self.camera_rig = CameraRig(tuple(cameras))
            self.recorder = Recorder(out, self.render_views)
        self.svc.step_sample = self.observe
        self.observe()
        native = self.kin.local.backend.kin.model
        links = [dict(name=native.body(i).name, mass_kg=float(native.body_mass[i]), com_m=native.body_ipos[i].tolist(),
                      principal_inertia_kg_m2=native.body_inertia[i].tolist(),
                      positive_definite=bool(np.all(native.body_inertia[i] > 0)),
                      triangle_inequality=bool(2 * native.body_inertia[i].max() <= native.body_inertia[i].sum() + 1e-12))
                 for i in range(1, native.nbody) if native.body_mass[i] > 0]
        audit = dict(source=str(manifest), links=links, total_mass_kg=float(native.body_mass.sum()),
                     joints=[dict(name=native.joint(i).name, position_limits=native.jnt_range[i].tolist(),
                                  damping=float(native.dof_damping[native.jnt_dofadr[i]]),
                                  frictionloss=float(native.dof_frictionloss[native.jnt_dofadr[i]]),
                                  armature=float(native.dof_armature[native.jnt_dofadr[i]])) for i in range(native.njnt)],
                     actuators=[dict(name=native.actuator(i).name, control_limits=native.actuator_ctrlrange[i].tolist(),
                                     force_limits=native.actuator_forcerange[i].tolist(),
                                     force_limited=bool(native.actuator_forcelimited[i]), gain=native.actuator_gainprm[i].tolist())
                                for i in range(native.nu)], gravity_compensation=native.body_gravcomp.tolist())
        write_json(out / 'model-audit.json', audit)

    def select(self, tcp):
        """Drive one TCP frame; multi-arm packs have one frame per arm."""
        self.kin = TcpSolver(self.e, 'arm', tcp)
        self.desc = self.kin.description
        self.problem = self.kin.local.problem
        self.ik_seed = None
        self.gripper = (self.desc['channels'].get('gripper', {}).get('actuators') or [None])[0]
        self.actuators = {name: self.kin.binding.actuators[name] for name in [*self.desc['actuators'], self.gripper] if name}
        for name in self.actuators:
            self.saturation.setdefault(name, [])

    def call(self, name, payload):
        self.seq += 1
        response = self.worker.dispatch(dict(kind='command', command=dict(
            schema='ars.command.v1', request_id=f'playtest-{self.seq}', generation=self.e.generation, name=name, payload=payload)))
        if response['status'] != 'APPLIED':
            raise RuntimeError(response)
        return response.get('data')

    def data(self):
        data = self.readback.data()
        if self.readback.cuda:
            native = self.e.solver.mjw_data
            nacon, nefc = int(native.nacon.numpy()[0]), int(native.nefc.numpy().max())
            self.overflow['events'] += int(nacon > native.naconmax or nefc > native.njmax)
            self.overflow['nacon_max'] = max(self.overflow['nacon_max'], nacon)
            self.overflow['nefc_max'] = max(self.overflow['nefc_max'], nefc)
            return data
        warnings = mujoco.mjtWarning
        self.overflow['events'] = sum(int(data.warning[w].number) for w in (warnings.mjWARN_CONTACTFULL, warnings.mjWARN_CNSTRFULL))
        self.overflow['nacon_max'] = max(self.overflow['nacon_max'], int(data.ncon))
        self.overflow['nefc_max'] = max(self.overflow['nefc_max'], int(data.nefc))
        return data

    def observe(self):
        d = self.data()
        self.finite &= bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.actuator_force).all())
        force = 0.
        for i in range(d.ncon):
            contact = d.contact[i]
            b1, b2 = (int(self.m.geom_bodyid[g]) for g in contact.geom)
            if -contact.dist > self.pen:
                self.pen, self.pen_pair = float(-contact.dist), [self.names[b1], self.names[b2]]
                self.pen_phase = self.phase
            if contact.dist < 0 and b1 != b2 and b1 in self.robot_bodies and b2 in self.robot_bodies:
                self.self_contacts.add((self.names[b1], self.names[b2]))
                self.contact_penetration['self_collision'] = max(self.contact_penetration['self_collision'], float(-contact.dist))
            if self.body in (b1, b2):
                kind = 'robot_object' if b1 in self.robot_bodies or b2 in self.robot_bodies else 'object_support'
                self.contact_penetration[kind] = max(self.contact_penetration[kind], float(-contact.dist))
            if self.body in (b1, b2) and (b1 in self.robot_bodies or b2 in self.robot_bodies):
                f6 = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, i, f6)
                force += abs(float(f6[0]))
        self.max_force = max(self.max_force, force)
        q = self.live_qpos()
        depth = self.self_collision.depths(q)
        for k in np.nonzero(depth > 0)[0]:
            if k not in self.self_overlaps or depth[k] > self.self_overlaps[k]['depth_m']:
                self.self_overlaps[k] = dict(self.self_collision.describe(k, depth[k]), phase=self.phase,
                                             joints={name: float(q[adr]) for name, adr in self.hinges})
        for name, index in self.actuators.items():
            if self.m.actuator_forcelimited[index]:
                limit = max(abs(self.m.actuator_forcerange[index]))
                self.saturation[name].append(abs(float(d.actuator_force[index])) / limit)
        if self.recorder:
            self.recorder.capture(float(d.time), self.phase)
        if self.sample_callback:
            self.sample_callback(d, force)
        return d

    def render_views(self):
        from ars.world.render.observation import capture_many
        images, _ = capture_many(self.e, None, self.camera_rig.to_dict(), 0, backend=self.renderer, views=self.views)
        return [images[name]['rgb'] for name in ('front', 'side')]

    def live_qpos(self):
        """Full qpos of the private kinematic model (every bound coordinate) at the live state."""
        return self.kin.local._live_qpos(self.kin.local.backend)

    def settle(self, seconds):
        self.call('step', {'count': round(seconds * self.e.config.control_hz)})

    def tcp(self):
        return np.asarray(pose(self.e, self.desc))

    def joints(self):
        return self.kin.local.measured_joints()

    def measured_joint(self, name):
        return self.kin.local.measured_joints([name])[name]

    def grip(self, closed):
        value = int(closed) if self.config['gripper'].get('kind') == 'suction' else quantity(self.config['gripper']['closed' if closed else 'open'])
        self.call('actuators', dict(instance='arm', values={self.gripper: value}))
        self.settle(2.)

    def move_joints(self, target, seconds=None):
        current = self.joints()
        steps = max(1, math.ceil(max(abs(target[j] - current[j]) for j in target) / .005))
        if seconds is not None:
            steps = max(steps, round(seconds * self.e.config.control_hz))
        result = self.call('robot_motion', dict(instance='arm', tcp=self.desc['tcp'], targets=target,
                           steps=steps, max_step_delta={j: .005 for j in target}))
        self.motions.append(result)
        self.ik_seed = [target[joint] for joint in self.problem.joints]

    def ik(self, position, quaternion):
        """IK for a checklist TCP pose, given in the robot's placement frame (the part's own world in its playtest).

        robot_ik reads targets in its base frame, which is the live chassis body on a moving base, so the pose is
        carried through the world into that frame; on a fixed mount the two frames are the same."""
        local = self.kin.local
        target = tcp_pose_in_base(local.ik_base(), compose_pose(local.binding.mount_pose, [*position, *quaternion]))
        return local.read_kinematics('robot_ik', dict(seed=self.ik_seed, target_pose_in_base=target))

    def move(self, position, quaternion):
        solved = self.ik(position, quaternion)
        self.move_joints(solved['joints'], 1.5)
        self.motions[-1]['ik'] = {k: solved[k] for k in ('within_tolerance', 'residual', 'diagnostics')}
        self.settle(1.)
        return solved

    def snapshot(self):
        d = self.data()
        return d.xpos[self.robot_bodies].copy(), d.xquat[self.robot_bodies].copy()

    def drift(self, initial):
        final = self.snapshot()
        displacement = np.linalg.norm(final[0] - initial[0], axis=1)
        angles = np.degrees(2 * np.arccos(np.clip(abs(np.sum(initial[1] * final[1], axis=1)), 0, 1)))
        return dict(displacement_m=float(displacement.max()), rotation_deg=float(angles.max()))

    def health(self):
        return dict(finite=self.finite, fault=self.e.fault, penetration_m=self.pen, penetration_pair=self.pen_pair,
                    penetration_phase=self.pen_phase,
                    initial_state_adjustments=self.initial_state_adjustments,
                    contact_penetration_m=self.contact_penetration,
                    self_collision_pairs=sorted(self.self_contacts),
                    self_collision=dict(self.self_collision.summary(),
                                        max_depth_m=max((r['depth_m'] for r in self.self_overlaps.values()), default=0.),
                                        pairs=sorted(self.self_overlaps.values(), key=lambda r: -r['depth_m'])[:20]),
                    overflow=self.overflow, max_contact_force_N=self.max_force,
                    saturation={name: dict(peak_ratio=max(values), fraction=float(np.mean(np.asarray(values) >= .999)))
                                if values else dict(peak_ratio=None, fraction=None) for name, values in self.saturation.items()})

    def close(self):
        if self.recorder:
            self.recorder.close()
            self.renderer.close()
        self.svc.close(); self.bus.close(); self.e.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run(manifest, out, *, device='cpu', scenarios=None, rollout=None, render=True, dt=None):
    from ars.world.robots.adapters.verified import support_timestep
    from ars.world.robots.parts.playtest import scenarios as playtest_scenarios
    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    config_path = manifest.with_name('playtest.json')
    config = read_config(config_path) if config_path.exists() else {}
    step = support_timestep(manifest.parent) if dt is None else dt
    period = 1 / CONTROL_HZ
    substeps = round(period / step) if 0 < step <= period else 0
    if not substeps or substeps % 2 or not math.isclose(substeps * step, period):
        raise ValueError('dt must divide the control period into an even number of substeps')
    config['physics_step'] = dict(substeps=substeps, reason='robot playtest',
                                  source='pack verification' if dt is None else '--dt')
    selected = list(scenarios or SCENARIOS[:-1])
    if rollout and 'rollout' not in selected:
        selected.append('rollout')
    result = dict(tags=['structure'], schema='ars.robot-playtest.v1', manifest=str(manifest), device=device, dt_s=period / substeps,
                  manifest_sha256=digest(manifest), config_sha256=digest(config_path) if config_path.exists() else None, scenarios={},
                  thresholds=dict(rest_m=REST_M, rest_deg=REST_DEG, slip_m=SLIP_M, penetration_m=PEN_M,
                                  place_m=PLACE_M))
    out.mkdir(parents=True, exist_ok=True)
    result['collision_coverage'] = pack_coverage(manifest, out.parent / 'cache')
    for scenario in selected:
        if scenario == 'rollout':
            from ars.world.robots.parts.playtest.rollout import run_rollout
            metrics = run_rollout(manifest, config, out / scenario, device, Path(rollout), rig_type=Rig, render=render)
        else:
            metrics = getattr(playtest_scenarios, scenario)(manifest, config, out / scenario, device, rig_type=Rig, render=render)
        result['scenarios'][scenario] = metrics
        write_json(out / 'metrics.json', result)
        print('PLAYTEST ' + json.dumps(dict(scenario=scenario, passed=metrics.get('passed'), output=str(out / scenario))), flush=True)
    verdicts = [item['passed'] for item in result['scenarios'].values() if 'passed' in item]
    result['passed'] = all(verdicts) if verdicts else None
    write_json(out / 'metrics.json', result)
    return result

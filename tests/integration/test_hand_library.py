"""Dexterous hand packs (`content/robots/hands/*`, part role `hand`): the per-pack physics checklist, measured.

Each hand loads through RobotManager and the ARS scene compiler, holds its home pose (drift is recorded, not judged:
robot-packs policy), moves every actuator through its control range with gravity off, and grasps its test object
(part.json `grasp.object`) by contact and friction only: a gantry of three position-servoed slides carries the hand
along `approach_in_palm` (default the palm normal) to the upright cylinder standing on a pedestal of its own footprint,
the closed synergy (`grasp.closed_ctrl`) wraps it, and the gantry lifts LIFT_M. A left hand grasps in the mirror image
of the right-hand rig (PALM_IN_WORLD_LEFT). Thresholds are the shared playtest bounds (ars.base.contracts.robots.acceptance); nothing is
welded to the hand.
ARS_HAND_CHECKLIST_OUT writes the measured values as JSON."""
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.robots.acceptance import LIFT_M, PEN_M, SLIP_M

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'third_party/mujoco_menagerie'
HANDS = sorted(p.parent for p in (ROOT / 'content/robots/hands').rglob('part.json')
               if 'hand' in json.loads(p.read_text(encoding='utf-8'))['roles'])
SWEEP_S, HOLD_S = 1.0, 2.0
# Grasp case retired per hand (load/hold/sweep/curl still checked); exit condition in the known gap.
GRASP_RETIRED = {'tetheria-aero-hand-open-right': 'KG-ROB-041'}
# Gantry: designed test rig, stiff enough that its own sag under a 4.3 kg hand stays below 1 mm.
GANTRY_KP, BACKOFF_M = 50000., 0.04
STAGES_S = dict(settle=.3, approach=.5, close=2., squeeze=.6, lift=1., hold=1.)
# Palm pose of the grasp: palm normal (+Z) along world +X towards the object, fingers (+X) along world +Y.
PALM_IN_WORLD = Rotation.from_matrix(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
# A left hand (thumb tip on palm +Y at home) gets the mirror image of the same rig, so its thumb also hangs below the
# palm (world -Z) as a right hand's does: fingers along world -Y.
PALM_IN_WORLD_LEFT = Rotation.from_matrix(np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]]))


def palm_in_world(part, home_model):
    """PALM_IN_WORLD, or its mirror for a hand whose home thumb tip lies on the palm frame's +Y side."""
    thumb = next((f['site'] for f in part['exposes']['tcp_frames'] if f['id'] == 'thumb_tip'), None)
    if thumb is None:
        return PALM_IN_WORLD
    data = home_state(home_model)
    palm = home_model.site('palm').id
    side = data.site_xmat[palm].reshape(3, 3).T @ (data.site_xpos[home_model.site(thumb).id] - data.site_xpos[palm])
    return PALM_IN_WORLD_LEFT if side[1] > 0 else PALM_IN_WORLD


def prepared(pack, cache):
    from ars.world.robots.parts.compose import prepare_pack
    return prepare_pack(pack, source_root=MODELS, cache_root=Path(cache), reference_assets=True)


def standalone_root(xml):
    """The prepared model as an element tree with absolute asset paths and no keyframes."""
    root = ET.parse(xml).getroot()
    compiler = root.find('compiler')
    options = {} if compiler is None else compiler.attrib
    for node in (root.find('asset') if root.find('asset') is not None else []):
        if 'file' in node.attrib:
            folder = options.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
            node.set('file', str((Path(xml).parent / folder / node.get('file')).resolve()))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None); compiler.attrib.pop('texturedir', None)
    for keys in root.findall('keyframe'):
        root.remove(keys)
    return root


def home_state(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    return data


def contact_depth(model, data, bodies=None):
    depth = 0.
    for c in data.contact[:data.ncon]:
        if bodies is None or {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} & bodies:
            depth = max(depth, -float(c.dist))
    return depth


def hold(model):
    """Home pose under gravity for HOLD_S: largest body drift (m) and contact depth."""
    data = home_state(model)
    start = data.xpos.copy()
    depth = 0.
    for _ in range(int(HOLD_S / model.opt.timestep)):
        mujoco.mj_step(model, data); depth = max(depth, contact_depth(model, data))
    return dict(drift_m=float(np.linalg.norm(data.xpos - start, axis=1).max()), contact_depth_m=depth,
                finite=bool(np.isfinite(data.qpos).all()))


def sweep(model, contact=True):
    """Each actuator alone to its range ends, gravity off: the fraction of the reachable commanded travel its joint or
    tendon covered (1 = the control range clipped to the joint or tendon limits). contact=False measures the drive
    alone; with contacts, neighbouring fingers may block a spread (abduction) joint."""
    model.opt.gravity[:] = 0
    flags = model.opt.disableflags
    if not contact:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    rows = {}
    for a in range(model.nu):
        trn, target = int(model.actuator_trntype[a]), int(model.actuator_trnid[a][0])
        lo, hi = model.actuator_ctrlrange[a]
        joint = trn == mujoco.mjtTrn.mjTRN_JOINT
        if joint and model.jnt_limited[target]:
            lo, hi = max(lo, model.jnt_range[target][0]), min(hi, model.jnt_range[target][1])
        elif not joint and model.tendon_limited[target]:
            lo, hi = max(lo, model.tendon_range[target][0]), min(hi, model.tendon_range[target][1])
        reached = []
        for end in (lo, hi):
            data = home_state(model)
            data.ctrl[a] = end
            for _ in range(int(SWEEP_S / model.opt.timestep)):
                mujoco.mj_step(model, data)
            reached.append(data.qpos[model.jnt_qposadr[target]] if trn == mujoco.mjtTrn.mjTRN_JOINT else data.ten_length[target])
        rows[model.actuator(a).name] = dict(ctrlrange=model.actuator_ctrlrange[a].tolist(), reachable=[float(lo), float(hi)],
                                            reached=[float(r) for r in reached],
                                            fraction=float((reached[1] - reached[0]) / (hi - lo)))
    model.opt.gravity[:] = (0, 0, -9.81)
    model.opt.disableflags = flags
    return rows


def grasp_rig(xml, part, home_model, candidate=None):
    """The gantry rig XML around the prepared hand model: (xml text, palm-to-mount transform)."""
    obj = part['properties']['grasp.object']['value']
    radius, half = obj['radius_m'], obj['half_height_m']
    data = home_state(home_model)
    palm = home_model.site('palm').id
    palm_rot = Rotation.from_matrix(data.site_xmat[palm].reshape(3, 3))
    offset = np.asarray(obj.get('in_palm_m', [0., 0., radius + 0.005]))
    # Palm pose in the world at the grasp; the hand's world frame is moved so that its palm site lands there.
    object_pos = np.array([0., 0., half])
    palm_world = palm_in_world(part, home_model)
    palm_pos = object_pos - palm_world.apply(offset)
    if candidate:
        wrist = candidate['wrist_pose']
        palm_world = Rotation.from_quat(wrist[3:])
        palm_pos = np.array(wrist[:3])
    mount_rot = palm_world * palm_rot.inv()
    mount_pos = palm_pos - mount_rot.apply(data.site_xpos[palm])
    root = standalone_root(xml)
    world = root.find('worldbody')
    gantry = ET.Element('body', name='rig_gantry', gravcomp='1')
    ET.SubElement(gantry, 'inertial', pos='0 0 0', mass='1', diaginertia='0.01 0.01 0.01')
    for axis, name in zip(('1 0 0', '0 1 0', '0 0 1'), 'xyz'):
        ET.SubElement(gantry, 'joint', name=f'rig_{name}', type='slide', axis=axis, damping='100')
    mount = ET.SubElement(gantry, 'body', name='rig_mount', pos=' '.join(map(str, mount_pos)),
                          quat=' '.join(map(str, np.roll(mount_rot.as_quat(), 1))))
    for body in world.findall('body'):
        world.remove(body); mount.append(body)
    world.append(gantry)
    # A pedestal of the object's footprint: the hand can reach below the object's base without meeting a table.
    ET.SubElement(world, 'geom', name='rig_pedestal', type='box', size=f'{radius} {radius} 0.2', pos='0 0 -0.2', rgba='.6 .6 .55 1',
                  contype='1', conaffinity='1', condim='3')
    target = ET.SubElement(world, 'body', name='rig_object', pos=' '.join(map(str, object_pos)))
    # Some stock packs disable inertia inference. Give the rig's solid cylinder its analytic inertia.
    mass = obj['mass_kg']
    transverse = mass * (3 * radius**2 + (2 * half)**2) / 12
    ET.SubElement(target, 'inertial', pos='0 0 0', mass=str(mass),
                  diaginertia=f'{transverse} {transverse} {mass * radius**2 / 2}')
    ET.SubElement(target, 'freejoint', name='rig_object')
    ET.SubElement(target, 'geom', name='rig_object', type='cylinder', size=f'{radius} {half}', mass=str(obj['mass_kg']),
                  friction=f"{obj.get('friction', 1.0)} 0.005 0.0001", rgba='.2 .5 .9 1',
                  contype='1', conaffinity='1', condim='4', **{k: str(v) for k, v in obj.get('contact', {}).items()})
    actuators = root.find('actuator')
    if actuators is None:
        actuators = ET.SubElement(root, 'actuator')
    for name in 'xyz':
        ET.SubElement(actuators, 'position', name=f'rig_{name}', joint=f'rig_{name}', kp=str(GANTRY_KP), dampratio='1')
    return ET.tostring(root, encoding='unicode')


def grasp(xml, part, home_model, frames=None, candidate=None):
    """Approach, close, lift, hold. Returns the measured lift, slip and contact depth; `frames(model, data, t)` sees
    every step (videos)."""
    if candidate is None and 'in_palm_m' not in part['properties']['grasp.object']['value']:
        from ars.world.robots.grasp import extract_object_geometry, synthesize_grasps
        rig = mujoco.MjModel.from_xml_string(grasp_rig(xml, part, home_model))
        state = mujoco.MjData(rig)
        mujoco.mj_forward(rig, state)
        obj = extract_object_geometry(rig, state, 'rig_object')
        pack = ROOT / part['pack']
        semantics = json.loads((pack / 'semantics.json').read_text(encoding='utf-8'))
        plans = synthesize_grasps(home_model, semantics, obj, hand_model_xml=str(xml),
                                 constraints=dict(num_candidates=20, sim_verify=False, use_cache=False))
        trials = []
        for plan in plans['candidates']:
            trial = grasp(xml, part, home_model, candidate=plan)
            trials.append(trial)
            if trial['finite'] and trial['lift_m'] >= LIFT_M - SLIP_M and trial['slip_m'] <= SLIP_M and trial['contact_depth_m'] <= PEN_M:
                return trial if frames is None else grasp(xml, part, home_model, frames, plan)
        raise AssertionError(f"{pack.name}: no synthesized grasp met lift, slip and penetration bounds: "
                             f"{[(r['lift_m'], r['slip_m'], r['contact_depth_m']) for r in trials]}")
    model = mujoco.MjModel.from_xml_string(grasp_rig(xml, part, home_model, candidate))
    data = mujoco.MjData(model)
    hand = home_state(home_model)
    names = [home_model.joint(j).name for j in range(home_model.njnt)]
    for j, name in enumerate(names):
        data.qpos[model.joint(name).qposadr[0]] = hand.qpos[home_model.jnt_qposadr[j]]
    rig = {n: model.actuator(f'rig_{n}').id for n in 'xyz'}
    slides = {n: model.joint(f'rig_{n}').qposadr[0] for n in 'xyz'}
    hand_act = {home_model.actuator(a).name: model.actuator(home_model.actuator(a).name).id for a in range(home_model.nu)}
    open_ctrl, closed_ctrl = (part['properties'][f'grasp.{k}_ctrl']['value'] for k in ('open', 'closed'))
    obj_spec = part['properties']['grasp.object']['value']
    start = -BACKOFF_M * palm_in_world(part, home_model).apply(obj_spec.get('approach_in_palm', [0., 0., 1.]))
    if candidate:
        start = np.subtract(candidate['pregrasp_wrist_pose'][:3], candidate['wrist_pose'][:3])
        open_ctrl, closed_ctrl = candidate['pregrasp_actuators'], candidate['actuators']
        for name, value in candidate['pregrasp_joints'].items():
            data.qpos[model.joint(name).qposadr[0]] = value
    for i, n in enumerate('xyz'):
        data.qpos[slides[n]] = data.ctrl[rig[n]] = start[i]
    for name, a in hand_act.items():
        data.ctrl[a] = open_ctrl[name]
    mujoco.mj_forward(model, data)
    obj = model.body('rig_object').id
    palm = model.site('palm').id
    hand_bodies = set(range(model.nbody)) - {0, obj}
    dt, t, depth, marks = model.opt.timestep, 0., 0., {}
    for stage, duration in STAGES_S.items():
        steps = max(1, int(round(duration / dt)))
        stage_depth = 0.
        for k in range(steps):
            s = (k + 1) / steps
            if stage == 'approach':
                for i, n in enumerate('xyz'):
                    data.ctrl[rig[n]] = start[i] * (1 - s)
            elif stage == 'close':
                for name, a in hand_act.items():
                    data.ctrl[a] = open_ctrl[name] + s * (closed_ctrl[name] - open_ctrl[name])
            elif stage == 'lift':
                data.ctrl[rig['z']] = LIFT_M * s
            mujoco.mj_step(model, data); t += dt
            stage_depth = max(stage_depth, contact_depth(model, data, {obj}))
            if frames:
                frames(model, data, t)
        R = data.site_xmat[palm].reshape(3, 3)
        depth = max(depth, stage_depth)
        marks[stage] = dict(object_z=float(data.xpos[obj][2]), contact_depth_m=stage_depth,
                            object_in_palm=(R.T @ (data.xpos[obj] - data.site_xpos[palm])).tolist())
    touching = sorted({model.body(int(model.geom_bodyid[g])).name for c in data.contact[:data.ncon]
                       for g in (c.geom1, c.geom2) if obj in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
                       and model.geom_bodyid[g] != obj})
    return dict(lift_m=marks['hold']['object_z'] - marks['squeeze']['object_z'],
                slip_m=float(np.linalg.norm(np.subtract(marks['hold']['object_in_palm'], marks['lift']['object_in_palm']))),
                contact_depth_m=depth, touching=touching, finite=bool(np.isfinite(data.qpos).all()),
                hand_bodies=len(hand_bodies), stages=marks)


def curl(model, pack, part):
    """Closed synergy held from home (gravity off): mean distance (m) of the closed non-thumb fingertips in front of
    their finger bases along the palm normal (palm site +Z). The fingers curl towards the palm face, so it is
    positive; a palm normal measured from a past-closed home (DEX-EE's authored zero) points the other way."""
    spec = json.loads((pack / 'hand.json').read_text(encoding='utf-8'))
    data = home_state(model)
    model.opt.gravity[:] = 0
    for name, value in part['properties']['grasp.closed_ctrl']['value'].items():
        data.ctrl[model.actuator(name).id] = value
    for _ in range(int(HOLD_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
    normal = data.site_xmat[model.site('palm').id].reshape(3, 3)[:, 2]
    ahead = []
    for finger, row in spec['fingers'].items():
        if row.get('thumb'):
            continue
        joint = next(j for j in range(model.njnt) if re.search(row['joints'], model.joint(j).name))
        tip = data.site_xpos[model.site(row.get('tip_site', f'{finger}_tip')).id]
        ahead.append(float((tip - data.xpos[model.jnt_bodyid[joint]]) @ normal))
    return float(np.mean(ahead))


class HandLibraryChecklist(unittest.TestCase):
    metrics = {}

    @classmethod
    def tearDownClass(cls):
        print('HAND_CHECKLIST', json.dumps(cls.metrics), flush=True)
        if os.environ.get('ARS_HAND_CHECKLIST_OUT'):
            Path(os.environ['ARS_HAND_CHECKLIST_OUT']).write_text(json.dumps(cls.metrics, indent=2) + '\n', encoding='utf-8')

    def test_hands_exist(self):
        self.assertGreaterEqual(len(HANDS), 4)

    def test_checklist(self):
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        for pack in HANDS:
            with self.subTest(hand=pack.name), tempfile.TemporaryDirectory() as cache:
                part = json.loads((pack / 'part.json').read_text(encoding='utf-8'))
                ready = prepared(pack, cache)
                model = mujoco.MjModel.from_xml_path(str(ready.xml))
                row = self.metrics.setdefault(pack.name, {})
                # Loads: the ARS scene compiler (CPU) steps it.
                ctx = RunContext.create(task_id='hand-library', candidate_commit='0' * 40)
                manifest = pack / 'manifest.json'
                scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                             contact_gap=0, bodies=[], ground_height=-1,
                             robots=[dict(name='hand', pack=str(manifest),
                                          source_root=str(pack), position=[0, 0, 0.5])])
                path = ctx.temporary / 'scene.json'; path.write_text(json.dumps(scene))
                engine = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
                try:
                    engine.step(100)
                    d = engine.solver.mj_data
                    row['loads'] = dict(steps=100, finite=bool(np.isfinite(d.qpos).all()), fault=engine.fault)
                finally:
                    engine.close()
                self.assertTrue(row['loads']['finite']); self.assertIsNone(row['loads']['fault'])
                row['hold'] = hold(model)
                self.assertTrue(row['hold']['finite'])
                # Drive: each actuator moves its joint or tendon (contacts off); in contact: record only.
                row['sweep'] = sweep(model, contact=False)
                row['sweep_in_contact'] = {n: s['fraction'] for n, s in sweep(model).items()}
                for name, s in row['sweep'].items():
                    self.assertGreater(s['fraction'], .5, f'{pack.name} actuator {name} barely moves: {s}')
                row['curl_m'] = curl(mujoco.MjModel.from_xml_path(str(ready.xml)), pack, part)
                self.assertGreater(row['curl_m'], 0, f'{pack.name}: closed fingertips behind their bases along the palm normal')
                if pack.name in GRASP_RETIRED:
                    row['grasp'] = dict(retired=GRASP_RETIRED[pack.name])
                    continue
                row['grasp'] = grasp(ready.xml, part, model)
                g = row['grasp']
                self.assertTrue(g['finite'])
                self.assertLessEqual(g['slip_m'], SLIP_M, g)
                self.assertLessEqual(g['contact_depth_m'], PEN_M, g)


if __name__ == '__main__':
    unittest.main()

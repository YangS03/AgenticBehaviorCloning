"""Write a prepared robot as files another program can load: robot.urdf, robot.xml (MJCF) and the collision meshes both
use. The MJCF is the authority; what URDF cannot express is listed in its header and in the report. Only the robot is
written: no scene, no source paths, no pack identity."""
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ars.world.robots.actuators.transmissions import actuator_driven_joints
from ars.world.robots.description import colliding, prepared_model, tcp_frames
from ars.world.robots.importers.mjcf import geometry_nodes

ROOT = 'world'   # name of MuJoCo's body 0: the frame the robot is mounted in
FREE, BALL, SLIDE, HINGE = (int(getattr(mujoco.mjtJoint, 'mjJNT_' + kind)) for kind in ('FREE', 'BALL', 'SLIDE', 'HINGE'))
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
IDENTITY = (np.zeros(3), np.array([1., 0., 0., 0.]))
OPTICAL_FROM_MUJOCO = np.array([0., 1., 0., 0.])   # half a turn about x: a MuJoCo camera looks along -z with y up


# ---------- poses: (position, quaternion wxyz) ----------
def _pose(row):
    return np.array(row['pos'], float), np.array(row['quat'], float)


def _compose(a, b):
    position, quaternion = np.empty(3), np.empty(4)
    mujoco.mju_rotVecQuat(position, b[0], a[1])
    mujoco.mju_mulQuat(quaternion, a[1], b[1])
    return a[0] + position, quaternion


def _inverse(a):
    quaternion, position = np.empty(4), np.empty(3)
    mujoco.mju_negQuat(quaternion, a[1])
    mujoco.mju_rotVecQuat(position, -a[0], quaternion)
    return position, quaternion


def _matrix(quaternion):
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, quaternion)
    return out.reshape(3, 3)


def _rpy(quaternion):
    """URDF roll, pitch, yaw (R = Rz Ry Rx), exact at pitch +-90 deg too: yaw is taken out before roll is read."""
    r = _matrix(quaternion)
    yaw = np.arctan2(r[1, 0], r[0, 0])
    s, c = np.sin(yaw), np.cos(yaw)
    return np.arctan2(s*r[0, 2] - c*r[1, 2], c*r[1, 1] - s*r[0, 1]), np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0])), yaw


def _text(values, digits=12):
    return ' '.join(format(float(v) + 0., f'.{digits}g') for v in np.atleast_1d(values))


def _origin(parent, pose):
    ET.SubElement(parent, 'origin', xyz=_text(pose[0]), rpy=_text(_rpy(pose[1])))


def _unique(name, taken):
    out, index = name, 1
    while out in taken:
        index += 1
        out = f'{name}_{index}'
    taken.add(out)
    return out


# ---------- meshes ----------
def _mesh_pose(model, mesh):
    """The pose of the compiled mesh (centred, principal axes) in the frame of its file."""
    return model.mesh_pos[mesh], model.mesh_quat[mesh]


def _mesh_files(model, meshes):
    """({mesh id: path}, {path: bytes}): the triangles in the units and frame the MJCF geoms place them in (scale and
    reference pose applied), as vertices and faces only, so nothing of the source file but its shape is left."""
    paths, files, taken = {}, {}, set()
    for mesh in meshes:
        name = re.sub(r'[^A-Za-z0-9_.-]', '_', model.mesh(mesh).name)
        paths[mesh] = path = f'meshes/{_unique(name, taken)}.obj'
        first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        position, quaternion = _mesh_pose(model, mesh)
        vertices = model.mesh_vert[first:first+count].astype(float) @ _matrix(quaternion).T + position
        first, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        files[path] = ''.join([f'v {_text(v, 9)}\n' for v in vertices]
                              + ['f %d %d %d\n' % tuple(f + 1) for f in model.mesh_face[first:first+count]]).encode('ascii')
    return paths, files


# ---------- MJCF ----------
def _mjcf(name, xml, ir, model, collides, paths):
    """The prepared MJCF without what only draws (visual meshes, materials), with its effective masses written out."""
    root = ET.parse(xml).getroot()
    parents = {child: parent for parent in root.iter() for child in parent}
    for node, geom in zip(geometry_nodes(root), ir.geometries, strict=True):
        if geom['type'] == MESH and geom['id'] not in collides:
            parents[node].remove(node)
    for node, body in zip(root.find('worldbody').iter('body'), ir.bodies[1:], strict=True):
        for old in node.findall('inertial'):
            node.remove(old)
        if body['mass'] > 0:
            node.insert(0, ET.Element('inertial', pos=_text(body['ipos'], 17), quat=_text(body['iquat'], 17),
                                      mass=_text(body['mass'], 17), diaginertia=_text(body['inertia'], 17)))
    authored = {node.get('name') or node.get('file', '').replace('\\', '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]: node
                for node in root.iterfind('asset/mesh')}
    for section in [node for node in root if node.tag in ('asset', 'visual', 'statistic', 'custom')]:
        root.remove(section)
    for node in root.iter():
        node.attrib.pop('material', None)
    for node in [child for group in root.iter('default') for child in group if child.tag == 'material']:
        parents[node].remove(node)
    for compiler in root.findall('compiler'):
        for key in ('meshdir', 'texturedir', 'assetdir', 'strippath', 'discardvisual', 'balanceinertia', 'boundmass',
                    'boundinertia', 'settotalmass', 'inertiagrouprange'):
            compiler.attrib.pop(key, None)
        compiler.set('inertiafromgeom', 'false')
    if paths:
        asset = ET.Element('asset')
        root.insert(list(root).index(root.find('worldbody')), asset)
        for mesh, path in paths.items():
            own = model.mesh(mesh).name
            kept = {key: authored[own].get(key) for key in ('class', 'inertia', 'maxhullvert') if authored[own].get(key)}
            ET.SubElement(asset, 'mesh', name=own, file=path, scale='1 1 1', refpos='0 0 0', refquat='1 0 0 0', **kept)
    root.set('model', name)
    root.insert(0, ET.Comment(' The simulated robot: collision geometry, joints, couplings and actuators. Visual meshes are '
                              'left out. '))
    ET.indent(root)
    return ET.tostring(root, encoding='unicode') + '\n'


# ---------- URDF ----------
def _speeds(ir):
    """{joint: declared speed limit}, rad/s or m/s."""
    return {row['joint']: row['max_speed']['value'] * (.001 if row['speed_unit'] == 'mm/s' else 1.)
            for row in ir.source.get('actuator_limits', {}).values() if 'joint' in row}


def _efforts(ir):
    """{joint: the largest force (N) or torque (N m) its motors apply}: the simulated limit, else the declared one."""
    declared = {row['joint']: row['max_effort']['value'] for row in ir.source.get('actuator_limits', {}).values() if 'joint' in row}
    motors = {}
    for a in ir.actuators:
        if a['trntype'] == int(mujoco.mjtTrn.mjTRN_JOINT):
            limit = (a['dc_motor']['joint_torque_limit'] if 'dc_motor' in a else
                     max(map(abs, a['forcerange']))*abs(a['gear'][0]) if a['forcelimited'] else None)
            motors.setdefault(ir.joints[a['trnid'][0]]['name'], []).append(limit)
    out = {}
    for joint in ir.joints:
        name, limits = joint['name'], []
        if None not in motors.get(name, [None]):
            limits.append(sum(motors[name]))
        if joint['actfrclimited']:
            limits.append(max(map(abs, joint['actfrcrange'])))
        if limits or name in declared:
            out[name] = min(limits) if limits else declared[name]
    return out


def _mimics(ir, model, driven):
    """({follower: (leader, multiplier, offset)}, [what the other constraints do]). A joint coupling is written on the
    joint without a motor when the other one has it."""
    mimics, other = {}, []
    kinds = mujoco.mjtEq
    joints = [j['name'] for j in ir.joints]
    for e in ir.equalities:
        if not e['active0']:
            continue
        if e['type'] == int(kinds.mjEQ_JOINT):
            follower = joints[e['obj1id']]
            zero = model.qpos0[ir.joints[e['obj1id']]['qposadr']]
            if e['obj2id'] < 0:
                other.append(f'{follower} is held at {_text(zero + e["data"][0], 6)}')
                continue
            leader = joints[e['obj2id']]
            slope = e['data'][1]
            offset = zero + e['data'][0] - slope*model.qpos0[ir.joints[e['obj2id']]['qposadr']]
            if slope and follower in driven and leader not in driven:
                follower, leader, slope, offset = leader, follower, 1/slope, -offset/slope
            if any(e['data'][2:5]) or follower in mimics:
                other.append(f'{joints[e["obj1id"]]} follows a function of {joints[e["obj2id"]]}')
            else:
                mimics[follower] = leader, slope, offset
        elif e['type'] in (int(kinds.mjEQ_CONNECT), int(kinds.mjEQ_WELD)):
            kind = mujoco.mjtObj(int(model.eq_objtype[e['id']]))
            ends = [mujoco.mj_id2name(model, kind, e[key]) for key in ('obj1id', 'obj2id')]
            what = 'pin joint' if e['type'] == int(kinds.mjEQ_CONNECT) else 'fixed joint'
            other.append(f'closed loop: {ends[0]} and {ends[1]} are connected by a {what}')
        else:
            other.append(f'constraint {e["name"]}')
    return mimics, other


def _tendons(ir):
    out = []
    for t in ir.tendons:
        joints = [f'{_text(w["parameter"], 4)}*{ir.joints[w["object"]]["name"]}' for w in t['wraps']
                  if w['type'] == int(mujoco.mjtWrap.mjWRAP_JOINT)]
        motors = [a['name'] for a in ir.actuators if a['trntype'] == int(mujoco.mjtTrn.mjTRN_TENDON) and a['trnid'][0] == t['id']]
        out.append(f'tendon {t["name"]}' + (f' = {" + ".join(joints)}' if joints else ', routed over sites')
                   + (f', pulled by actuator {", ".join(motors)}' if motors else ''))
    return out


def _collision(link, geom, model, paths):
    """Write one collision shape; False when URDF has no such shape."""
    kind, size, pose = mujoco.mjtGeom(geom['type']).name.removeprefix('mjGEOM_').lower(), geom['size'], _pose(geom)
    tip = np.array([0., 0., size[1]])
    if kind == 'mesh':
        parts = [(_compose(pose, _inverse(_mesh_pose(model, geom['dataid']))), 'mesh', dict(filename=paths[geom['dataid']]))]
    elif kind == 'box':
        parts = [(pose, 'box', dict(size=_text(2*np.array(size))))]
    elif kind == 'sphere':
        parts = [(pose, 'sphere', dict(radius=_text(size[0])))]
    elif kind in ('cylinder', 'capsule'):
        parts = [(pose, 'cylinder', dict(radius=_text(size[0]), length=_text(2*size[1])))]
        if kind == 'capsule':
            parts += [(_compose(pose, (end, IDENTITY[1])), 'sphere', dict(radius=_text(size[0]))) for end in (tip, -tip)]
    else:
        return False
    for place, shape, attributes in parts:
        node = ET.SubElement(link, 'collision')
        _origin(node, place)
        ET.SubElement(ET.SubElement(node, 'geometry'), shape, attributes)
    return True


class _Urdf:
    def __init__(self, name, ir, compiled, driven, cameras):
        self.ir, self.compiled, self.driven = ir, compiled, driven
        self.root = ET.Element('robot', name=name)
        self.links = {b['name'] for b in ir.bodies}
        self.names = {j['name'] for j in ir.joints}
        self.speeds, self.efforts = _speeds(ir), _efforts(ir)
        self.mimics, couplings = _mimics(ir, compiled, set().union(*driven.values()))
        self.left_out = [*couplings, *_tendons(ir), 'actuator gains and ranges, joint armature and springs, friction, which bodies '
                                                    'may touch each other']
        self.notes = {}    # what is missing or undeclared -> names
        self.frames = {}   # link -> what it is
        self.cameras = cameras

    def note(self, text, name):
        self.notes.setdefault(text, []).append(name)

    def link(self, name):
        return ET.SubElement(self.root, 'link', name=name)

    def joint(self, name, kind, parent, child, pose):
        node = ET.SubElement(self.root, 'joint', name=name, type=kind)
        _origin(node, pose)
        ET.SubElement(node, 'parent', link=parent)
        ET.SubElement(node, 'child', link=child)
        return node

    def fixed(self, parent, child, pose):
        self.joint(_unique(child + '_fixed', self.names), 'fixed', parent, child, pose)

    def moving(self, row, parent, child, pose):
        name, kind = row['name'], row['type']
        if kind == FREE:
            self.joint(name, 'floating', parent, child, IDENTITY)
            return self.note('free joint (type floating), its position is the pose of the link in the parent', name)
        if kind == BALL:
            self.joint(name, 'fixed', parent, child, pose)
            return self.note('ball joint, written as fixed', name)
        axis, zero = np.array(row['axis']), self.compiled.qpos0[row['qposadr']]
        turn = np.array([1., 0., 0., 0.])
        if kind == HINGE:
            mujoco.mju_axisAngle2Quat(turn, axis, -zero)
        pose = _compose(pose, (IDENTITY[0] if kind == HINGE else -zero*axis, turn))   # q counts from MuJoCo's ref
        node = self.joint(name, 'prismatic' if kind == SLIDE else 'revolute' if row['limited'] else 'continuous', parent, child, pose)
        ET.SubElement(node, 'axis', xyz=_text(axis))
        limit = {}
        if row['limited']:
            limit = dict(lower=_text(row['range'][0]), upper=_text(row['range'][1]))
        elif kind == SLIDE:
            self.note('sliding joint without position limits (no lower and upper written)', name)
        for key, known in (('effort', self.efforts), ('velocity', self.speeds)):
            if name in known:
                limit[key] = _text(known[name])
            else:
                self.note(f'{key} limit undeclared', name)
        if limit:
            ET.SubElement(node, 'limit', limit)
        ET.SubElement(node, 'dynamics', damping=_text(row['damping'][0]), friction=_text(row['frictionloss'][0]))
        if name in self.mimics:
            leader, slope, offset = self.mimics[name]
            ET.SubElement(node, 'mimic', joint=leader, multiplier=_text(slope), offset=_text(offset))

    def body(self, body, geoms, joints, paths):
        link = self.link(body['name'])
        if body['mass'] > 0:
            inertial = ET.SubElement(link, 'inertial')
            _origin(inertial, (body['ipos'], np.array(body['iquat'])))
            ET.SubElement(inertial, 'mass', value=_text(body['mass']))
            ET.SubElement(inertial, 'inertia', ixy='0', ixz='0', iyz='0',
                          **{key: _text(v) for key, v in zip(('ixx', 'iyy', 'izz'), body['inertia'])})
        for geom in geoms:
            if not _collision(link, geom, self.compiled, paths):
                self.note('collision shape URDF has no element for', geom['name'])
        if body['id'] == 0:
            return
        # A URDF joint sits at its child link's origin. Links in between carry several joints of one body, and joints
        # that are not at the body's origin.
        parent, pose = self.ir.bodies[body['parentid']]['name'], _pose(body)
        for index, row in enumerate(joints):
            anchor = np.zeros(3) if row['type'] == FREE else np.array(row['pos'])
            last = index == len(joints) - 1 and not anchor.any()
            child = body['name'] if last else _unique(f'{body["name"]}_{row["name"]}', self.links)
            if not last:
                self.link(child)
                self.note('massless link added for a joint that is not at its link\'s origin or shares the link', child)
            self.moving(row, parent, child, _compose(pose, (anchor, IDENTITY[1])))
            parent, pose = child, (-anchor, IDENTITY[1])
        if parent != body['name']:
            self.fixed(parent, body['name'], pose)

    def frame(self, name, body, pose, what):
        link = _unique(name, self.links)
        self.link(link)
        self.fixed(self.ir.bodies[body]['name'], link, pose)
        self.frames[link] = what

    def add_frames(self):
        sites, named = {s['name']: s for s in self.ir.sites}, {}
        for key, tcp in tcp_frames(self.ir).items():
            named.setdefault(tcp['site'], []).append(key)
        for site, keys in named.items():
            self.frame(site, sites[site]['bodyid'], _pose(sites[site]), 'TCP ' + ', '.join(keys))
        for c in self.ir.cameras:
            self.frame(c['name'], c['bodyid'], _compose(_pose(c), (IDENTITY[0], OPTICAL_FROM_MUJOCO)), 'camera')
        for name, site, position, (x, y, z, w) in self.cameras:
            self.frame(name, sites[site]['bodyid'], _compose(_pose(sites[site]), (np.array(position), np.array([w, x, y, z]))), 'camera')

    def header(self):
        lines = ['Made from robot.xml in this folder, which is the authority. Units: m, rad, kg, N, N m.',
                 f'The root link "{ROOT}" is the frame the robot is mounted in; for a fixed robot it is its base frame.',
                 *(['Frames as fixed links (a camera looks along +z, x right, y down):'] if self.frames else []),
                 *(f'  {link}: {what}' for link, what in self.frames.items()),
                 'Not expressed here, see robot.xml:',
                 *(f'  {text}' for text in self.left_out),
                 *(f'  {text}: {", ".join(names)}' for text, names in self.notes.items())]
        if self.mimics:
            lines.append('<mimic> joints are coupled by a stiff spring in the simulator, not exactly.')
        if any(g.tag == 'mesh' for g in self.root.iter()):
            lines.append('The simulator collides with the convex hull of each mesh.')
        return '\n'.join(['', *lines, ''])


def export(name, ir, xml, cameras=()):
    """({path: bytes}, report) of the prepared robot `ir` compiled from `xml`. `cameras`: (name, site, position,
    quaternion xyzw) of optical frames mounted at a site. The report names the added frames and what URDF leaves out."""
    model = mujoco.MjModel.from_xml_path(str(xml))
    collides = colliding(ir)
    shapes = [g for g in ir.geometries if g['id'] in collides]
    paths, files = _mesh_files(model, sorted({g['dataid'] for g in shapes if g['type'] == MESH}))
    urdf = _Urdf(name, ir, model, actuator_driven_joints(xml), cameras)
    for body in ir.bodies:
        urdf.body(body, [g for g in shapes if g['bodyid'] == body['id']], [j for j in ir.joints if j['bodyid'] == body['id']], paths)
    urdf.add_frames()
    urdf.root.insert(0, ET.Comment(urdf.header()))
    ET.indent(urdf.root)
    text = '<?xml version="1.0"?>\n' + ET.tostring(urdf.root, encoding='unicode') + '\n'
    mjcf = _mjcf(name, xml, ir, model, collides, paths)
    report = dict(frames=urdf.frames, left_out=urdf.left_out, joints=urdf.notes)
    return {'robot.urdf': text.encode('utf-8'), 'robot.xml': mjcf.encode('utf-8'), **files}, report


def robot_files(execution, name, folder):
    """Write the files of robot instance `name` into `folder` (the worker command). {files: {path: size}, urdf: report}."""
    _, xml, ir = prepared_model(execution, name)
    rig = execution.config.camera_rig
    cameras = [(c.id, c.mount.site, c.mount.position, c.mount.quaternion) for c in rig.cameras if c.mount.instance == name] if rig else []
    files, report = export(name, ir, xml, cameras)
    for path, data in files.items():
        target = Path(folder)/path
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
    return dict(files={path: len(data) for path, data in files.items()}, urdf=report)

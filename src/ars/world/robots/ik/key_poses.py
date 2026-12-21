"""Plan key poses against one recorded trial: where the recording meets each pose and whether IK reaches it there.

A key pose (base.project.plan) holds `tcp_obj`, the robot TCP in the object `frame` (metres, xyzw), for one robot
instance. Per recorded sample (ars.samples.v1: body_names, body_q, joint_q, model_robots) the recorded TCP is forward
kinematics of the robot's prepared kinematic model at the recorded joints, placed in the world by the recorded pose of
the model's root body. The matching sample is the one whose recorded T_object_tcp is closest to `tcp_obj` (position
error plus ORIENTATION_SCALE metres per radian), over the robot's TCP frames since a key pose names none. There, IK
solves T_world_object @ tcp_obj from the recorded joints, with the backend's self-collision check.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.rules import body_index, resolve
from ars.base.contracts.world_frame import WXYZ_FROM_XYZW
from ars.world.robots.ik import create_backend
from ars.world.robots.ik.problem import ORIENTATION_SCALE, POSITION_SUCCESS_M, ORIENTATION_SUCCESS_RAD, Kinematics

SAMPLE_KEYS = ('step', 'body_names', 'body_q', 'joint_q', 'model_robots')


def tcp_frames(semantics):
    """The TCP frame names of a prepared robot (semantics `tcp_frames`, or the singular `default`)."""
    return list(semantics.get('tcp_frames') or ['default'])


def matrices(poses):
    """(N, 4, 4) transforms of (N, 7) poses in metres/xyzw."""
    poses = np.asarray(poses, dtype=float).reshape(-1, 7)
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    out[:, :3, 3] = poses[:, :3]
    return out


def errors(actual, wanted):
    """Position (m) and rotation (rad) errors of (N, 4, 4) transforms against one 4x4 transform."""
    position = np.linalg.norm(actual[:, :3, 3] - wanted[:3, 3], axis=1)
    rotation = Rotation.from_matrix(np.einsum('ji,njk->nik', wanted[:3, :3], actual[:, :3, :3])).magnitude()
    return position, rotation


class RecordedRobot:
    """One robot instance of a recording on its prepared kinematic model (an IkProblem)."""

    def __init__(self, problem, backend, samples, instance):
        self.problem, self.backend, self.kin = problem, backend, Kinematics(problem)
        model = self.kin.model
        row = next(r for r in samples[0]['model_robots'] if r['instance'] == instance)
        scalar = [name for name in row['coordinates'] if int(model.joint(name).type[0]) in (2, 3)]
        self.addresses = np.array([int(model.joint(name).qposadr[0]) for name in scalar], dtype=int)
        self.indices = np.array([row['coordinates'][name] for name in scalar], dtype=int)
        root = model.body(1)
        self.root = int(root.id)
        anchor = resolve(samples[0]['body_names'], f'{instance}/{root.name}')
        self.qpos = np.tile(np.array(problem.home_full), (len(samples), 1))
        self.qpos[:, self.addresses] = np.asarray([s['joint_q'] for s in samples])[:, self.indices]
        world_root = matrices([s['body_q'][anchor] for s in samples])
        self.world_model, self.world_tcp = np.empty_like(world_root), np.empty_like(world_root)
        for i, qpos in enumerate(self.qpos):
            model_root, model_tcp = self._model_poses(qpos)
            self.world_model[i] = world_root[i] @ np.linalg.inv(model_root)
            self.world_tcp[i] = self.world_model[i] @ model_tcp

    def _model_poses(self, qpos):
        """Root body and TCP poses in the kinematic model at `qpos`."""
        self.kin.set_base(qpos)
        position, wxyz = self.kin.pose(qpos[list(self.problem.qpos_indices)])
        root, tcp = np.eye(4), np.eye(4)
        root[:3, :3] = self.kin.data.xmat[self.root].reshape(3, 3)
        root[:3, 3] = self.kin.data.xpos[self.root]
        tcp[:3, :3] = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
        tcp[:3, 3] = position
        return root, tcp

    def solve(self, index, world_target):
        """IK of a world TCP target at sample `index`, seeded with the recorded joints."""
        target = np.linalg.inv(self.world_model[index]) @ world_target
        xyzw = Rotation.from_matrix(target[:3, :3]).as_quat()
        qpos = self.qpos[index]
        result = create_backend(self.backend, self.problem).solve(
            qpos[list(self.problem.qpos_indices)], (target[:3, 3], xyzw[list(WXYZ_FROM_XYZW)]), qpos=qpos)
        return dict(position_error_m=float(result.position_error_m),
                    rotation_error_deg=float(np.degrees(result.orientation_error_rad)),
                    within_tolerance=bool(result.position_error_m <= POSITION_SUCCESS_M
                                          and result.orientation_error_rad <= ORIENTATION_SUCCESS_RAD),
                    collision_free=bool(result.collision_free))


def key_pose_rows(samples, steps, robots, default_robot=None):
    """One row per plan key pose: {step_id, pose_index, robot, tcp, frame, match: {step, position_error_m,
    rotation_error_deg}, ik: {...}}. `steps` are plan steps; `robots` maps an instance to {TCP frame name:
    RecordedRobot}: a key pose names no TCP frame, so the one the recording meets best is taken; `default_robot`
    names the robot of a pose without one. A pose `frame` names a scene object (its root body, as for an articulated
    instance with no body labelled by the bare instance name) or one of its bodies (rules.body_index)."""
    labels = samples[0]['body_names']
    rows = []
    for step in steps:
        for index, pose in enumerate(step['key_poses']):
            name = pose.get('robot', default_robot)
            objects = matrices([s['body_q'][body_index(labels, pose['frame'])] for s in samples])
            tcp_obj = matrices(pose['tcp_obj'])[0]
            best = None
            for tcp, robot in robots[name].items():
                position, rotation = errors(np.linalg.inv(objects) @ robot.world_tcp, tcp_obj)
                cost = position + ORIENTATION_SCALE * rotation
                at = int(np.argmin(cost))
                if best is None or cost[at] < best[0]:
                    best = (cost[at], tcp, robot, at, float(position[at]), float(rotation[at]))
            _, tcp, robot, at, position, rotation = best
            rows.append(dict(step_id=step['id'], pose_index=index, robot=name, tcp=tcp, frame=pose['frame'],
                             match=dict(step=samples[at]['step'], position_error_m=position,
                                        rotation_error_deg=float(np.degrees(rotation))),
                             ik=robot.solve(at, objects[at] @ tcp_obj)))
    return rows

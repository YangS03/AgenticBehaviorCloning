"""Project free cubie momentum onto one face rotation about a fixed core."""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.layer_clutch import FACES, LETTERS, SLOTS
from ars.base.contracts.scene.rules import resolve

GRID = np.asarray(SLOTS)
NORMAL, RIGHT, DOWN = np.asarray(FACES).transpose(1, 0, 2)
PITCH = np.pi / 2


@wp.kernel
def _scatter_free_bodies(
    body_ids: wp.array(dtype=wp.int32),
    q_starts: wp.array(dtype=wp.int32),
    qd_starts: wp.array(dtype=wp.int32),
    poses: wp.array2d(dtype=wp.float32),
    twists: wp.array2d(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    joint_q: wp.array(dtype=wp.float32),
    joint_qd: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    b = body_ids[i]
    qs = q_starts[i]
    qds = qd_starts[i]
    body_q[b] = wp.transform(
        wp.vec3(poses[i, 0], poses[i, 1], poses[i, 2]),
        wp.quat(poses[i, 3], poses[i, 4], poses[i, 5], poses[i, 6]),
    )
    body_qd[b] = wp.spatial_vector(
        twists[i, 0], twists[i, 1], twists[i, 2],
        twists[i, 3], twists[i, 4], twists[i, 5],
    )
    for k in range(7):
        joint_q[qs + k] = poses[i, k]
    for k in range(6):
        joint_qd[qds + k] = twists[i, k]


class ClutchStateWriter:
    """Scatter projected free-body poses/twists directly on CUDA without reading back full state arrays."""

    def __init__(self, body_ids, q_indices, qd_indices, device):
        self._cpu = (body_ids, q_indices, qd_indices)
        self._cuda = None
        dev = wp.get_device(device) if device is not None else None
        if dev is not None and dev.is_cuda:
            n = len(body_ids)
            self._cuda = (
                dev,
                wp.array(np.asarray(body_ids, dtype=np.int32), dtype=wp.int32, device=dev),
                wp.array(np.asarray(q_indices[:, 0], dtype=np.int32), dtype=wp.int32, device=dev),
                wp.array(np.asarray(qd_indices[:, 0], dtype=np.int32), dtype=wp.int32, device=dev),
                wp.empty((n, 7), dtype=wp.float32, device=dev),
                wp.empty((n, 6), dtype=wp.float32, device=dev),
                n,
            )

    def write(self, state, poses, twists):
        if self._cuda is None:
            ids, q, qd = self._cpu
            for array, indices, values in ((state.body_q, ids, poses), (state.body_qd, ids, twists),
                                           (state.joint_q, q, poses), (state.joint_qd, qd, twists)):
                host = array.numpy()
                host[indices] = values
                array.assign(host)
            return
        dev, ids_d, qs_d, qds_d, poses_d, twists_d, n = self._cuda
        poses_d.assign(np.ascontiguousarray(poses, dtype=np.float32))
        twists_d.assign(np.ascontiguousarray(twists, dtype=np.float32))
        wp.launch(
            _scatter_free_bodies,
            dim=n,
            inputs=[ids_d, qs_d, qds_d, poses_d, twists_d],
            outputs=[state.body_q, state.body_qd, state.joint_q, state.joint_qd],
            device=dev,
        )


class Clutch:
    def __init__(self, model, spec):
        self.spec = spec
        self.ids = np.array([resolve(model.body_label, n) for n in spec.cubies])
        poses = model.body_q.numpy()[self.ids]
        self.center = poses[:, :3].mean(axis=0, dtype=float)
        self.offset = poses[:, :3] - self.center
        self.mass = model.body_mass.numpy()[self.ids]
        self.inertia = model.body_inertia.numpy()[self.ids]
        self.gravity = np.asarray(model.gravity.numpy()).reshape(-1, 3)[0]
        children = list(model.joint_child.numpy())
        joints = [children.index(i) for i in self.ids]
        self.q = model.joint_q_start.numpy()[joints,None] + np.arange(7)
        self.qd = model.joint_qd_start.numpy()[joints,None] + np.arange(6)
        self.basis = np.empty((26, 3, 3), dtype=np.int8)
        self.motion = np.empty(3)
        # Backlash of one blocked layer (spec.play): face, angle, speed; face -1 when every blocked layer is seated.
        self.slack = np.empty(3) if spec.play is not None else None
        self._writer = ClutchStateWriter(self.ids, self.q, self.qd, getattr(model, 'device', None))
        self.reset()

    def reset(self):
        self.basis[:] = np.eye(3)
        self.motion[:] = (-1, 0, 0)
        if self.slack is not None:self.slack[:] = (-1, 0, 0)

    def written(self):
        """The bodies whose state exchange() writes."""
        return self.ids

    def slots(self):
        return np.einsum('nij,nj->ni', self.basis, GRID)

    def geometry(self):
        face, angle, speed = self.motion
        basis = self.basis.astype(float)
        angular = np.zeros((26, 3))
        if face >= 0:
            axis = NORMAL[int(face)]
            slots = self.slots()
            moving = slots @ axis == 1
            basis[moving] = Rotation.from_rotvec(angle * axis).as_matrix() @ basis[moving]
            angular[moving] = speed * axis
            if self.slack is not None and self.slack[0] >= 0:
                side = NORMAL[int(self.slack[0])]
                playing = (slots @ side == 1) & ~moving
                basis[playing] = Rotation.from_rotvec(self.slack[1] * side).as_matrix() @ basis[playing]
                angular[playing] = self.slack[2] * side
        arms = np.einsum('nij,nj->ni', basis, self.offset)
        return basis, arms, angular

    def exchange(self, state, dt, previous, switched=False):
        basis, arms, _ = self.geometry()
        velocity = state.body_qd.numpy()[self.ids]
        inertia = basis @ self.inertia @ basis.transpose(0,2,1)
        linear = self.mass[:,None] * (velocity[:,:3] - dt*self.gravity)
        momentum = np.cross(arms, linear)
        momentum += np.einsum('nij,nj->ni', inertia, velocity[:,3:])
        masks = self.slots() @ NORMAL.T == 1
        impulse = ((momentum @ NORMAL.T) * masks).sum(axis=0)
        if not switched and self.switch(masks, impulse, dt):
            return self.exchange(state, dt, previous, switched=True)
        face, angle, _ = self.motion
        if face < 0:
            face = int(np.argmax(abs(impulse)))
            peak = abs(impulse[face])
            axis = NORMAL[face]
            hub = axis * (arms[masks[:,face]] @ axis).mean()
            about_hub = momentum.sum(axis=0) - np.cross(hub, linear.sum(axis=0))
            transverse = np.linalg.norm(np.cross(about_hub, axis))
            if peak <= dt*self.spec.friction_torque or transverse > peak*np.tan(self.spec.unlock_angle):
                face = -1
        if face >= 0:
            face = int(face)
            axis = NORMAL[face]
            moment = (self.mass * np.linalg.norm(np.cross(arms, axis),axis=1)**2 + axis @ inertia @ axis)[masks[:,face]].sum()
            self.advance(face, masks[:,face], impulse[face], moment, dt)
            if self.slack is not None and self.motion[0] >= 0:
                def moment_of(playing, side):
                    return (self.mass * np.linalg.norm(np.cross(arms, side),axis=1)**2 + side @ inertia @ side)[playing].sum()
                self.give(face, masks, momentum, moment_of, dt)
        basis, arms, angular = self.geometry()
        pose = np.column_stack((self.center+arms, Rotation.from_matrix(basis).as_quat()))
        twist = np.column_stack((np.cross(angular,arms),angular))
        self._writer.write(state, pose, twist)

    def advance(self, face, moving, impulse, moment, dt):
        axis = NORMAL[face]
        angle = self.motion[1]
        # Cam torque peaks halfway up each side of a detent well.
        load = impulse - dt*self.spec.detent_torque*np.sin(4*angle)
        stiffness = self.spec.detent_stiffness
        if stiffness is None:
            speed = np.sign(load)*max(0, abs(load)-dt*self.spec.friction_torque)/(moment+dt*self.spec.damping)
        else:
            # Soft detent: inside the capture window an implicit spring-damper pulls toward the nearest detent.
            error = angle - round(angle/PITCH)*PITCH
            resistance = moment + dt*self.spec.damping
            if abs(error) <= self.spec.capture_angle:
                load = load - dt*stiffness*error
                resistance += dt*(self.spec.detent_damping or 0.) + dt*dt*stiffness
            speed = np.sign(load)*max(0, abs(load)-dt*self.spec.friction_torque)/resistance
        new_angle = angle + dt*speed
        # Capture a crossed detent even if a fast substep traverses the whole window.
        crossed = abs(new_angle) >= PITCH or angle*new_angle < 0
        turn = int(np.sign(new_angle)) if abs(new_angle) >= PITCH else round(new_angle/PITCH)
        error = new_angle-turn*PITCH
        approaching = error*speed <= 0 or abs(speed) < 1e-5
        if stiffness is None:
            settled = abs(error) <= self.spec.capture_angle and approaching
        else:
            # A soft detent seats a layer that approaches within the dry friction rest band or that friction stops
            # anywhere in the well; elsewhere the spring keeps pulling.
            settled = approaching and (abs(error) <= self.rest_band()
                                       or (abs(speed) < 1e-5 and abs(error) <= self.spec.capture_angle))
        if crossed or settled:
            self.seat(face, moving, turn)
        else:
            self.motion[:] = (face,new_angle,speed)

    def rest_band(self):
        """Where dry friction can hold a layer in a soft detent: friction over the small-angle detent stiffness."""
        return max(1e-3, self.spec.friction_torque/(self.spec.detent_stiffness + 4*self.spec.detent_torque))

    def seat(self, face, moving, turn):
        axis = NORMAL[face]
        self.basis[moving] = np.rint(Rotation.from_rotvec(turn*PITCH*axis).as_matrix()).astype(np.int8) @ self.basis[moving]
        self.motion[:] = (-1,0,0)
        if self.slack is not None:self.slack[:] = (-1,0,0)

    def switch(self, masks, impulse, dt):
        """Corner cutting (spec.switch_window): a turning layer near a detent seats there when an orthogonal face is
        pushed harder, and that face becomes the active one. True when the active face changed."""
        window = self.spec.switch_window
        face, angle, _ = self.motion
        if window is None or face < 0:
            return False
        face = int(face)
        turn = round(angle/PITCH)
        if abs(angle - turn*PITCH) > window:
            return False
        across = [f for f in range(6) if NORMAL[f] @ NORMAL[face] == 0]
        pushed = max(across, key=lambda f: abs(impulse[f]))
        if abs(impulse[pushed]) <= max(dt*self.spec.friction_torque, abs(impulse[face])):
            return False
        self.seat(face, masks[:,face], turn)
        self.motion[:] = (pushed, 0, 0)
        return True

    def give(self, face, masks, rows, moment_of, dt):
        """Backlash (spec.play) of one blocked layer while `face` turns: the orthogonal layer pushed hardest past the dry
        friction (rows: per-cubie angular momentum about the clutch centre) turns up to +/-play and stops inelastically
        at the band edge; crossing back through zero frees the band for another layer. Returns the playing mask."""
        axis = NORMAL[face]
        side = int(self.slack[0])
        if side < 0:
            loads = {f: (rows[masks[:,f] & ~masks[:,face]] @ NORMAL[f]).sum() for f in range(6) if NORMAL[f] @ axis == 0}
            side = max(loads, key=lambda f: abs(loads[f]))
            if abs(loads[side]) <= dt*self.spec.friction_torque:
                return None
        normal = NORMAL[side]
        playing = masks[:,side] & ~masks[:,face]
        load = (rows[playing] @ normal).sum()
        speed = np.sign(load)*max(0, abs(load)-dt*self.spec.friction_torque)/(moment_of(playing, normal)+dt*self.spec.damping)
        angle = self.slack[1]
        new_angle = angle + dt*speed
        if angle*new_angle < 0 or new_angle == 0:
            self.slack[:] = (-1, 0, 0)
        elif abs(new_angle) >= self.spec.play:
            self.slack[:] = (side, np.sign(new_angle)*self.spec.play, 0)
        else:
            self.slack[:] = (side, new_angle, speed)
        return playing

    def states(self):
        slots = self.slots()
        identities = {tuple(pos):i for i,pos in enumerate(slots)}
        colors = []
        for normal,right,down in zip(NORMAL,RIGHT,DOWN):
            for row in (-1,0,1):
                for col in (-1,0,1):
                    i = identities[tuple(normal+row*down+col*right)]
                    colors.append(int(np.argmax(NORMAL @ self.basis[i].T @ normal)))
        face,angle,_ = self.motion
        solved = face < 0 and colors == list(np.repeat(np.arange(len(LETTERS)),9))
        values = [solved,face,angle,*(identities[p] for p in SLOTS),*colors]
        return dict(zip(self.spec.state_names(), map(float,values)))


def add_facelets(builder, spec):
    import newton
    import warp as wp

    # Visual-only stickers stay inside their cubie's slot throughout rotation.
    colors = ((.96,.96,.96),(.86,.025,.018),(.01,.55,.10),(.99,.76,.01),(.98,.25,.01),(.02,.17,.85))
    cfg = newton.ModelBuilder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    bodies = [resolve(builder.body_label, name) for name in spec.cubies]
    poses = np.asarray([tuple(builder.body_q[b]) for b in bodies])
    origin = poses[:,:3].mean(axis=0)
    frame = Rotation.identity()
    if spec.core is not None:
        core = resolve(builder.body_label, spec.core)
        joint = builder.joint_child.index(core)
        if builder.joint_type[joint] != newton.JointType.FREE or builder.body_flags[core] & newton.BodyFlags.KINEMATIC:
            raise ValueError(f'{spec.id}: core must be a free dynamic body')
        core_pose = np.asarray(tuple(builder.body_q[core]))
        origin, frame = core_pose[:3], Rotation.from_quat(core_pose[3:])
    positions = frame.inv().apply(poses[:,:3] - origin)
    pitch = np.sum(positions*GRID) / np.sum(GRID*GRID)
    if pitch <= 0 or not np.allclose(positions, pitch*GRID, atol=1e-6) or not np.allclose((frame.inv()*Rotation.from_quat(poses[:,3:])).magnitude(), 0, atol=1e-6):
        raise ValueError(f'{spec.id}: cubies must start on an axis-aligned cubic lattice in solved slot order')
    for slot, name, body in zip(GRID, spec.cubies, bodies):
        joint = builder.joint_child.index(body)
        if builder.joint_type[joint] != newton.JointType.FREE or builder.body_flags[body] & newton.BodyFlags.KINEMATIC:
            raise ValueError(f'{spec.id}: {name} must be a free dynamic body')
        shape, = builder.body_shapes[body]
        size = np.array(builder.shape_scale[shape])
        if (builder.shape_type[shape] != newton.GeoType.BOX or np.any(2*1.018*size >= pitch)
                or not np.allclose(tuple(builder.shape_transform[shape]), (0,0,0,0,0,0,1))):
            raise ValueError(f'{spec.id}: {name} needs a centered box with facelet clearance inside its slot')
        builder.shape_color[shape] = (.035,.035,.035)
        for face, axis in enumerate(NORMAL):
            if slot @ axis != 1:continue
            half = size*.84
            half[axis != 0] = size[axis != 0]*.009
            offset = axis*(size+half)
            builder.add_shape_box(body, xform=wp.transform(offset,wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2],
                                  cfg=cfg, color=colors[face], label=name+'/'+LETTERS[face])

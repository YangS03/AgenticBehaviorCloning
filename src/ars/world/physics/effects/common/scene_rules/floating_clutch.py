"""Mass-weighted projection onto six rigid modes and one relative face rotation."""
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.rules import resolve
from ars.world.physics.effects.common.scene_rules.layer_clutch import Clutch, NORMAL, ClutchStateWriter


class FloatingClutch(Clutch):
    def __init__(self, model, spec):
        super().__init__(model, spec)
        self.core = resolve(model.body_label, spec.core)
        pose = model.body_q.numpy()[self.core]
        self.offset = Rotation.from_quat(pose[3:]).inv().apply(model.body_q.numpy()[self.ids,:3]-pose[:3])
        self.bodies = np.r_[self.ids,self.core]
        self.m = model.body_mass.numpy()[self.bodies].astype(float)
        self.local_inertia = model.body_inertia.numpy()[self.bodies].astype(float)
        joint = list(model.joint_child.numpy()).index(self.core)
        self.coords = np.vstack((self.q,model.joint_q_start.numpy()[joint]+np.arange(7)))
        self.dofs = np.vstack((self.qd,model.joint_qd_start.numpy()[joint]+np.arange(6)))
        self._writer = ClutchStateWriter(self.bodies, self.coords, self.dofs, getattr(model, 'device', None))

    def written(self):
        return self.bodies

    def mass_geometry(self):
        basis, arms, angular = self.geometry()
        basis = np.concatenate((basis,np.eye(3)[None]))
        arms = np.vstack((arms,np.zeros(3)))
        angular = np.vstack((angular,np.zeros(3)))
        inertia = basis @ self.local_inertia @ basis.transpose(0,2,1)
        com = np.average(arms,axis=0,weights=self.m)
        r = arms-com
        second = (r*self.m[:,None]).T @ r
        locked = inertia.sum(axis=0) + np.eye(3)*np.trace(second)-second
        return basis, arms, angular, inertia, com, r, locked

    def unlocked(self, impulse, masks, arms, inertia, frame, velocity, before, relative, residual, dt):
        """The face the outside load starts to turn, or -1: the most loaded one whose torque lies within its cone.
        A grip can load another face more, across its axis; that face stays locked and must not hide this one. The face
        opposite a locked one is passed over: what loads it is mostly the recoil of the same torque. Without
        `unlock_cone` only the most loaded face is tried."""
        locked = set()
        for face in np.argsort(-abs(impulse),kind='stable'):
            if abs(impulse[face]) <= dt*self.spec.friction_torque or (locked and self.spec.unlock_cone is None):break
            if (face+3) % 6 in locked:continue
            moving = masks[:,face]
            axis = NORMAL[face]
            axial = abs(impulse[face])
            if self.spec.unlock_cone is None:
                hub = arms[:26][moving].mean(axis=0)
                torque = relative[:26][moving].sum(axis=0) - np.cross(hub,residual[:26][moving].sum(axis=0))
            else:
                # Test the applied impulse about the face COM, before projecting out rigid recoil.
                mass = self.m[:26][moving]
                hub = np.average(arms[:26][moving], axis=0, weights=mass)
                delta = (velocity-before)[:26][moving]
                linear_kick = mass[:,None]*frame.inv().apply(delta[:,:3])
                spin_kick = frame.inv().apply(delta[:,3:])
                torque = (np.cross(arms[:26][moving]-hub,linear_kick)
                          + (inertia[:26][moving] @ spin_kick[:,:,None])[:,:,0]).sum(axis=0)
                axial = abs(torque @ axis)
            if axial > 0 and np.linalg.norm(np.cross(torque,axis)) <= axial*np.tan(self.spec.unlock_angle):
                return int(face)
            locked.add(int(face))
        return -1

    def exchange(self, state, dt, previous, switched=False):
        # The opposite double buffer is the accepted state at the beginning of this substep.
        root = previous.body_q.numpy()[self.core]
        frame = Rotation.from_quat(root[3:])
        velocity = state.body_qd.numpy()[self.bodies]
        linear,spin = frame.inv().apply(velocity[:,:3]),frame.inv().apply(velocity[:,3:])
        basis, arms, _, inertia, com, r, locked = self.mass_geometry()
        mean = np.average(linear,axis=0,weights=self.m)
        momentum = np.cross(r,self.m[:,None]*(linear-mean)) + (inertia @ spin[:,:,None])[:,:,0]
        total = momentum.sum(axis=0)
        omega = np.linalg.solve(locked,total)
        residual = self.m[:,None]*(linear-mean-np.cross(omega,r))
        relative = np.cross(arms,residual) + (inertia @ (spin-omega)[:,:,None])[:,:,0]
        masks = self.slots() @ NORMAL.T == 1
        impulse = ((relative[:26] @ NORMAL.T)*masks).sum(axis=0)
        if not switched and self.switch(masks, impulse, dt):
            return self.exchange(state, dt, previous, switched=True)
        face = int(self.motion[0])
        if face < 0:
            face = self.unlocked(impulse, masks, arms, inertia, frame, velocity,
                                 previous.body_qd.numpy()[self.bodies], relative, residual, dt)
        if face >= 0:
            axis = NORMAL[face]
            def mode(layer, axis):
                # A relative layer rotation's momentum coupling to the locked rigid modes and its effective moment.
                moving = np.r_[layer,False]
                tangent = moving[:,None]*np.cross(axis,arms)
                tangent -= np.average(tangent,axis=0,weights=self.m)
                coupling = np.cross(r,self.m[:,None]*tangent).sum(axis=0) + inertia[moving].sum(axis=0) @ axis
                diagonal = np.sum(self.m[:,None]*tangent**2) + axis @ inertia[moving].sum(axis=0) @ axis
                return coupling, diagonal - coupling @ np.linalg.solve(locked,coupling)
            coupling, effective = mode(masks[:,face], axis)
            self.advance(face,masks[:,face],impulse[face],effective,dt)
            held = total-coupling*self.motion[2]
            if self.slack is not None and self.motion[0] >= 0:
                playing = self.give(face, masks, relative[:26], lambda layer, side: mode(layer, side)[1], dt)
                if playing is not None and self.slack[0] >= 0:
                    held = held - mode(playing, NORMAL[int(self.slack[0])])[0]*self.slack[2]
            omega = np.linalg.solve(locked,held)

        center = root[:3]+frame.apply(com+dt*mean)
        world_h = frame.apply(total)
        world_v = frame.apply(mean)
        frame = frame * Rotation.from_rotvec(dt*omega)
        basis, arms, angular, inertia, com, r, locked = self.mass_geometry()
        local_v = np.cross(angular,arms)
        local_v -= np.average(local_v,axis=0,weights=self.m)
        relative_h = np.cross(r,self.m[:,None]*local_v) + (inertia @ angular[:,:,None])[:,:,0]
        omega = np.linalg.solve(locked,frame.inv().apply(world_h)-relative_h.sum(axis=0))
        poses = np.column_stack((center+frame.apply(r),(frame*Rotation.from_matrix(basis)).as_quat()))
        twists = np.column_stack((world_v+frame.apply(np.cross(omega,r)+local_v),frame.apply(omega+angular)))
        self._writer.write(state, poses, twists)

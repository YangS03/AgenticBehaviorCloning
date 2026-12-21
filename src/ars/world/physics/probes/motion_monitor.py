"""Per-call rigid motion observations, sampled by the physics owner."""
import math

import numpy as np

from ars.base.contracts.scene.rules import body_index, listing, resolve, short_names
from ars.base.contracts.world_frame import UP, rotation_matrix
from ars.world.physics.probes import contact_forces
from ars.base.sim.solvers import mujoco_solver
from ars.world.physics.probes.joint_torques import joint_effort_range, limited_actuator

NEWTON_UNLIMITED = 1e6  # newton.ModelBuilder.JointDofConfig().effort_limit: Newton's joint range when none is declared


def robot_links(labels, instance, links):
    """The body labels of robot `instance` that `links` name: a leaf (`rh_ffdistal`), `<instance>/<leaf>` or the full
    label, as ars_frames and ars_robot_model name them; a composed robot's labels nest (`hand/<part>/.../<leaf>`).
    Unknown: the error lists the instance's links."""
    labels = [str(v) for v in labels]
    prefix = instance + '/'
    out = set()
    for link in links:
        name = link if link.startswith(prefix) else prefix + link
        try:
            out.add(labels[resolve(labels, name)])
        except ValueError:
            raise ValueError(f'unknown robot link: {link}; links of {instance}: '
                             f'{listing(short_names(labels, prefix)) or "none"}') from None
    return out


class MotionMonitor:
    def __init__(self, execution, payload):
        self.execution = e = execution
        # Boundary checkpoints capture the substep clock and both state buffers in either parity.
        if e.checkpoint_protocol == 'operations' or e.config.host or e.config.fba_coupling:
            raise ValueError('substep motion monitoring requires native physics without operation checkpoints or Host/FBA coupling')
        if getattr(e,'layout',None) is not None or e.model.world_count>1:
            raise ValueError('motion monitoring requires a single world')
        self.instance = payload['instance']
        self.conditions = payload.get('stop_if', [])
        if isinstance(self.conditions,dict):
            self.conditions = [self.conditions]
        self.observe = payload.get('observe', [])
        self.names = list(e.model.body_label)
        self.bodies = {}
        self.initial = {}
        self.efforts = {}
        self.masks = {}
        self.pairs = {}
        self.truncated = False
        self.incomplete = None
        self.substep = 0
        self.hit = self.reason = None
        self.finished = None
        self.pair_info = None
        self.staging = None  # pinned readback buffers and per-buffer graphs (_readback)
        self.force_guard = any('max_force_N' in c for c in self.conditions)
        self.contacts = contact_forces.ContactSample(e) if self.observe or self.force_guard else None
        self.pose_terms = any('entity' in c for c in self.conditions)
        self.local_up = {}
        positions = e.state_0.body_q.numpy() if self.pose_terms or self.observe else None
        for name in [*self.observe, *(c['entity'] for c in self.conditions if 'entity' in c)]:
            index = body_index(self.names, name)
            self.bodies[name] = index
            self.initial[name] = positions[index].copy()
        for i,c in enumerate(self.conditions):
            if 'tilt_rad' in c:
                name = c['entity']
                self.local_up[name] = np.asarray(rotation_matrix(self.initial[name][3:])).T @ UP
            if 'shape_pair' in c:
                contact_forces.validate_shape_pair(e,c['shape_pair'])
            elif 'max_force_N' in c:
                body_labels = [self.names[b] if b>=0 else 'world' for b in self.contacts.body]
                own = np.array([n.startswith(self.instance+'/') for n in body_labels],dtype=bool)
                links = own
                if 'links' in c:
                    wanted = robot_links(self.names, self.instance, c['links'])
                    links = np.array([n in wanted for n in body_labels],dtype=bool)
                against = ~own
                if 'against' in c:
                    name = c['against']
                    def matches(n):return n==name or n.startswith(name+'/')
                    against = np.array([matches(b) or matches(s) for b,s in zip(body_labels,e.model.shape_label)],dtype=bool)
                    if not against.any():raise ValueError('unknown contact entity: '+name)
                self.masks[i] = links,against
            if 'actuator' in c:
                rigid,index = limited_actuator(e,self.instance,c['actuator'])
                self.efforts[i] = (rigid,'actuator_force',index,rigid.mj_model.actuator_forcerange[index])
            elif 'joint' in c:
                rigid = mujoco_solver(e.solver)
                if rigid is None or e.model.world_count>1:raise ValueError('joint effort requires single-world MuJoCo')
                binding = next((b for b in e.model_bindings if b.instance==self.instance),None)
                if binding is None or c['joint'] not in binding.dofs:raise ValueError('unknown robot joint: '+c['joint'])
                dofs = np.flatnonzero(rigid.mjc_dof_to_newton_dof.numpy()[0]==binding.dofs[c['joint']])
                if len(dofs)!=1:raise ValueError('joint has no individual native DOF')
                index = int(dofs[0])
                limits = joint_effort_range(rigid.mj_model,int(rigid.mj_model.dof_jntid[index]),NEWTON_UNLIMITED)
                if limits is None:raise ValueError('joint has no declared effort limit')
                self.efforts[i] = (rigid,'qfrc_actuator',index,limits)

    def _readback(self, state):
        """One device wait for everything this substep's checks read. On MuJoCo-Warp the contact decode and the copies
        of the contact rows, poses, clock and efforts into pinned memory are queued together (a captured graph per
        state buffer in CUDA graph mode) and waited for once; the check values are the same arrays the per-field
        readbacks returned. Returns the host views, or None on MuJoCo C (read directly from mj_data)."""
        rigid = mujoco_solver(self.execution.solver)
        if rigid is None or rigid.use_mujoco_cpu or not self.execution.model.device.is_cuda:
            return None
        import warp as wp
        e = self.execution
        if self.staging is None:
            pinned = lambda array:wp.empty(array.shape,dtype=array.dtype,device='cpu',pinned=True)
            efforts = [getattr(owner.mjw_data,field) for owner,field,_,_ in self.efforts.values()]
            self.staging = dict(graphs={},poses=pinned(state.body_q) if self.pose_terms else None,
                                time=pinned(rigid.mjw_data.time) if any('shape_pair' in c for c in self.conditions) else None,
                                efforts={id(array):(array,pinned(array)) for array in efforts})
        staging = self.staging
        def stage():
            if self.contacts:self.contacts.stage()
            if staging['poses'] is not None:wp.copy(staging['poses'],state.body_q)
            if staging['time'] is not None:wp.copy(staging['time'],rigid.mjw_data.time)
            for array,host in staging['efforts'].values():wp.copy(host,array)
        # Per state buffer: 'first' (ran eager once, which loads the kernel module), then its captured graph, or
        # 'eager' when graphs are off or the capture failed.
        key = id(state), state.body_q.ptr
        mode = staging['graphs'].get(key)
        if mode is None:
            graphs = e.use_cuda_graph and e.model.device.stream.cuda_stream is not None
            staging['graphs'][key] = 'first' if graphs else 'eager'
            stage()
        elif mode == 'first':
            try:
                with wp.ScopedCapture(device=e.model.device) as capture:
                    stage()
            except Exception:
                staging['graphs'][key] = 'eager'
                stage()
            else:
                staging['graphs'][key] = capture.graph
                wp.capture_launch(capture.graph)
        elif mode == 'eager':
            stage()
        else:
            wp.capture_launch(mode)
        wp.synchronize_device(e.model.device)
        return staging

    def sample(self, state, within_step):
        self.substep += 1
        forces = {}
        staged = self._readback(state)
        if self.contacts:
            sample,error = self.contacts.read(staged=staged is not None)
            if error:
                self.incomplete = error
                if self.force_guard:
                    self.reason = error
                    return True
            else:
                shapes,magnitudes = sample
                a,b = shapes.T
                for i,(links,against) in self.masks.items():
                    left,right = links[a] & against[b], links[b] & against[a]
                    if not (left.any() or right.any()):
                        forces[i] = 0.
                        continue
                    bodies = self.contacts.body[np.r_[a[left],b[right]]]
                    totals = np.bincount(bodies,weights=np.r_[magnitudes[left],magnitudes[right]])
                    forces[i] = float(totals.max(initial=0.))
                for i,c in enumerate(self.conditions):
                    if 'shape_pair' in c:
                        first,second = c['shape_pair']
                        mask = ((a==first) & (b==second)) | ((a==second) & (b==first))
                        forces[i] = float(magnitudes[mask].sum())
                        rigid = self.contacts.rigid
                        clock = (rigid.mj_data.time if rigid.use_mujoco_cpu else
                                 (staged['time'] if staged else rigid.mjw_data.time).numpy()[0])
                        self.pair_info = len(a),within_step,float(clock),forces[i]
                if self.observe and len(a):
                    self.record_pairs(a,b,magnitudes)
        poses = ((staged['poses'] if staged else state.body_q).numpy() if self.pose_terms else None)
        for i,c in enumerate(self.conditions):
            if 'max_force_N' in c:
                key,value = 'max_force_N',forces[i]
            elif 'entity' in c:
                name = c['entity']
                pose = poses[self.bodies[name]]
                origin = self.initial[name]
                if 'tilt_rad' in c:
                    axis = np.asarray(rotation_matrix(pose[3:])) @ self.local_up[name]
                    key,value = 'tilt_rad',math.atan2(np.linalg.norm(np.cross(axis,UP)),axis @ UP)
                else:
                    key,value = 'displacement_m',float(np.linalg.norm(pose[:3]-origin[:3]))
            else:
                rigid,field,index,limits = self.efforts[i]
                if rigid.use_mujoco_cpu:values = getattr(rigid.mj_data,field)
                else:
                    array = getattr(rigid.mjw_data,field)
                    values = (staged['efforts'][id(array)][1] if staged else array).numpy()[0]
                force = float(values[index])
                limit = float(limits[int(force>=0)])
                key,value = 'effort_fraction',abs(force/limit) if limit else 0.
            if value >= c[key]:
                self.hit = dict(index=i,condition=c,substep=self.substep,value=value)
                self.reason = "contact force threshold" if key=="max_force_N" else key
                return True
        return False

    def record_pairs(self,a,b,forces):
        model = self.execution.model
        n = model.shape_count
        codes = np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b)
        unique,first,inverse = np.unique(codes,return_index=True,return_inverse=True)
        totals = np.bincount(inverse,weights=forces)
        for idx in np.argsort(first):
            force = float(totals[idx])
            if force<=0:continue
            code = int(unique[idx])
            if code in self.pairs:
                row = self.pairs[code]
                row['peak_force_N'] = max(row['peak_force_N'],force)
            elif len(self.pairs)<32:
                pair = divmod(code,n)
                self.pairs[code] = dict(shape_pair=list(pair),shapes=[model.shape_label[k][:96] for k in pair],
                                        peak_force_N=force,first_contact_substep=self.substep)
            else:self.truncated = True

    def end_topology(self):
        self.reason = self.incomplete = 'topology changed'
        self.finished = self.result()

    def result(self):
        if self.finished is not None:
            return self.finished
        data = dict(stop=self.hit,substeps_advanced=self.substep)
        if self.observe:
            with self.execution.read_state() as state:
                poses, velocities = state.body_q.numpy(), state.body_qd.numpy()
                data['observed'] = {name:dict(pose=[round(float(x),5) for x in poses[i]],
                    linear_velocity=[round(float(x),5) for x in velocities[i][:3]],
                    angular_velocity=[round(float(x),5) for x in velocities[i][3:]])
                    for name in self.observe for i in [self.bodies[name]]}
            data['contact_summary'] = dict(pairs=list(self.pairs.values()),truncated=self.truncated,complete=not (self.truncated or self.incomplete))
            if self.incomplete:data['contact_summary']['reason'] = self.incomplete
        return data

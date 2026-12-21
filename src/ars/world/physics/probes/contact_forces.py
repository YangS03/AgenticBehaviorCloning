"""Read the last solved rigid contacts under Execution's owner/device lock.

No collision, forward dynamics or integration is run by this query. Forces act on
the second geom; the first receives the opposite wrench at the same point. Each contact
also carries the relative velocity of the second shape's body at the contact point
(contact_slip: the MuJoCo 4 contact sensor linvel/angvel), split into slip and normal parts.
"""
from ars.base.contracts.physics.seam import CONTACTS_AFTER_RESTORE, MUJOCO_CAPACITY_BITS
from ars.base.contracts.physics.threads import is_thread_part
from ars.base.sim.solvers import mujoco_solver

SCHEMA = 'ars.contact-forces.v1'


def validate_shape_pair(execution, pair):
    """Validate explicit model shape identities without collision or stepping."""
    if any(i >= execution.model.shape_count for i in pair):
        raise ValueError('unknown shape index')


def read_contact_forces(execution, state, *, max_contacts=256, substep=None):
    """Single-world solver sample; caller holds ``execution.read_state()``."""
    import mujoco
    import numpy as np
    if type(max_contacts) is not int or not 1 <= max_contacts <= 4096:
        raise ValueError('max_contacts must be in [1,4096]')
    rigid = mujoco_solver(execution.solver)
    result = dict(schema=SCHEMA, generation=execution.generation, step=execution.step_count,
                  time_s=execution.sim_time, supported=False, sample_valid=False,
                  backend=None, contacts=[], contact_count=None, returned_count=0,
                  truncated=False, complete=False, sample=None,
                  units=dict(position='m', force='N', torque='N*m', time='s', velocity='m/s', angular_velocity='rad/s'),
                  sign_convention='wrench on shapes[1] from shapes[0]; opposite on shapes[0]; normal points 0 to 1; '
                                  'velocities of shapes[1] relative to shapes[0] (normal_velocity > 0: separating)')
    if rigid is None:
        result['reason'] = 'requires a MuJoCo rigid solver'
        return result
    result['backend'] = 'mujoco' if rigid.use_mujoco_cpu else 'mujoco_warp'
    if getattr(execution, 'layout', None) is not None or execution.model.world_count > 1:
        result['reason'] = 'only single-world contact readout is supported'
        return result
    if execution.checkpoint_protocol == 'operations':
        result['reason'] = 'checkpoint mode has no shared CPU/CUDA contact sample validity contract'
        return result
    if not execution.checkpoint_derived_valid:
        result['reason'] = CONTACTS_AFTER_RESTORE
        return result
    if int(rigid.mj_model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4):
        result['reason'] = 'RK4 internal-stage contact sampling is unsupported'
        return result
    result['supported'] = True
    if execution.step_count == 0 and substep is None:
        result['reason'] = 'no completed physics step since initialization or reset'
        return result
    if not rigid.use_mujoco_cpu and any(int(v) & MUJOCO_CAPACITY_BITS for v in rigid.mjw_data.overflow.numpy()):
        result['reason'] = 'MuJoCo-Warp solver capacity overflow'
        return result
    rows, count, solver_time = _contacts(rigid, max_contacts)
    mapping = rigid.mjc_geom_to_newton_shape.numpy()[0]
    model = execution.model
    shape_body = model.shape_body.numpy()

    def identity(geom):
        if not 0 <= int(geom) < len(mapping):
            raise ValueError('contact does not identify two rigid solver geoms')
        shape = int(mapping[geom])
        if shape < 0:
            raise ValueError('solver contact geom has no Newton shape mapping')
        body = int(shape_body[shape])
        return dict(geom_index=int(geom), shape_index=shape, shape=str(model.shape_label[shape]),
                    body_index=body, body=str(model.body_label[body]) if body >= 0 else 'world')

    contacts = []
    for index, geoms, point, frame, wrench, dim, active, linear, angular, friction in rows:
        force = wrench[:3] @ frame
        torque = wrench[3:] @ frame
        normal_velocity = float(linear @ frame[0])
        slip = linear - normal_velocity * frame[0]
        if not np.isfinite(np.concatenate((point, frame.ravel(), wrench, linear, angular))).all():
            result['reason'] = 'nonfinite solver contact sample'
            return result
        # Equivalent uniform disk with the same spin/sliding friction limits.
        radius = 1.5 * friction[2] / friction[0] if dim >= 4 and friction[0] > 0 else 0.
        area = float(np.pi * radius**2) if active and wrench[0] > 0 else 0.
        contacts.append(dict(equivalent_patch_area_m2=area, contact_index=index, shapes=[identity(g) for g in geoms],
                             point_world_m=point.tolist(), normal_world=frame[0].tolist(),
                             force_normal_N=float(wrench[0]), force_tangent_world_N=(force-wrench[0]*frame[0]).tolist(),
                             force_world_N=force.tolist(), torque_world_Nm=torque.tolist(),
                             slip_velocity_world_mps=slip.tolist(), slip_speed_mps=float(np.linalg.norm(slip)),
                             normal_velocity_mps=normal_velocity, angular_velocity_world_radps=angular.tolist(),
                             condim=dim, constraint_active=active))
    dt = 1. / (execution.config.control_hz * execution.config.substeps)
    result.update(sample_valid=True, contact_count=count, returned_count=len(contacts),
                  contacts=contacts, truncated=count > len(contacts), complete=count == len(contacts),
                  sample=dict(control_step=execution.step_count+int(substep is not None),
                              substep=substep or execution._last_substep,
                              time_s=execution.sim_time+((substep or 0)-1)*dt, substep_s=dt, solver_time_s=solver_time,
                              phase='last physics substep, before integration'))
    return result


def contact_pairs(execution, max_contacts=4096):
    """The contact sample a contact_force Goal leaf reads (base.tasks.measures): {valid, reason, pairs: [[body_a,
    body_b, contacts, summed |normal force| N]]} over the constraint-active contacts of the last solved step. Before
    the first solved step after reset pairs is empty and valid; restored, unsupported and truncated samples are invalid."""
    with execution.read_state() as state:
        sample = read_contact_forces(execution, state, max_contacts=max_contacts)
    reason = sample.get('reason', '')
    if not sample['sample_valid']:
        return dict(valid=sample['supported'] and reason.startswith('no completed physics step'), reason=reason, pairs=[])
    if sample['truncated'] or not sample['complete']:
        return dict(valid=False, reason=f"more than {max_contacts} contacts", pairs=[])
    pairs = {}
    patches = {}
    for contact in sample['contacts']:
        if not contact['constraint_active']:continue
        key = tuple(sorted(s['body'] for s in contact['shapes']))
        if area := contact.get('equivalent_patch_area_m2', 0.):
            patches[key] = max(patches.get(key, 0.), area)
        count, force = pairs.get(key, (0, 0.))
        pairs[key] = (count+1, force+abs(contact['force_normal_N']))
    result = dict(valid=True, reason='', pairs=[[a, b, n, f] for (a, b), (n, f) in sorted(pairs.items())])
    if patches:
        result['patches'] = [[a, b, area] for (a, b), area in sorted(patches.items())]
    return result


class ContactSample:
    """Static shape identities and last-solve contact force magnitudes.

    On MuJoCo-Warp, stage() queues the force decode and one copy of the capacity flags, the contact count, the contact
    geoms and the wrenches into pinned host memory, with no wait and nothing the host must decide first, so it can be
    captured in a CUDA graph; read() decodes the staged rows after one device wait instead of four readbacks."""
    limit = 4096

    def __init__(self,e):
        import mujoco
        import numpy as np
        self.rigid = rigid = mujoco_solver(e.solver)
        if rigid is None:raise ValueError('contact monitoring requires MuJoCo')
        if rigid.mj_model.opt.integrator==mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError('RK4 internal-stage contact sampling is unsupported')
        self.mapping = rigid.mjc_geom_to_newton_shape.numpy()[0]
        self.body = e.model.shape_body.numpy()
        thread = np.array([is_thread_part(label) for label in e.model.shape_label], dtype=bool)
        self.thread = thread if thread.any() else None
        if not rigid.use_mujoco_cpu:
            import warp as wp
            d = rigid.mjw_data
            if not d.contact.geom.is_contiguous:raise TypeError('mujoco_warp contact.geom: expected a contiguous array')
            self.device = e.model.device
            # Rows past min(limit, naconmax) are never read: a larger count is an error before any row is used.
            self.rows = min(self.limit,int(d.naconmax))
            self.wrenches = wp.zeros(max(1,self.rows),dtype=wp.spatial_vector,device=self.device)
            self.geoms = wp.array(ptr=d.contact.geom.ptr,dtype=wp.int32,shape=(2*int(d.naconmax),),device=self.device)
            self.geoms._ref = d.contact.geom
            pinned = lambda shape,dtype:wp.empty(shape,dtype=dtype,device='cpu',pinned=True)
            self.host = dict(overflow=pinned(d.overflow.shape,wp.int32),nacon=pinned(1,wp.int32),
                             geoms=pinned(max(2,2*self.rows),wp.int32),wrenches=pinned(max(1,self.rows),wp.spatial_vector))

    def stage(self):
        """Queue this sample's device work and host copies on the current stream (MuJoCo-Warp only; capturable)."""
        import warp as wp
        from ars.world.physics.probes.contact_kernels import contact_wrenches
        rigid,host = self.rigid,self.host
        m,d = rigid.mjw_model,rigid.mjw_data
        if self.rows:
            c = d.contact
            wp.launch(contact_wrenches,dim=self.rows,device=self.device,
                      inputs=[m.opt.cone,c.frame,c.friction,c.dim,c.efc_address,c.worldid,c.adhesion,d.efc.force,
                              d.nacon,d.overflow,int(MUJOCO_CAPACITY_BITS)],outputs=[self.wrenches])
            wp.copy(host['geoms'],self.geoms,count=2*self.rows)
            wp.copy(host['wrenches'],self.wrenches,count=self.rows)
        wp.copy(host['overflow'],d.overflow)
        wp.copy(host['nacon'],d.nacon)

    def read(self,staged=False):
        """staged=True: stage() ran for this sample and the device has completed it."""
        import mujoco
        import numpy as np
        rigid = self.rigid
        if rigid.use_mujoco_cpu:
            d = rigid.mj_data
            n = d.ncon
        else:
            d = rigid.mjw_data
            if not staged:
                import warp as wp
                self.stage()
                wp.synchronize_device(self.device)
            host = self.host
            if np.any(host['overflow'].numpy() & MUJOCO_CAPACITY_BITS):
                return None,'MuJoCo-Warp solver capacity overflow'
            n = int(host['nacon'].numpy()[0])
            if n>d.naconmax:return None,'solver contact capacity exceeded'
        if n>self.limit:return None,'contact count exceeds 4096'
        if rigid.use_mujoco_cpu:
            geoms = d.contact.geom
            wrenches = np.empty((n,6))
            for i in range(n):
                mujoco.mj_contactForce(rigid.mj_model,d,i,wrenches[i])
        elif n:
            geoms = host['geoms'].numpy()[:2*n].reshape(n,2)
            wrenches = host['wrenches'].numpy()[:n]
        else:
            return (np.empty((0,2),dtype=int),np.empty(0)),None
        if not np.isfinite(wrenches).all():return None,'nonfinite solver contact force'
        if np.any(geoms<0) or np.any(geoms>=len(self.mapping)):return None,'unknown contact geom'
        shapes = self.mapping[geoms]
        if np.any(shapes<0):return None,'unmapped contact shape'
        if self.thread is not None:
            kept = ~self.thread[shapes].any(axis=1)
            shapes,wrenches = shapes[kept],wrenches[kept]
        return (shapes,np.linalg.norm(wrenches[:,:3].astype(float,copy=False),axis=1)),None


def normal_contact_loads(rigid, limit=4096):
    """Active rigid geom pairs, world points, normals and compressive force in N."""
    rows, count, _ = _contacts(rigid, limit, velocities=False)
    if count > limit:
        raise ValueError(f'more than {limit} contacts')
    return [(geoms, point, frame[0], wrench[0])
            for _, geoms, point, frame, wrench, _, active, _, _, _ in rows
            if active and min(geoms) >= 0 and wrench[0] > 0]


def body_contact_forces(rigid, model, *, limit=4096):
    """[(body a, body b, world force on b in N)] of the last solved constraint-active rigid contacts of a single-world
    MuJoCo solver (C or Warp), a and b Newton body indices (-1: a shape on no body). Flex contacts (no rigid geom pair)
    are left out; no relative velocities are computed. Raises ValueError past `limit` contacts."""
    import numpy as np
    rows, count, _ = _contacts(rigid, limit, velocities=False)
    if count > limit:
        raise ValueError(f'more than {limit} contacts')
    mapping = rigid.mjc_geom_to_newton_shape.numpy()[0]
    shape_body = model.shape_body.numpy()
    body = lambda g: int(shape_body[mapping[g]]) if mapping[g] >= 0 else -1
    return [(body(geoms[0]), body(geoms[1]), np.asarray(wrench[:3] @ frame, dtype=np.float64))
            for _, geoms, _, frame, wrench, _, active, _, _, _ in rows if active and min(geoms) >= 0]


def _contacts(rigid, limit, velocities=True):
    """Rows, count and time of _solver_contacts without the contacts of a thread's first turn, which are part of the
    thread and not of the scene's geometry."""
    rows, count, time = _solver_contacts(rigid, limit, velocities)
    if not rows or not rigid.mj_model.npair:
        return rows, count, time
    mapping, labels = rigid.mjc_geom_to_newton_shape.numpy()[0], rigid.model.shape_label
    thread = lambda geom: geom >= 0 and mapping[geom] >= 0 and is_thread_part(labels[mapping[geom]])
    kept = [row for row in rows if not any(thread(geom) for geom in row[1])]
    return kept, count - (len(rows) - len(kept)), time


def _solver_contacts(rigid, limit, velocities=True):
    """velocities=False: no relative velocities (zeros), so flex contacts are not refused."""
    import numpy as np
    from ars.world.physics.probes.contact_slip import relative_velocities
    if rigid.use_mujoco_cpu:
        import mujoco
        d = rigid.mj_data
        rows = []
        linear, angular = (relative_velocities(rigid, min(d.ncon, limit)) if velocities
                           else (np.zeros((min(d.ncon, limit), 3)),) * 2)
        for i in range(min(d.ncon, limit)):
            c = d.contact[i]
            wrench = np.zeros(6)
            mujoco.mj_contactForce(rigid.mj_model, d, i, wrench)
            rows.append((i, c.geom, c.pos, c.frame.reshape(3, 3), wrench, int(c.dim), int(c.efc_address) >= 0,
                         linear[i], angular[i], c.friction))
        return rows, int(d.ncon), float(d.time)
    import mujoco_warp
    import warp as wp
    d = rigid.mjw_data
    count = int(d.nacon.numpy()[0])
    if count > d.naconmax:
        raise ValueError('solver contact capacity exceeded')
    size = min(count, limit)
    if not size:
        return [], count, float(d.time.numpy()[0])
    c = d.contact
    world = c.worldid.numpy()[:size]
    if np.any(world != 0):
        raise ValueError('single-world contact buffer contains another world')
    ids = wp.array(np.arange(size, dtype=np.int32), dtype=wp.int32, device=rigid.model.device)
    forces = wp.zeros(size, dtype=wp.spatial_vector, device=rigid.model.device)
    # Official API decodes pyramidal/elliptic cones, condim and adhesion from efc.force.
    mujoco_warp.contact_force(rigid.mjw_model, d, ids, False, forces)
    linear, angular = relative_velocities(rigid, size) if velocities else (np.zeros((size, 3)),) * 2
    geoms, points, frames = c.geom.numpy(), c.pos.numpy(), c.frame.numpy()
    dims, addresses, values = c.dim.numpy(), c.efc_address.numpy(), forces.numpy()
    frictions = c.friction.numpy()
    rows = [(i, geoms[i], points[i], frames[i], values[i], int(dims[i]), int(addresses[i, 0]) >= 0, linear[i], angular[i], frictions[i])
            for i in range(size)]
    return rows, count, float(d.time.numpy()[0])

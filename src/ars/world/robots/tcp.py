"""Per-instance TCP kinematics; scratch never replaces live state."""
import math


from ars.base.contracts.robots.actuation import joint_servo, position_law


def _fixed_base(model, binding):
    # Other scene entities, including free objects, never affect instance kinematics.
    import newton
    allowed = {int(newton.JointType.FIXED), int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC)}
    types = model.joint_type.numpy()
    prefix = binding.instance + "/"
    return all(int(types[i]) in allowed for i, label in enumerate(model.joint_label) if label.startswith(prefix))


def _rotate(q, v):
    # Rotate v by an xyzw quaternion.
    x, y, z, w = (float(c) for c in q)
    tx, ty, tz = 2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])
    return [v[0]+w*tx+y*tz-z*ty, v[1]+w*ty+z*tx-x*tz, v[2]+w*tz+x*ty-y*tx]


def jaw_opening(body_q, tips):
    """Live jaw opening (m) of one gripper channel from its descriptor `tips` and the published body poses (xyzw):
    the right pad point's distance from the left pad along the left pad normal (0 touching, < 0 pressed together)."""
    def point(tip):
        body, local = body_q[tip['body_index']], tip['local_pose']
        return [body[i] + v for i, v in enumerate(_rotate(body[3:7], local[:3]))]
    left, right = tips['left_tip'], tips['right_tip']
    normal = _rotate(body_q[left['body_index']][3:7], _rotate(left['local_pose'][3:7], [0., 0., 1.]))
    a, b = point(left), point(right)
    return sum((b[i] - a[i]) * normal[i] for i in range(3))


def gripper_motion(model, binding, names):
    """Finger motion facts read from the compiled model so a UI handle follows the gripper's own joints.

    Each finger joint gives its child body, joint kind, axis, anchor and centre of mass (`point`, where a handle
    can sit on the link even when the mesh origin is on the joint) in that body's frame, and the
    linear map joint = q_at_zero + dq_dctrl * ctrl. The driven joints of one actuator move together (q), so
    length = C*q with C = gear or the tendon's sum(coef). Position servos (affine bias) use the static balance
    C*(gain*ctrl + bias0 + bias1*C*q) = sum(k_j*(q - springref_j)) with the joints' passive stiffness k_j;
    other actuators map ctrlrange onto the joint limits. Fingers coupled by an
    enabled linear joint equality (q1 = c0 + c1*q2, e.g. a mirrored second finger) are followed from the
    driven joints, chains included. None when unsupported.
    """
    import newton
    native = model.mujoco
    a = {name: getattr(native, 'actuator_'+name).numpy() for name in ('trntype', 'trnid', 'gaintype', 'biastype', 'gainprm', 'biasprm', 'gear', 'ctrlrange', 'ctrlspec')}
    kinds = {int(newton.JointType.PRISMATIC): 'prismatic', int(newton.JointType.REVOLUTE): 'revolute'}
    jtype = model.joint_type.numpy(); axis = model.joint_axis.numpy(); child = model.joint_child.numpy(); frame = model.joint_X_c.numpy(); com = model.body_com.numpy()
    start = model.joint_qd_start.numpy(); lower = model.joint_limit_lower.numpy(); upper = model.joint_limit_upper.numpy()
    by_dof = {int(start[j]): j for j in range(model.joint_count)}
    driven = {}  # joint -> (actuator, dq_dctrl, q_at_zero, mapping)
    for name in names:
        i = binding.actuators[name]; kind = int(a['trntype'][i]); target = int(a['trnid'][i][0])
        if kind == 0 and target in by_dof:
            joints = [(by_dof[target], float(a['gear'][i][0]))]
        elif kind == 2 and hasattr(native, 'tendon_joint'):
            adr = int(native.tendon_joint_adr.numpy()[target]); count = int(native.tendon_joint_num.numpy()[target])
            members = native.tendon_joint.numpy(); coefs = native.tendon_coef.numpy()
            joints = [(int(members[k]), float(coefs[k])) for k in range(adr, adr+count)]
        else:
            return None
        total = sum(c for _, c in joints)
        if not joints or abs(total) < 1e-12:
            return None
        servo = position_law(*(a[f][i] for f in ('gaintype', 'biastype', 'gainprm', 'biasprm', 'ctrlspec')))
        stiffness = getattr(native, 'dof_passive_stiffness', None); springref = getattr(native, 'dof_springref', None)
        stiffness = stiffness.numpy() if stiffness is not None else None; springref = springref.numpy() if springref is not None else None
        spring = sum(float(stiffness[int(start[j])]) for j, _ in joints) if stiffness is not None else 0.
        preload = sum(float(stiffness[int(start[j])])*float(springref[int(start[j])]) for j, _ in joints) if stiffness is not None and springref is not None else 0.
        for joint, _ in joints:
            dof = int(start[joint])
            if servo:
                denominator = spring - total*total*servo[2]
                slope = total*servo[0]/denominator; zero = (total*servo[1] + preload)/denominator
            else:
                c0, c1 = (float(v) for v in a['ctrlrange'][i])
                if c1 == c0:
                    return None
                slope = (float(upper[dof])-float(lower[dof]))/(c1-c0); zero = float(lower[dof])-slope*c0
            driven[joint] = (name, slope, zero, 'position_servo' if servo else 'ctrlrange_to_limit')
    # Joint equalities (MuJoCo type JOINT on joint objects): joint1 = poly(joint2); only linear ones are followed.
    if getattr(native, 'equality_constraint_count', 0):
        rows = zip(native.equality_constraint_type.numpy(), native.equality_constraint_objtype.numpy(), native.equality_constraint_enabled.numpy(),
                   native.equality_constraint_joint1.numpy(), native.equality_constraint_joint2.numpy(), native.equality_constraint_polycoef.numpy())
        links = [(int(j1), int(j2), float(p[0]), float(p[1])) for t, o, on, j1, j2, p in rows
                 if int(t) == 2 and int(o) == 3 and bool(on) and int(j2) >= 0 and all(abs(float(c)) < 1e-12 for c in p[2:]) and abs(float(p[1])) > 1e-12]
        changed = True
        while changed:
            changed = False
            for j1, j2, c0, c1 in links:
                if j2 in driven and j1 not in driven:
                    name, slope, zero, _ = driven[j2]; driven[j1] = (name, c1*slope, c0+c1*zero, 'joint_equality'); changed = True
                elif j1 in driven and j2 not in driven:
                    name, slope, zero, _ = driven[j1]; driven[j2] = (name, slope/c1, (zero-c0)/c1, 'joint_equality'); changed = True
    qstart = model.joint_q_start.numpy(); names_by_q = {int(i): n for n, i in (getattr(binding, 'coordinates', None) or {}).items()}
    fingers = []
    for joint, (name, slope, zero, mapping) in driven.items():
        if int(jtype[joint]) not in kinds:
            return None
        dof = int(start[joint])
        fingers.append({'actuator': name, 'joint': names_by_q.get(int(qstart[joint])), 'body_index': int(child[joint]), 'kind': kinds[int(jtype[joint])],
                        'axis': _rotate(frame[joint][3:], [float(v) for v in axis[dof]]), 'anchor': [float(v) for v in frame[joint][:3]],
                        'point': [float(v) for v in com[int(child[joint])]],
                        'dq_dctrl': slope, 'q_at_zero': zero, 'limit': [float(lower[dof]), float(upper[dof])], 'mapping': mapping})
    return {'actuators': list(names), 'fingers': fingers} if fingers else None


def descriptors(execution, *, worlds=False):
    """TCP frames of fixed-base imported instances; Fleet frames are listed only on request."""
    if hasattr(execution,'layout') and not worlds:return []
    model=execution.model
    bodies=model.shape_body.numpy();poses=model.shape_transform.numpy()
    # Per instance and once, not per binding: a replicated layout has one binding per world (per-binding scans of the
    # whole model were quadratic in the worlds).
    result=[];fixed={};attributes=None
    for binding in execution.model_bindings:
        semantics=binding.semantics
        mounted = getattr(binding, 'support', {}) and semantics.get('tcp_frames')
        if binding.instance not in fixed:fixed[binding.instance]=_fixed_base(model,binding)
        if not mounted and not fixed[binding.instance]:continue
        frames=semantics.get('tcp_frames') or {'default':dict(site=semantics.get('tcp',{}).get('site','ars_tcp'),joints=semantics.get('joint_groups',{}).get('arm',[]),actuators=semantics.get('channels',{}).get('arm',{}).get('actuators',[]))}
        for frame_name,frame in frames.items():
            site=frame['site'];joints=frame['joints'];actuators=frame['actuators']
            if site not in binding.sites or not joints or len(joints)!=len(actuators):continue
            # Refuse channels that are not one-to-one native position servos.
            # Finite bias0 is additive feedforward; ctrl remains the joint position target.
            if attributes is None:
                native=model.mujoco
                attributes={name:getattr(native,'actuator_'+name).numpy() for name in ('trnid','trntype','dyntype','gaintype','biastype','gear','gainprm','biasprm','ctrlspec')}
            # Newton 1.9 offsets actuator targets per instance and per replicated world: global DOF indices, like the bindings.
            valid=True
            for joint,actuator in zip(joints,actuators,strict=True):
                i=binding.actuators[actuator];a=attributes
                law=position_law(*(a[f][i] for f in ('gaintype','biastype','gainprm','biasprm','ctrlspec')))
                valid &= (int(a['trnid'][i][0])==binding.dofs[joint] and int(a['trntype'][i])==0
                          and joint_servo(a['dyntype'][i],a['gear'][i],law))
            if not valid:continue
            index=binding.sites[site]
            channels=semantics.get('channels',{});ranges=binding.ranges
            if 'gripper' in frame:
                channels={'arm':{'actuators':actuators},'gripper':{**next((c for c in channels.values() if c['actuators'] == frame['gripper']), {}), 'actuators':frame['gripper']}}
                ranges={name:binding.ranges[name] for name in [*actuators,*frame['gripper']]}
            entry={'instance':binding.instance,'tcp':frame_name,'site':site,'shape_index':index,'body_index':int(bodies[index]),
                'local_pose':poses[index].tolist(),'mount_pose':list(binding.mount_pose),'joints':joints,'actuators':actuators,
                'ranges':ranges,'channels':channels,'world_id':binding.world_id}
            if binding.source.get('controller_mode'):entry['controller_mode']=binding.source['controller_mode']
            tips={name:{side:dict(body_index=int(bodies[binding.sites[t['site']]]),local_pose=poses[binding.sites[t['site']]].tolist())
                        for side,t in pair.items()} for name,pair in (semantics.get('gripper_tips') or {}).items()
                  if all(t['site'] in binding.sites for t in pair.values())
                  and any(c.get('actuators')==semantics['channels'][name]['actuators'] for c in channels.values())}
            if tips:entry['tips']=tips
            # Replicated (Fleet) layouts: gripper facts are not derived.
            gripper=channels.get('gripper',{}).get('actuators') or []
            if gripper and not hasattr(execution,'layout'):
                facts=gripper_motion(model,binding,gripper)
                if facts:entry['gripper']=facts
            result.append(entry)
    return result


def pose(execution,descriptor):
    import warp as wp
    with execution.read_state() as state:
        local=wp.transform(*descriptor['local_pose'][:3],*descriptor['local_pose'][3:])
        body=state.body_q.numpy()[descriptor['body_index']]
        return list(wp.transform_multiply(wp.transform(*body),local))


def residual(actual,target):
    position=math.sqrt(sum((a-b)**2 for a,b in zip(actual[:3],target[:3])))
    dot=abs(sum(a*b for a,b in zip(actual[3:],target[3:])))
    norms=math.sqrt(sum(a*a for a in actual[3:])*sum(b*b for b in target[3:]))
    return position,2*math.acos(min(1.,dot/norms))


class TcpSolver:
    """Bounded kinematics on the instance's own prepared model, never the whole scene.

    The backend, its options and an optional agent objective come from the scene's `robots[].ik` block
    (`ars.world.robots.ik`); objectives load only with `allow_objectives` (worker opt-in). `solve` takes the
    previous accepted inputs as the warm start and an optional time budget for restarts.
    """

    def __init__(self,execution,instance,tcp="default",*,world_id=0,allow_objectives=False,log=None):
        self.execution=execution
        self.description=next((d for d in descriptors(execution,worlds=True) if d['instance']==instance and d.get('tcp','default')==tcp and d['world_id']==world_id),None)
        if self.description is None:raise ValueError('TCP is not supported for this instance')
        self.binding=next(b for b in execution.model_bindings if b.instance==instance and b.world_id==world_id)
        config=next((r for r in getattr(getattr(execution,'config',None),'model_robots',()) if r.name==instance),None)
        from ars.world.robots.ik.local import LocalKinematics
        self.local=LocalKinematics(execution,self.binding,self.description,ik=getattr(config,'ik',None),allow_objectives=allow_objectives,log=log)

    def solve(self,target,*,previous=None,previous_target=None,budget_s=None,params=None,max_joint_delta=None):
        return self.local.solve(target,previous=previous,previous_target=previous_target,budget_s=budget_s,params=params,max_joint_delta=max_joint_delta)

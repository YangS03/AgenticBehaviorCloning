"""Per-finger contact feedback for dexterous hands and grippers (CPU MuJoCo + CUDA MuJoCo-Warp).

Reads the last solved contacts via `read_contact_forces` (never steps physics) and aggregates per finger:
which links touch which objects, contact points, net normal force along the closing direction, tangential
friction force, and tangential slip speed. Robot-agnostic: derives finger-to-body ownership purely from
each robot's semantics (`joint_groups`, `hand_tips`, `channels`) and compiled kinematic tree.
"""
import math

import numpy as np

from ars.base.sim.readback import body_poses
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.robots.validation import channel_kind

SCHEMA = 'ars.hand-contacts.v1'
SLIP_THRESHOLD_M_S = 0.005


def _strip_prefix(label, instance):
    return label.rsplit('/', 1)[-1] if '/' in label else label


def _finger_links(execution, binding):
    """Map each compiled body label to its MJCF link name and finger group.

    Works for standalone hands (joint_groups: thumb/index/middle/ring/little/F0..F2),
    humanoid hands (hand_tips + body ancestry back to palm), and parallel grippers.
    """
    model = execution.model
    prefix = binding.instance + '/'
    # Build body parent/children graph for this robot's bodies
    body_names = [str(b) for b in model.body_label]
    local_by_id = {}
    for idx, full in enumerate(body_names):
        if full.startswith(prefix) or full == binding.instance:
            loc = _strip_prefix(full, binding.instance)
            local_by_id[idx] = loc

    # Joint child body mapping from Newton model
    jchild = model.joint_child.numpy()
    jparent = model.joint_parent.numpy()
    children = {}
    parent_of = {}
    joint_child_by_name = {}
    for j in range(model.joint_count):
        jlabel = str(model.joint_label[j])
        if not jlabel.startswith(prefix):
            continue
        cid = int(jchild[j])
        pid = int(jparent[j])
        child_label = body_names[cid]
        joint_child_by_name[jlabel.rsplit('/', 1)[-1]] = cid
        if jlabel.startswith(child_label + '/'):
            joint_child_by_name[jlabel[len(child_label) + 1:]] = cid
        if pid >= 0 and child_label.startswith(body_names[pid] + '/'):
            local_by_id[cid] = child_label[len(body_names[pid]) + 1:]
        if cid in local_by_id:
            parent_of[cid] = pid
            children.setdefault(pid, []).append(cid)

    sem = binding.semantics or {}
    channels = sem.get('channels', {})
    joint_groups = sem.get('joint_groups', {})
    hand_tips = sem.get('hand_tips') or {}

    # Non-finger group names to treat separately from fingers
    non_finger = {'arm', 'left_arm', 'right_arm', 'waist', 'torso', 'legs', 'left_leg', 'right_leg', 'head', 'wrist', 'base'}
    body_map = {}

    # 1. If hand_tips is declared (e.g. humanoids), trace each tip site's body back toward the palm/wrist.
    if hand_tips:
        shape_body = model.shape_body.numpy()
        # Identify palm/root bodies of hand channels (parent of first joint in each hand channel)
        hand_roots = set()
        for cname, ch in channels.items():
            if channel_kind(cname, ch) == 'hand':
                for jname in joint_groups.get(cname, ()):
                    cid = joint_child_by_name.get(jname)
                    if cid is not None and cid in parent_of:
                        hand_roots.add(parent_of[cid])
        # Exclude roots that are themselves children of another hand joint
        hand_joint_children = {
            joint_child_by_name[jname]
            for cname, ch in channels.items()
            if channel_kind(cname, ch) == 'hand'
            for jname in joint_groups.get(cname, ())
            if jname in joint_child_by_name
        }
        palm_ids = hand_roots - hand_joint_children
        for pid in palm_ids:
            if pid in local_by_id:
                body_map[local_by_id[pid]] = 'palm'

        for cname, tips in hand_tips.items():
            side = 'left_' if cname.startswith('left') else ('right_' if cname.startswith('right') else '')
            for fname, tspec in tips.items():
                sname = tspec.get('site')
                if sname not in binding.sites:
                    continue
                bid = int(shape_body[binding.sites[sname]])
                label = f'{side}{fname}' if side else fname
                cur = bid
                while cur in local_by_id and cur not in palm_ids:
                    loc = local_by_id[cur]
                    if loc not in body_map:
                        body_map[loc] = label
                    # Also assign any sibling/child sensor bodies attached directly to this finger link
                    for ch_id in children.get(cur, ()):
                        if ch_id in local_by_id and local_by_id[ch_id] not in body_map:
                            body_map[local_by_id[ch_id]] = label
                    cur = parent_of.get(cur, -1)

    # 2. Assign bodies from per-finger joint_groups (standalone hands: thumb, index, middle, ring, little, F0..F2)
    finger_groups = {
        g: joints
        for g, joints in joint_groups.items()
        if g not in non_finger and g not in {'left_hand', 'right_hand', 'hand'}
    }
    for gname, joints in finger_groups.items():
        roots = [joint_child_by_name[j] for j in joints if j in joint_child_by_name]
        stack = list(roots)
        while stack:
            bid = stack.pop()
            if bid in local_by_id and local_by_id[bid] not in body_map:
                body_map[local_by_id[bid]] = gname
            for ch_id in children.get(bid, ()):
                if ch_id in local_by_id and local_by_id[ch_id] not in body_map:
                    stack.append(ch_id)

    # 3. Assign palm / arm / fallback for remaining bodies of this robot
    for bid, loc in local_by_id.items():
        if loc in body_map:
            continue
        low = loc.lower()
        if 'palm' in low or 'hand_base' in low or 'hand_link' in low:
            body_map[loc] = 'palm'
        elif any(w in low for w in ('wrist', 'forearm', 'elbow', 'shoulder', 'upper_arm', 'link0', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'base')):
            body_map[loc] = 'arm'
        elif any(w in low for w in ('thumb', 'th_')):
            body_map[loc] = 'thumb'
        elif any(w in low for w in ('index', 'if_', 'ff')):
            body_map[loc] = 'index'
        elif any(w in low for w in ('middle', 'mf_')):
            body_map[loc] = 'middle'
        elif any(w in low for w in ('ring', 'rf_')):
            body_map[loc] = 'ring'
        elif any(w in low for w in ('pinky', 'little', 'lf_', 'pf_')):
            body_map[loc] = 'little'
        elif 'finger' in low or 'pad' in low or 'jaw' in low:
            body_map[loc] = loc
        else:
            body_map[loc] = 'palm'
    return {body_names[idx]: (local, body_map[local]) for idx, local in local_by_id.items()}


def body_to_finger_map(execution, binding):
    return dict(_finger_links(execution, binding).values())


def summarize_hand_contacts(execution, state, *, instance=None, target_object=None, max_contacts=4096, raw_sample=None):
    """Aggregate per-finger contact feedback for one or all robots with hand/gripper channels.

    Caller holds `execution.read_state()` (or passes `raw_sample` from `read_contact_forces`).
    """
    sample = raw_sample if raw_sample is not None else read_contact_forces(execution, state, max_contacts=max_contacts)
    base = {
        'schema': SCHEMA,
        'generation': sample['generation'],
        'step': sample['step'],
        'time_s': sample['time_s'],
        'supported': sample['supported'],
        'sample_valid': sample['sample_valid'],
        'complete': sample['complete'],
        'robots': {},
    }
    if 'reason' in sample:
        base['reason'] = sample['reason']
    if not sample['supported'] or not sample['sample_valid']:
        return base

    bindings = list(execution.model_bindings)
    if instance is not None:
        bindings = [b for b in bindings if b.instance == instance]
        if not bindings:
            raise ValueError('unknown robot instance: ' + instance)
    else:
        hand_bindings = [
            b for b in bindings
            if any(channel_kind(k, c) in ('hand', 'gripper') for k, c in b.semantics.get('channels', {}).items())
        ]
        bindings = hand_bindings or bindings

    robot_instances = {b.instance for b in execution.model_bindings}
    poses = body_poses(state)
    body_index_by_name = {str(lbl): idx for idx, lbl in enumerate(execution.model.body_label)}

    for binding in bindings:
        inst = binding.instance
        prefix = inst + '/'
        links = _finger_links(execution, binding)
        # Initialize known finger buckets from semantics so untouched fingers still appear with in_contact=False
        finger_buckets = {}
        for _, gname in links.values():
            if gname not in ('arm',):
                finger_buckets.setdefault(gname, [])
        for cname, tips in (binding.semantics.get('hand_tips') or {}).items():
            side = 'left_' if cname.startswith('left') else ('right_' if cname.startswith('right') else '')
            for fname in tips:
                finger_buckets.setdefault(f'{side}{fname}' if side else fname, [])

        for con in sample['contacts']:
            if not con.get('constraint_active', True):
                continue
            s0, s1 = con['shapes']
            b0, b1 = s0['body'], s1['body']
            r0 = b0 == inst or b0.startswith(prefix)
            r1 = b1 == inst or b1.startswith(prefix)
            if r0 == r1:
                continue  # self-contact or non-robot contact
            if r0:
                r_body, o_body, o_shape = b0, b1, s1.get('shape', '')
                sign = 1.0  # force_world_N & normal_world act on shapes[1] (object) from shapes[0] (robot)
            else:
                r_body, o_body, o_shape = b1, b0, s0.get('shape', '')
                sign = -1.0
            if o_body == 'world':
                o_body = o_shape or 'world'  # fixed scene parts (statics, ground) are shapes on the world body
            o_inst = o_body.split('/')[0]
            if o_inst in robot_instances:
                continue
            if target_object is not None and target_object not in (o_body, o_inst, o_shape):
                continue

            r_local, finger = links.get(r_body, (_strip_prefix(r_body, inst), 'palm'))
            pt = np.asarray(con['point_world_m'], dtype=float)
            n_on_obj = sign * np.asarray(con['normal_world'], dtype=float)
            f_on_obj = sign * np.asarray(con['force_world_N'], dtype=float)
            fn_scalar = float(f_on_obj @ n_on_obj)
            f_norm_vec = fn_scalar * n_on_obj
            f_tan_vec = f_on_obj - f_norm_vec
            slip_vec = np.asarray(con.get('slip_velocity_world_mps') or (0.0, 0.0, 0.0), dtype=float)
            slip_speed = float(np.linalg.norm(slip_vec))
            # Closing direction: unit vector from contact point toward object CoM when available, else n_on_obj
            oidx = body_index_by_name.get(o_body)
            if oidx is not None and 0 <= oidx < len(poses):
                to_obj = np.asarray(poses[oidx][:3], dtype=float) - pt
                norm_to = float(np.linalg.norm(to_obj))
                closing_dir = to_obj / norm_to if norm_to > 1e-6 else n_on_obj
            else:
                closing_dir = n_on_obj

            finger_buckets.setdefault(finger, []).append({
                'patch_area': con.get('equivalent_patch_area_m2', 0.),
                'link': r_local,
                'object': o_body,
                'point': pt,
                'f_norm_vec': f_norm_vec,
                'f_tan_vec': f_tan_vec,
                'f_on_obj': f_on_obj,
                'closing_dir': closing_dir,
                'slip_speed': slip_speed,
            })

        per_finger = {}
        fingers_in_contact = []
        palm_in_contact = False
        total_normal = 0.0
        max_slip = 0.0

        for fname in sorted(finger_buckets):
            rows = finger_buckets[fname]
            if not rows:
                per_finger[fname] = {
                    'in_contact': False,
                    'links': [],
                    'objects': [],
                    'largest_equivalent_patch_m2': 0.,
                    'contact_count': 0,
                    'contact_points': [],
                    'normal_force_N': 0.0,
                    'tangential_force_N': 0.0,
                    'slip_speed_m_s': 0.0,
                    'slipping': False,
                }
                continue
            # Net normal force along closing direction (cancels opposing facet normals on CUDA!)
            net_norm_vec = np.sum([r['f_norm_vec'] for r in rows], axis=0)
            net_tan_vec = np.sum([r['f_tan_vec'] for r in rows], axis=0)
            mean_dir = np.mean([r['closing_dir'] for r in rows], axis=0)
            mdir_n = float(np.linalg.norm(mean_dir))
            if mdir_n > 1e-6:
                closing_axis = mean_dir / mdir_n
                normal_force = max(0.0, float(net_norm_vec @ closing_axis))
            else:
                normal_force = float(np.linalg.norm(net_norm_vec))
            tan_force = float(np.linalg.norm(net_tan_vec))
            slip_max = max(r['slip_speed'] for r in rows)
            per_finger[fname] = {
                'in_contact': True,
                'links': sorted({r['link'] for r in rows}),
                'objects': sorted({r['object'] for r in rows}),
                'largest_equivalent_patch_m2': max(r['patch_area'] for r in rows),
                'contact_count': len(rows),
                'contact_points': [[round(float(c), 5) for c in r['point']] for r in rows[:6]],
                'normal_force_N': round(normal_force, 4),
                'tangential_force_N': round(tan_force, 4),
                'slip_speed_m_s': round(slip_max, 5),
                'slipping': bool(slip_max > SLIP_THRESHOLD_M_S),
            }
            total_normal += normal_force
            max_slip = max(max_slip, slip_max)
            if fname == 'palm':
                palm_in_contact = True
            elif fname != 'arm':
                fingers_in_contact.append(fname)

        base['robots'][inst] = {
            'fingers_in_contact': fingers_in_contact,
            'finger_count': len(fingers_in_contact),
            'palm_in_contact': palm_in_contact,
            'total_normal_force_N': round(total_normal, 4),
            'max_slip_m_s': round(max_slip, 5),
            'per_finger': per_finger,
        }
    return base


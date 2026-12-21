"""Which joints each actuator of a robot pack drives (its transmission), read from the pack's kinematic MJCF."""
from functools import lru_cache


def actuator_driven_joints(kinematic_xml):
    """{actuator name: [local joint names]} for joint actuators and fixed-tendon actuators (the tendon's joint wraps);
    actuators on sites or spatial tendons without joint wraps are absent. {} without a kinematic model."""
    return dict(_driven(str(kinematic_xml))) if kinematic_xml else {}


@lru_cache(maxsize=64)
def _driven(xml):
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml)
    out = []
    for ai in range(m.nu):
        name = m.actuator(ai).name
        if not name:
            continue
        trn, tid = int(m.actuator_trntype[ai]), int(m.actuator_trnid[ai, 0])
        joints = []
        if trn == int(mujoco.mjtTrn.mjTRN_JOINT) and 0 <= tid < m.njnt:
            joints.append(m.joint(tid).name)
        elif trn == int(mujoco.mjtTrn.mjTRN_TENDON) and 0 <= tid < m.ntendon:
            adr, num = int(m.tendon_adr[tid]), int(m.tendon_num[tid])
            joints += [m.joint(int(m.wrap_objid[w])).name for w in range(adr, adr + num)
                       if int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT) and 0 <= int(m.wrap_objid[w]) < m.njnt]
        if joints:
            out.append((name, tuple(joints)))
    return tuple(out)

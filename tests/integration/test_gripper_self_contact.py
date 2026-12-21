"""Every gripper/hand channel of every robot pack closes and opens without its own collision geometry jamming it."""
import json
from pathlib import Path
import tempfile
from ars.world.robots.parts.registry import part_files
import unittest
import mujoco
import numpy as np
from ars.world.robots.manager import RobotManager
from ars.world.robots.validation import channel_kind

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 0.05
# Jams present when this check was added (blocked fraction of a finger range); drop a row when its pack is fixed.
KNOWN = {
    ('aloha', 'left_gripper'), ('aloha', 'right_gripper'),  # 0.16
    ('dlr-edan-surrogate', 'gripper'),  # 0.73
    ('google-robot-fixed', 'gripper'),  # 0.27
    ('hello-robot-stretch-3-fixed', 'gripper'),  # 0.19
    ('yam-linear-4310', 'gripper'),  # 0.10
    ('yam-v1-linear-4310', 'gripper'),  # 0.10, same pads as yam-linear-4310
}
STOP_TOLERANCE = 0.03
# Physical stops of hand joints: (pack, channel, actuator) -> (end 0 = low / 1 = high, blocked fraction, contact pair, why).
# The check asserts each stop stays where it is (fraction within STOP_TOLERANCE, the pair in contact, the other end free).
STOPS = {
    ('leap-hand-right', 'hand', 'th_mcp_act'): (1, 0.34, ('palm', 'th_ds'),
        'the rigid thumb housing meets the palm at full flexion'),
}


def sweep(model, key, actuators, contacts):
    model.opt.disableflags = 0 if contacts else int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data = mujoco.MjData(model)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    lo, hi = model.actuator_ctrlrange[actuators].T
    ramp, hold = int(1.0 / model.opt.timestep), int(0.5 / model.opt.timestep)
    ends, pairs = [], set()
    for start, stop in ((hi, lo), (lo, hi)):
        for i in range(ramp + hold):
            data.ctrl[actuators] = start + min(i / ramp, 1.0) * (stop - start)
            mujoco.mj_step(model, data)
        ends.append(data.qpos.copy())
        pairs |= {tuple(sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) for g in (c.geom1, c.geom2)))
                  for c in data.contact[:data.ncon] if c.dist < c.includemargin}  # active, incl. a pad coating's margin
    return np.array(ends), pairs


def ancestry(model, body):
    out = {body}
    while body:
        body = int(model.body_parentid[body])
        out.add(body)
    return out


def hand_sweeps(model, key, actuators, address, span):
    """Per actuator of a hand channel: (blocked fraction of its finger joints at the low and the high end, self-contact
    body pairs)."""
    free = {a: sweep(model, key, [a], False)[0] for a in actuators}
    moved = {a: {int(model.jnt_bodyid[j]) for j in np.asarray(JOINTS(model))[np.ptp(free[a][:, address], axis=0) > TOLERANCE * span]}
             for a in actuators}
    lines = {b: ancestry(model, b) for b in range(model.nbody)}
    contype, conaffinity = model.geom_contype.copy(), model.geom_conaffinity.copy()
    out = {}
    for a in actuators:
        if not moved[a]:
            continue
        own = {b for b in range(model.nbody) if lines[b] & moved[a] or any(b in lines[m] for m in moved[a])}
        other = [g for g in range(model.ngeom) if (b := int(model.geom_bodyid[g])) not in own
                 and any(lines[b] & moved[o] for o in actuators if o != a)]
        model.geom_contype[other] = 0
        model.geom_conaffinity[other] = 0
        touched, pairs = sweep(model, key, [a], True)
        model.geom_contype[:], model.geom_conaffinity[:] = contype, conaffinity
        fingers = np.ptp(free[a][:, address], axis=0) > TOLERANCE * span
        blocked = (np.abs(touched[:, address] - free[a][:, address]) / span)[:, fingers].max(axis=1)
        out[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)] = (float(blocked[0]), float(blocked[1]), pairs)
    return out


def JOINTS(model):
    return [j for j in range(model.njnt) if model.jnt_limited[j] and int(model.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]


class GripperSelfContactTests(unittest.TestCase):
    def test_no_pack_jams_its_own_gripper(self):
        jammed, stops = {}, {}
        with tempfile.TemporaryDirectory() as cache:
            for sidecar in part_files(ROOT):
                manifest = sidecar.with_name('manifest.json')
                if not manifest.is_file():
                    continue
                configuration = json.loads(manifest.read_text(encoding='utf-8'))
                semantics = json.loads((manifest.parent / configuration['semantics']).read_text(encoding='utf-8'))
                channels = {n: c for n, c in semantics.get('channels', {}).items() if channel_kind(n, c) in ('gripper', 'hand')}
                if not channels:
                    continue
                root = ROOT / 'third_party/mujoco_menagerie' if configuration['source'] == 'mujoco_menagerie' else manifest.parent
                model = mujoco.MjModel.from_xml_path(str(RobotManager(root, Path(cache)).prepare(manifest).xml))
                model.opt.gravity[:] = 0
                key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, semantics['home']) if 'home' in semantics else -1
                joints = JOINTS(model)
                address, span = model.jnt_qposadr[joints], np.ptp(model.jnt_range[joints], axis=1)
                for name, channel in channels.items():
                    actuators = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in channel['actuators']]
                    if channel_kind(name, channel) == 'hand' and len(actuators) > 1:
                        rows = hand_sweeps(model, key, actuators, address, span)
                        self.assertTrue(rows, f'{manifest.parent.name}/{name}: no finger joint moves')
                        for actuator, (*ends, pairs) in rows.items():
                            stop = STOPS.get((manifest.parent.name, name, actuator))
                            if stop is not None:
                                end, fraction, pair, _ = stop
                                stops[manifest.parent.name, name, actuator] = (
                                    abs(ends[end] - fraction) <= STOP_TOLERANCE and ends[1 - end] <= TOLERANCE and pair in pairs,
                                    f'ends {ends[0]:.2f}/{ends[1]:.2f}, pairs {sorted(pairs)}')
                            elif max(ends) > TOLERANCE:
                                jammed[manifest.parent.name, name] = f'{actuator}: {max(ends):.2f} of a finger range blocked by {sorted(pairs)}'
                        continue
                    free, _ = sweep(model, key, actuators, False)
                    touched, pairs = sweep(model, key, actuators, True)
                    fingers = np.ptp(free[:, address], axis=0) > TOLERANCE * span
                    self.assertTrue(fingers.any(), f'{manifest.parent.name}/{name}: no finger joint moves')
                    blocked = float((np.abs(touched[:, address] - free[:, address]) / span)[:, fingers].max())
                    if blocked > TOLERANCE:
                        jammed[manifest.parent.name, name] = f'{blocked:.2f} of a finger range blocked by {sorted(pairs)}'
        self.assertEqual(set(jammed), KNOWN, {k: v for k, v in jammed.items() if k not in KNOWN} or 'fixed: drop from KNOWN')
        self.assertEqual(set(stops), set(STOPS), 'a listed stop was not swept')
        self.assertEqual({k: v for k, (ok, v) in stops.items() if not ok}, {}, 'a physical stop moved')


if __name__ == '__main__':
    unittest.main()

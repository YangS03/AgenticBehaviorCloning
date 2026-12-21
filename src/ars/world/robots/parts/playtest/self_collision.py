"""Self-collision between non-adjacent links, independent of the pack's own contact filters.

A pack can switch self-collision off (contype/conaffinity masks, `<exclude>` pairs wider than parent-child), and
a physical sweep then moves links through each other without one contact. This check measures every collision
geom pair of a robot whose bodies are not rigidly joined, not a direct parent-child and not the two ends of an
equality (closed-chain) constraint, whatever the filters say. It works on a private copy of the prepared MJCF
(the IK model), so it never touches the simulation.

Rule: links that are apart in the reference configuration must never interpenetrate. Pairs whose hulls already
overlap there (pinned linkages modelled as open chains, coarse hulls around a short wrist link) are not checked
and are reported as `reference_overlaps` for the pack owner to review.
"""
import mujoco
import numpy as np


class SelfCollision:
    def __init__(self, mj_model, reference_qpos):
        m = self.mj_model = mj_model
        self.data = mujoco.MjData(mj_model)
        weld, parent = m.body_weldid, m.body_parentid
        linked = set()
        for e in range(m.neq):
            if int(m.eq_type[e]) in {int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)}:
                ids = m.eq_obj1id[e], m.eq_obj2id[e]
                if m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_SITE:
                    ids = tuple(m.site_bodyid[i] for i in ids)
                linked.add(frozenset(int(weld[i]) for i in ids))

        def adjacent(b1, b2):
            w1, w2 = int(weld[b1]), int(weld[b2])
            return w1 == w2 or w1 == weld[parent[w2]] or w2 == weld[parent[w1]] or frozenset((w1, w2)) in linked

        excluded = {int(s) for s in m.exclude_signature[:m.nexclude]}
        explicit = {int(s) for s in m.pair_signature[:m.npair]}

        def filtered(a, b):
            """True when the model's own contact filter never generates this pair."""
            b1, b2 = sorted((int(m.geom_bodyid[a]), int(m.geom_bodyid[b])))
            if (b1 << 16) + b2 in explicit:
                return False
            masked = not (m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a])
            return masked or (b1 << 16) + b2 in excluded

        geoms = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g]
                 and int(m.geom_type[g]) not in {int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD)}]
        pairs = np.array([(a, b) for i, a in enumerate(geoms) for b in geoms[i + 1:]
                          if not adjacent(int(m.geom_bodyid[a]), int(m.geom_bodyid[b]))], dtype=int).reshape(-1, 2)
        self.first, self.second = pairs[:, 0], pairs[:, 1]
        self.filtered = np.array([filtered(a, b) for a, b in pairs], dtype=bool)
        if reference_qpos is None:
            self.reference_overlaps = []
            return
        reference = self.depths(reference_qpos)
        self.reference_overlaps = [self.describe(k, reference[k]) for k in np.nonzero(reference > 0)[0]]
        keep = reference <= 0
        self.first, self.second, self.filtered = self.first[keep], self.second[keep], self.filtered[keep]

    def depths(self, qpos):
        """Penetration depth (m, >= 0) of every checked pair at `qpos` (model coordinates)."""
        m, d = self.mj_model, self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        result = np.zeros(len(self.first))
        reach = m.geom_rbound[self.first] + m.geom_rbound[self.second]
        centres = np.linalg.norm(d.geom_xpos[self.first] - d.geom_xpos[self.second], axis=1)
        for k in np.nonzero(centres < reach)[0]:
            result[k] = max(0., -mujoco.mj_geomDistance(m, d, int(self.first[k]), int(self.second[k]), .01, None))
        return result

    def describe(self, k, depth):
        m = self.mj_model
        a, b = int(self.first[k]), int(self.second[k])
        return dict(bodies=[m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name],
                    geoms=[m.geom(a).name or f'geom {a}', m.geom(b).name or f'geom {b}'],
                    depth_m=float(depth), filtered_by_model=bool(self.filtered[k]))

    def summary(self):
        return dict(checked_pairs=len(self.first), filtered_pairs=int(self.filtered.sum()),
                    reference_overlaps=self.reference_overlaps)


def trial_self_proximity(samples, prepared_xml):
    """Minimum signed geom distance per instance over read_samples() output.

    prepared_xml maps instance names to prepared MJCF paths. Includes reference overlaps;
    an instance with no non-adjacent pair has no minimum (None).
    """
    if not samples:
        return {}
    result = {}
    for robot in samples[0]['model_robots']:
        instance = robot['instance']
        m = mujoco.MjModel.from_xml_path(str(prepared_xml[instance]))
        check = SelfCollision(m, None)
        joints = [(int(m.joint(name).qposadr[0]), index) for name, index in robot['coordinates'].items()]
        d = check.data
        radii = m.geom_rbound[check.first] + m.geom_rbound[check.second]
        best = np.inf
        result[instance] = None
        for sample in samples:
            for adr, index in joints:
                d.qpos[adr] = sample['joint_q'][index]
            mujoco.mj_kinematics(m, d)
            lo = (np.linalg.norm(d.geom_xpos[check.first] - d.geom_xpos[check.second], axis=1)
                  - radii)
            candidates = np.flatnonzero(lo < best)
            for k in candidates[np.argsort(lo[candidates])]:
                if lo[k] >= best:
                    break
                a, b = int(check.first[k]), int(check.second[k])
                distance = mujoco.mj_geomDistance(m, d, a, b, max(0., best), None)
                if distance < best:
                    best = distance
                    pair = check.describe(k, 0.)
                    result[instance] = dict(distance_m=distance, bodies=pair['bodies'], geoms=pair['geoms'],
                                            step=sample['step'])
    return result

"""Cable-tie goal on the device: the strap/lock features, the success candidates (the expert success test before its
hold test), the progress potential and the tie's observation fields. Ported from flex_env.TieFeatures and
FlexTieEnv._released / _potential / step; everything reads the MuJoCo-Warp arrays (``raw``: torch views
of the Data fields, world body included) and the lock state, device only, graph-safe.

Candidate = >= success_teeth teeth latched (and, with ``success_more_teeth``, more than at the episode's reset), the
THREAD gripper commanded open (its stack goal >= release_open of its range) and its pinch point >= release_clear_m from
the strap, the strap in the slot (pawl column j >= 0). Success = a candidate that passes the hold test
(backend.FlexTieBackend.confirm).

Potential (base.contracts.learning.backend: lower is closer, 0 at the goal): 100 x (PHI_MAX - phi), phi the lineage
progress in metres: -tip distance to the entry (capped at 0.3 m) while outside the slot, then the advance past the pawl
(capped at advance_cap_m), plus 0.01 x open fraction + 0.01 x clearance fraction once success_teeth hold. PHI_MAX =
advance_cap_m + 0.02, its largest value, so the goal state has potential 0 (the SGS form's zero terminal potential).
"""
import torch

THREAD_FINGER_REACH = 0.005
HOLD_FORCE_N = 10.0
HOLD_TOL_M = 0.0005
ARMS = ('left', 'right')          # scene.ARMS; HOLD = left, THREAD = right
THREAD = 1


class TieGoal:
    """success (W,) bool, reward (W,) float64, errors (W, 0): the GoalResult surface RLEnv's reward reads."""

    def __init__(self, success):
        self.success = success
        self.reward = success.double()
        self.errors = torch.zeros((len(success), 0), device=success.device)


class TieProgram:
    """The goal program surface RLEnv reads (subjects, errors, centre): the tie head is the one goal subject."""

    def __init__(self, head_body_index, worlds, device):
        self.subjects = (head_body_index,)
        self._none = torch.zeros((worlds, 0), device=device)
        self.centre = self._none

    def errors(self, body_q, joint_q, joint_qd):
        return self._none


class TieFeatures:
    """Indices of one compiled tie model (scene.compile_scene info, ratchet.Ratchet) and the goal functions on it."""

    def __init__(self, m, info, rat, device, cfg):
        lt = lambda x: torch.as_tensor(x, device=device, dtype=torch.long)
        ft = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
        import numpy as np
        self.device = torch.device(device)
        self.grasp_site = lt([info['left_grasp'], info['right_grasp']])
        self.grasp_ids = (int(info['left_grasp']), int(info['right_grasp']))   # python ints: graph-safe indexing
        gr = m.actuator_ctrlrange[[info['left_grip_act'], info['right_grip_act']]]
        self.grip_lo, self.grip_hi = ft(gr[:, 0]), ft(gr[:, 1])
        self.head = int(info['tie_body'])
        self.cols = lt(np.asarray(info['cols']))                     # (ncol, 2) flex vertex ids, root to tip
        self.col_bodies = lt(m.flex_vertbodyid[np.asarray(info['cols'])])
        self.vert_dofs = lt(np.concatenate([np.arange(m.jnt_dofadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]] + 3)
                                            for b in m.flex_vertbodyid[np.asarray(info['cols'])].ravel()]))
        self.sample_cols = lt(np.linspace(0, len(info['cols']) - 1, 8).round().astype(int))
        self.s = ft(rat.s)
        self.oC, self.RC = ft(rat.oC), ft(rat.RC)
        self.hc = float(info['head']['hc'])
        self.tip_offset = ft([0.0, 0.0, self.hc / 2])                # strap tip = last column centre - half its height
        self.lead, self.pitch = float(rat.lead), float(rat.pitch)
        self.success_teeth = int(cfg['success_teeth'])
        self.more_teeth = bool(cfg['success_more_teeth'])
        self.release_open = float(cfg['release_open'])
        self.release_clear = float(cfg['release_clear_m'])
        self.adv_cap = float(cfg['advance_cap_m'])
        self.phi_max = self.adv_cap + 0.02

    # -- features (flex_env.TieFeatures._features)
    def _channel(self, raw):
        Rh = raw['xmat'][:, self.head]
        origin = raw['xpos'][:, self.head] + torch.einsum('wij,j->wi', Rh, self.oC)
        return origin, Rh @ self.RC                                    # columns of Rc = slot channel axes in the world

    def features(self, raw, lock):
        origin, Rc = self._channel(raw)
        line = raw['flexvert_xpos'][:, self.cols].mean(2)               # W, ncol, 3
        c = torch.einsum('wij,wni->wnj', Rc, line - origin[:, None])     # channel frame
        tip = c[:, -1] - self.tip_offset
        teeth = torch.round((lock['latched'] - self.lead).clamp(min=0) / self.pitch).long()
        return dict(origin=origin, Rc=Rc, line=line, c=c, tip=tip, teeth=teeth, adv=lock['advance'], j=lock['j'],
                    latched=lock['latched'])

    def pinch_point(self, raw, k):
        s = self.grasp_ids[k]
        return raw['site_xpos'][:, s] + THREAD_FINGER_REACH * raw['site_xmat'][:, s][:, :, 2]

    def released(self, raw, f, goal):
        """(open fraction, clearance m) of THREAD: its commanded gripper goal over its range, its pinch point to the strap."""
        g = goal[:, len(ARMS) * 7 - 1]                                 # right gripper channel (13)
        open_frac = (g - self.grip_lo[THREAD]) / (self.grip_hi[THREAD] - self.grip_lo[THREAD])
        clear = (f['line'] - self.pinch_point(raw, THREAD)[:, None]).norm(dim=2).min(1).values
        return open_frac, clear

    # -- goal
    def phi(self, f, open_frac, clear):
        outside = -f['tip'].norm(dim=1).clamp(max=0.3)
        inside = f['adv'].clamp(max=self.adv_cap)
        phi = torch.where(f['j'] >= 0, inside, outside)
        rel = 0.01 * open_frac.clamp(0, 1) + 0.01 * (clear / self.release_clear).clamp(0, 1)
        return phi + torch.where(f['teeth'] >= self.success_teeth, rel, torch.zeros_like(rel))

    def potential(self, f, open_frac, clear):
        return (100.0 * (self.phi_max - self.phi(f, open_frac, clear))).double()

    def candidates(self, f, open_frac, clear, teeth0):
        cand = (f['teeth'] >= self.success_teeth) & (open_frac >= self.release_open) & (clear >= self.release_clear) & (f['j'] >= 0)
        if self.more_teeth:
            cand &= f['teeth'] > teeth0
        return cand

    def hold_columns(self, f):
        """(W, 4) vertex bodies the hold-test pull is spread over: the two strap columns around the loop-side point
        6 mm before the pawl (flex_env._success_test)."""
        k = torch.searchsorted(self.s, self.s[f['j'].clamp(min=0)] - 0.006).clamp(1, len(self.s) - 1)
        cb = self.col_bodies
        return torch.stack([cb[k - 1, 0], cb[k - 1, 1], cb[k, 0], cb[k, 1]], 1)

    # -- observation fields (flex_env.TieFeatures._observe, the tie's own parts)
    def grasp_sites(self, raw):
        """(W, 18): both grasp sites' positions and the first two columns of their rotations."""
        W = raw['site_xpos'].shape[0]
        mat = raw['site_xmat'][:, self.grasp_site]
        return torch.cat([raw['site_xpos'][:, self.grasp_site].reshape(W, 6), mat[..., :, :2].reshape(W, 12)], 1)

    def state(self, raw, f):
        """(W, 42): tip in the channel frame, two channel axes, the slot origin from both grasp sites, 8 strap points from
        the origin, teeth / 10, 20 x advance, in-slot flag."""
        W = raw['site_xpos'].shape[0]
        site = raw['site_xpos'][:, self.grasp_site]
        o = f['origin']
        pts = (f['line'][:, self.sample_cols] - o[:, None]).reshape(W, -1)
        return torch.cat([f['tip'], f['Rc'][:, :, 0], f['Rc'][:, :, 2], o - site[:, 0], o - site[:, 1], pts,
                          f['teeth'][:, None].float() / 10.0, 20 * f['adv'][:, None], (f['j'] >= 0).float()[:, None]], 1)

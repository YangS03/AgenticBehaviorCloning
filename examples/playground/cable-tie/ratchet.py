"""Logical one-way lock: an abstraction of the pawl and teeth for a toothless strap in a slot.

State: latched advance (m), a multiple of the tooth pitch. Each update
1. measures the advance = strap arc length that has passed the pawl point of the slot (channel frame C, feed +x);
2. latches it down to whole pitches (never decreasing);
3. sets lower length limits on spatial tendons from an anchor site of the head (on the slot axis, upstream of the
   entry) to the strap points just past the pawl, so the strap can go on in freely but cannot come back past the
   latched tooth. The limit is servoed (integral of the violation) because a tendon limit alone gives under load.
Nothing is attached: the limit is one-sided (a tendon lower limit), the strap slides in under no force from the lock.
"""
import numpy as np


class Ratchet:
    """m, d: MuJoCo model/data. cols: (ncol, 2) flex vertex ids per strap column, root to tip.
    tendons: (ncol, 2) tendon ids from the anchor sites to each column vertex (-1: none).
    head_body: body carrying the slot; C: (origin, 3x3) of the channel frame in the head body frame.
    x_pawl, x_anchor: pawl point and anchor on the slot axis (C frame). half: (half width, height) of the slot."""

    def __init__(self, m, cols, tendons, head_body, C, x_pawl, x_anchor, half, pitch, lead=0.0, slack=0.0):
        self.m, self.cols, self.tendons, self.head = m, np.asarray(cols), np.asarray(tendons), head_body
        self.oC, self.RC = np.asarray(C[0], float), np.asarray(C[1], float)
        self.x_pawl, self.x_anchor, self.half, self.pitch, self.lead, self.slack = x_pawl, x_anchor, half, pitch, lead, slack
        self.s = None
        self.latched = 0.0
        self.advance = 0.0
        self.enabled = True
        self.j = None                                       # column just before the pawl plane (None: strap not in the slot)
        self.bias, self.gain, self.bias_max, self.ncol = 0.0, 0.1, 0.006, 2
        self.jump = 0.02                                    # largest advance gain accepted between two updates

    def points_C(self, d):
        """Strap centre-line points in the channel frame, (ncol, 3)."""
        x = d.flexvert_xpos[self.cols].mean(1)
        R = d.xmat[self.head].reshape(3, 3) @ self.RC
        o = d.xpos[self.head] + d.xmat[self.head].reshape(3, 3) @ self.oC
        return (x - o) @ R

    def measure(self, d):
        """Arc length of strap past the pawl point (0 if the strap is not in the slot)."""
        c = self.points_C(d)
        if self.s is None:
            self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])   # rest arc coordinates
        hy, hz = self.half
        tip = c[-1]
        x = c[:, 0]
        for j in range(len(c) - 2, -1, -1):                 # from the tip back: the crossing of the pawl plane inside the slot
            if x[j] < self.x_pawl <= x[j + 1]:              # (a closed loop or a curled tail may cross the plane elsewhere too)
                f = (self.x_pawl - x[j]) / (x[j + 1] - x[j])
                q = c[j] + f * (c[j + 1] - c[j])
                if abs(q[1]) <= hy and -0.0005 <= q[2] <= hz + 0.0005:
                    adv = float(self.s[-1] - (self.s[j] + f * (self.s[j + 1] - self.s[j])))
                    if adv - self.advance > self.jump:      # another part of the strap passing by the slot, not the fed tail
                        continue
                    self.j = j
                    return adv, c
        self.j = None
        return 0.0, c

    @property
    def teeth(self):
        return int(round(max(0.0, self.latched - self.lead) / self.pitch))

    def update(self, d):
        self.advance, c = self.measure(d)
        if self.advance - self.lead >= self.pitch:
            self.latched = max(self.latched, self.lead + np.floor((self.advance - self.lead) / self.pitch) * self.pitch)
        rng = self.m.tendon_range
        rng[self.tendons[self.tendons >= 0], 0] = 0.0
        if not (self.enabled and self.latched > 0):
            self.bias = 0.0
            return
        s_lock = self.s[-1] - self.latched                  # material coordinate that must stay at or past the pawl
        past = np.nonzero(self.s > s_lock + 1e-4)[0][:self.ncol]   # the columns just past the latched point
        if len(past) == 0:
            return
        tt = self.tendons[past].ravel()
        want = np.repeat((self.x_pawl - self.x_anchor) + (self.s[past] - s_lock) - self.slack, 2)
        # A tendon limit is compliant (about 1 N/mm per tendon here: its stiffness scales with the tiny vertex mass), so
        # the commanded limit is moved ahead by an integral of the remaining violation: the strap rests on the latched
        # tooth under load instead of sagging behind it.
        self.bias = float(np.clip(self.bias + self.gain * np.max(want - d.ten_length[tt]), 0.0, self.bias_max))
        rng[tt, 0] = want + self.bias

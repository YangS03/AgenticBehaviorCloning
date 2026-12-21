"""MuJoCo-Warp port of ratchet.Ratchet (logical one-way lock), one thread per world; graph-capturable.
Same algorithm and constants as ratchet.py: measure the advance past the pawl point, latch by tooth pitch, set the
lower range of the tendons of the ncol columns just past the latched point, with the integral bias."""
import numpy as np
import warp as wp


@wp.func
def qmat(q: wp.quat) -> wp.mat33:
    """Rotation matrix of a MuJoCo-Warp quaternion (stored w, x, y, z)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return wp.mat33(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))



@wp.kernel
def _ratchet(fv: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat),
             ten_length: wp.array2d(dtype=float), cols: wp.array2d(dtype=int), s: wp.array(dtype=float),
             ten: wp.array2d(dtype=int), head: int, oC: wp.vec3, RC: wp.mat33,
             x_pawl: float, x_anchor: float, hy: float, hz: float, pitch: float, lead: float, jump: float,
             gain: float, bias_max: float, nlock: int, slack: float, enabled: wp.array(dtype=int),
             latched: wp.array(dtype=float), advance: wp.array(dtype=float), bias: wp.array(dtype=float), jcol: wp.array(dtype=int),
             tendon_range: wp.array2d(dtype=wp.vec2)):
    w = wp.tid()
    ncol = cols.shape[0]
    Rh = qmat(xquat[w, head])
    R = Rh @ RC
    o = xpos[w, head] + Rh @ oC
    adv = float(0.0)
    jj = int(-1)
    prev = advance[w]
    stip = s[ncol - 1]
    j = ncol - 2
    while j >= 0:
        a = wp.transpose(R) @ ((fv[w, cols[j, 0]] + fv[w, cols[j, 1]]) * 0.5 - o)
        b = wp.transpose(R) @ ((fv[w, cols[j + 1, 0]] + fv[w, cols[j + 1, 1]]) * 0.5 - o)
        if a[0] < x_pawl and x_pawl <= b[0]:
            f = (x_pawl - a[0]) / (b[0] - a[0])
            q = a + f * (b - a)
            if wp.abs(q[1]) <= hy and q[2] >= -0.0005 and q[2] <= hz + 0.0005:
                cand = stip - (s[j] + f * (s[j + 1] - s[j]))
                if cand - prev <= jump:
                    adv = cand
                    jj = j
                    break
        j -= 1
    advance[w] = adv
    jcol[w] = jj
    lat = latched[w]
    if adv - lead >= pitch:
        lat = wp.max(lat, lead + wp.floor((adv - lead) / pitch) * pitch)
    latched[w] = lat
    for k in range(ncol):
        for r in range(2):
            t = ten[k, r]
            if t >= 0:
                tendon_range[w, t] = wp.vec2(0.0, tendon_range[w, t][1])
    if enabled[w] == 0 or lat <= 0.0:
        bias[w] = 0.0
        return
    s_lock = stip - lat
    # first nlock columns with s > s_lock + 1e-4
    viol = float(-1.0e9)
    n = int(0)
    for k in range(ncol):
        if s[k] > s_lock + 1.0e-4 and n < nlock:
            n += 1
            want = (x_pawl - x_anchor) + (s[k] - s_lock) - slack
            for r in range(2):
                t = ten[k, r]
                if t >= 0:
                    viol = wp.max(viol, want - ten_length[w, t])
    if n == 0:
        return
    bnew = wp.clamp(bias[w] + gain * viol, 0.0, bias_max)
    bias[w] = bnew
    n2 = int(0)
    for k in range(ncol):
        if s[k] > s_lock + 1.0e-4 and n2 < nlock:
            n2 += 1
            want = (x_pawl - x_anchor) + (s[k] - s_lock) - slack
            for r in range(2):
                t = ten[k, r]
                if t >= 0:
                    tendon_range[w, t] = wp.vec2(want + bnew, tendon_range[w, t][1])


@wp.kernel
def set_ctrl(src: wp.array2d(dtype=float), u: wp.array(dtype=int), ctrl: wp.array2d(dtype=float)):
    w, i = wp.tid()
    ctrl[w, i] = src[u[0], i]


@wp.kernel
def inc(u: wp.array(dtype=int)):
    u[0] = u[0] + 1


@wp.kernel
def hold_force(xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), xipos: wp.array2d(dtype=wp.vec3),
               vb: wp.array2d(dtype=int), nvb: wp.array(dtype=int), head: int, RC: wp.mat33, force: float, ramp_steps: float,
               i_dev: wp.array(dtype=int), xfrc: wp.array2d(dtype=wp.spatial_vector)):
    w = wp.tid()
    n = nvb[w]
    if n == 0:
        return
    Rw = qmat(xquat[w, head]) @ RC
    feed = wp.vec3(Rw[0, 0], Rw[1, 0], Rw[2, 0])
    f = -feed * force * wp.min(1.0, float(i_dev[0] + 1) / ramp_steps)
    c = wp.vec3(0.0)
    for k in range(n):
        xfrc[w, vb[w, k]] = wp.spatial_vector(f / float(n), wp.vec3(0.0))
        c += xpos[w, vb[w, k]]
    c = c / float(n)
    xfrc[w, head] = wp.spatial_vector(-f, wp.cross(c - xipos[w, head], -f))


class WRatchet:
    """Batched lock state on the device. rat: a CPU ratchet.Ratchet of the same model (its s must be set, i.e. measured once)."""

    def __init__(self, rat, nworld, mm):
        self.rat, self.nw = rat, nworld
        dev = mm.tendon_range.device
        self.cols = wp.array(rat.cols.astype(np.int32), dtype=int, device=dev)
        self.s = wp.array(np.asarray(rat.s, np.float32), dtype=float, device=dev)
        self.ten = wp.array(rat.tendons.astype(np.int32), dtype=int, device=dev)
        z = lambda dt=float: wp.zeros(nworld, dtype=dt, device=dev)
        self.latched, self.advance, self.bias, self.j = z(), z(), z(), z(int)
        self.enabled = wp.array(np.ones(nworld, np.int32), dtype=int, device=dev)
        self.mm = mm

    def set_state(self, latched, advance, bias):
        self.latched.assign(np.full(self.nw, latched, np.float32)); self.advance.assign(np.full(self.nw, advance, np.float32))
        self.bias.assign(np.full(self.nw, bias, np.float32))

    def launch(self, dd):
        r = self.rat
        wp.launch(_ratchet, dim=self.nw, inputs=[dd.flexvert_xpos, dd.xpos, dd.xquat, dd.ten_length, self.cols, self.s, self.ten, int(r.head),
                  wp.vec3(*r.oC), wp.mat33(*r.RC.ravel()), float(r.x_pawl), float(r.x_anchor), float(r.half[0]), float(r.half[1]),
                  float(r.pitch), float(r.lead), float(r.jump), float(r.gain), float(r.bias_max), int(r.ncol), float(r.slack), self.enabled,
                  self.latched, self.advance, self.bias, self.j, self.mm.tendon_range])

    def teeth(self):
        return np.round(np.maximum(0.0, self.latched.numpy() - self.rat.lead) / self.rat.pitch).astype(int)

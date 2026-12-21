"""Per-step task logic: button -> motor, bit magnet, logical thread. Plain MuJoCo (CPU) reference implementation.

Call Logic.step(m, d) before every mj_step. Each rule reads a few state numbers and writes ctrl, xfrc_applied or
eq_active, all of which MJWarp keeps per world, so the port is one small kernel per rule.
"""
import math

import mujoco
import numpy as np

import params as P


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Logic:
    def __init__(self, m, info):
        self.m, self.info, self.p = m, info, info['p']
        self.omega = self.p.rpm * 2 * math.pi / 60
        self.alpha = m.opt.timestep / P.FORCE_FILTER
        self.f = np.zeros(3)                 # filtered tip force per hole
        self.screw_in = [None, None, None]   # hole -> engaged screw
        self.t_engage = [None, None, None]
        self.board_yaw = self.p.board_yaw

    def step(self, m, d):
        info, p = self.info, self.p
        # 1. button -> motor: past the switching travel the spindle is driven clockwise (seen from the rear) at the
        #    set speed, torque-limited by the actuator force range; otherwise the speed loop holds it at zero.
        pressed = d.qpos[info['btn']] > P.BTN_ON
        d.ctrl[info['motor']] = -self.omega if pressed else 0.0
        # 2. magnet: pulls the bit's shank end to the socket floor along the socket axis while it is inside the bore.
        n = -d.xmat[info['spindle']].reshape(3, 3)[:, 2]            # out of the socket
        ps, pb = d.site_xpos[info['socket']], d.site_xpos[info['bit_end']]
        r = pb - ps
        gap = float(r @ n)
        lat = float(np.linalg.norm(r - gap * n))
        d.xfrc_applied[info['bit']] = 0
        d.xfrc_applied[info['spindle']] = 0
        self.gap, self.lat = gap, lat
        if -0.0005 < gap < P.MAG_RANGE and lat < 0.0015:
            F = -n * p.magnet * (1 - max(gap, 0.0) / P.MAG_RANGE)
            for b, s in ((info['bit'], 1.0), (info['spindle'], -1.0)):
                d.xfrc_applied[b, :3] = s * F
                d.xfrc_applied[b, 3:] = np.cross(pb - d.xipos[b], s * F)
        # 3. logical thread: a screw standing on the thread start engages when it is upright within the tolerance,
        #    pressed with at least the minimum force, turning clockwise, and at the thread's start angle.
        for i in range(3):
            self.f[i] += self.alpha * (d.sensordata[info['touch'][i]] - self.f[i])
            if self.screw_in[i] is not None or self.f[i] < P.ENGAGE_FORCE:
                continue
            Rp = d.xmat[info['plug_body'][i]].reshape(3, 3)
            hole = d.xpos[info['plug_body'][i]]
            for j in range(3):
                if any(s == j for s in self.screw_in):
                    continue
                sb = info['screw_body'][j]
                if np.linalg.norm(d.xpos[sb] - hole) > 0.0015:
                    continue
                R = d.xmat[sb].reshape(3, 3)
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 2] @ Rp[:, 2])))))
                wz = float(d.qvel[info['screw_v'][j] + 3: info['screw_v'][j] + 6] @ np.array([0, 0, 1.0]))   # body-frame z rate
                Rrel = Rp.T @ R
                psi = math.atan2(Rrel[1, 0], Rrel[0, 0]) + d.qpos[info['th_phi'][i][0]]      # screw angle from the thread start
                psi = _wrap(psi)
                if tilt <= P.ENGAGE_TILT_DEG and wz < -P.ENGAGE_SPIN and abs(psi) < math.radians(P.ENGAGE_PHASE_DEG):
                    (qs, vs), (qp, vp) = info['th_s'][i], info['th_phi'][i]
                    d.qpos[qp], d.qpos[qs] = psi, P.LEAD * psi
                    d.qvel[vp], d.qvel[vs] = wz, P.LEAD * wz
                    d.eq_active[info['weld'][i][j]] = 1
                    self.screw_in[i], self.t_engage[i] = j, d.time
                    break
        return pressed

    def screw_state(self, d, i):
        """(screw index or None, head top above the board top, tilt in deg, turns) for hole i; nearest screw if none engaged."""
        info = self.info
        hole = d.xpos[info['board']] + d.xmat[info['board']].reshape(3, 3) @ np.array([0, (i - 1) * P.CELL, 0])
        j = self.screw_in[i]
        if j is None:
            j = int(np.argmin([np.linalg.norm((d.xpos[b] - hole)[:2]) for b in info['screw_body']]))
        sb = info['screw_body'][j]
        R = d.xmat[sb].reshape(3, 3)
        head = d.xpos[sb] + P.SCREW_L * R[:, 2]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
        return self.screw_in[i], float(head[2] - hole[2]), tilt, float(d.qpos[info['th_phi'][i][0]] / (2 * math.pi)), float(np.linalg.norm((head - hole)[:2]))

    def flush(self, d, i):
        j, h, tilt, _, off = self.screw_state(d, i)
        return j is not None and P.FLUSH_LO <= h <= P.FLUSH_HI and tilt < P.FLUSH_TILT_DEG

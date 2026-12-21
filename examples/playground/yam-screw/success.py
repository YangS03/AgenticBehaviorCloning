"""yam-screw success predicate and task state on the device (the lineage env.ScrewEnv._features, unchanged).

    f = features(v, ix, stage)       # v: torch views of the MuJoCo-Warp state (ScrewBackend.v), ix: ScrewBackend.ix
    success(f, stage), error(f, stage)

Full task: success = logic.Logic.flush on all three holes (engaged in the thread, head 0.2 mm below to 0.05 mm above
the board top, tilt < 2 deg). Stage bit_into_driver: the bit seated in the driver's socket and let go (shank end within
+-BIT_SEAT_GAP of the socket floor along the axis and BIT_SEAT_LAT of the axis, no robot geom touching the bit).
error = the progress potential's distance to its end (lower is closer, RLEnv's interval error): full task 13 - the sum of
the sub-goals (per hole a screw standing on the thread start, engaged, driven depth 0..1, flush; plus the bit held in the
driver socket, logic's magnet zone); stage bit_into_driver 1 - bit_in.
Kinematics are those MuJoCo-Warp left after the last substep (positions of the start of that substep), as the lineage env.
"""
import math

import torch

import params as P

H_START = P.SCREW_L + P.THREAD_Z                    # head top above the board top with the tip on the thread start
BIT_SEAT_GAP, BIT_SEAT_LAT = 0.0005, 0.0005         # m: bit seated (the expert's check after release: |gap| < 0.5 mm)
STAGES = ('bit_into_driver',)
FULL_POTENTIAL = 13.


def quat2mat(q):
    """(..., 4) MuJoCo quaternions (w, x, y, z) -> (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def bit_seated(gap, lat):
    return (abs(gap) <= BIT_SEAT_GAP) & (lat <= BIT_SEAT_LAT)


def holes(v, ix):
    """(W, 3, 3) hole centres on the board top (logic.screw_state); ix.hole_offset (3, 3): the holes in the board frame."""
    b = ix.board
    return v['xpos'][:, b][:, None] + torch.einsum('wij,kj->wki', v['xmat'][:, b], ix.hole_offset)


def bit_touched(v, ix):
    """(W,) bool: a robot geom is in contact with the bit (MuJoCo-Warp contact buffer of the last collision pass)."""
    W = v['xpos'].shape[0]
    g = v['con_geom'].long().clamp(0, len(ix.geom_robot) - 1)
    live = torch.arange(len(g), device=g.device) < v['nacon'][0]
    a, b = g[:, 0], g[:, 1]
    hit = live & ((ix.geom_robot[a] & ix.geom_bit[b]) | (ix.geom_robot[b] & ix.geom_bit[a]))
    out = torch.zeros(W, dtype=torch.long, device=g.device)
    out.index_add_(0, v['con_world'].long().clamp(0, W - 1), hit.long())
    return out > 0


def features(v, ix, stage=None):
    """Per-hole task state: dict of (W, 3) tensors, the bit-in-socket flag (W,) and, for stage bit_into_driver, seated."""
    v = dict(v, xmat=quat2mat(v['xquat']), site_xmat=quat2mat(v['site_xquat']))
    hc = holes(v, ix)
    sp = v['xpos'][:, ix.screw_body]                                 # W,3(screw),3
    sR = v['xmat'][:, ix.screw_body]                                 # W,3,3,3
    si = v['screw_in'].long()                                        # W,3(hole)
    dxy = (sp[:, None, :, :2] - hc[:, :, None, :2]).norm(dim=-1)     # W,hole,screw
    j = torch.where(si >= 0, si, dxy.argmin(-1))
    head = sp + P.SCREW_L * sR[..., :, 2]
    head_j = torch.gather(head, 1, j[..., None].expand(-1, -1, 3))
    tilt_s = torch.rad2deg(torch.acos(sR[..., 2, 2].clamp(-1, 1)))  # W,screw
    tilt = torch.gather(tilt_s, 1, j)
    h = head_j[..., 2] - hc[..., 2]
    engaged = si >= 0
    flush = engaged & (h >= P.FLUSH_LO) & (h <= P.FLUSH_HI) & (tilt < P.FLUSH_TILT_DEG)
    # standing on the thread start: logic's engagement geometry (screw origin within 1.5 mm of the plug, tilt <= 5 deg)
    pp = v['xpos'][:, ix.plug_body]
    pz = v['xmat'][:, ix.plug_body][..., :, 2]
    near = (sp[:, None] - pp[:, :, None]).norm(dim=-1) <= 0.0015    # W,hole,screw
    tilt_p = torch.rad2deg(torch.acos(torch.einsum('whi,wsi->whs', pz, sR[..., :, 2]).clamp(-1, 1)))
    placed = engaged | (near & (tilt_p <= P.ENGAGE_TILT_DEG)).any(-1)
    depth = torch.where(engaged, ((H_START - h) / H_START).clamp(0, 1), torch.zeros_like(h))
    # logic.py magnet zone: bit shank end along / across the socket axis
    n = -v['xmat'][:, ix.spindle][..., :, 2]
    r = v['site_xpos'][:, ix.bit_end] - v['site_xpos'][:, ix.socket]
    gap = (r * n).sum(1)
    lat = (r - gap[:, None] * n).norm(dim=1)
    bit_in = (gap > -0.0005) & (gap < P.MAG_RANGE) & (lat < 0.0015)
    turns = v['qpos'][:, ix.th_phi] / (2 * math.pi)
    out = dict(h=h, tilt=tilt, engaged=engaged, flush=flush, placed=placed, depth=depth, turns=turns, bit_in=bit_in,
               gap_lat=torch.stack([gap, lat], 1), holes=hc, xmat=v['xmat'], site_xmat=v['site_xmat'])
    if stage == 'bit_into_driver':
        out['bit_touched'] = bit_touched(v, ix)
        out['seated'] = bit_seated(gap, lat) & ~out['bit_touched']
    return out


def success(f, stage=None):
    return f['seated'] if stage == 'bit_into_driver' else f['flush'].all(1)


def error(f, stage=None):
    """Distance to the end of the progress potential (lower is closer), float64."""
    if stage == 'bit_into_driver':
        return 1. - f['bit_in'].double()
    return FULL_POTENTIAL - ((f['placed'].double() + f['engaged'].double() + f['depth'].double() + f['flush'].double()).sum(1)
                             + f['bit_in'].double())

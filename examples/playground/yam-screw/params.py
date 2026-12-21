"""Dimensions, estimated values and randomisation of the yam-screw task. Lengths in m, angles in rad unless named _deg.

Tags in comments: [std] standard, [spec] manufacturer page, [photo] measured from product photos (README), [user] user
decision, [est] estimate.
"""
import math
from dataclasses import dataclass, field

import numpy as np

# ---- screw: M3x5 countersunk, ISO 7046 [std]
PITCH = 0.0005
LEAD = PITCH / (2 * math.pi)
SH_R, SCREW_L, HEAD_K, HEAD_DK = 0.0015, 0.005, 0.00165, 0.0055
LAND = HEAD_K - (HEAD_DK / 2 - SH_R)      # 0.4 mm cylindrical land above the 1.25 mm cone [est split]
SLOT_HALF, RECESS = 0.0005, 0.0014        # cross recess: slot half width and depth [est, H1 table not available]
# ---- board [user]: 90 deg countersink, pilot bore 3.2 x 1.0 mm, fixed to the table
BORE_R, SINK_R, PILOT = 0.0016, 0.0032, 0.001
SINK_D = SINK_R - BORE_R
CELL, BORDER, RAIL_W = 0.025, 0.010, 0.016   # hole pitch; seat: margin beyond the end holes, width [est]
THREAD_Z = -(SINK_D + PILOT)              # thread start (plug top) below the board top
# the plug is the top of a sphere of this radius (0.11 mm lower at the rim of the screw end): sphere-cylinder is an
# analytic pair on MJWarp, a cylinder end on a cylinder end is not (gpu.py), and the dome keeps a standing screw upright
PLUG_R = 0.010
TIP_H = 0.0002                            # collision disc at the screw tip that meets the plug (scene._screw)
# ---- printed board and drop-in seat [user: 200 mm square, seat flush in a pocket, no retention, a tray for the screws],
# the parts of cad/board_seat.py (board.py: collision pieces). The screws and the bit lie in the tray, the driver on the
# table beside the board. The pocket is at the board's robot-side edge and open to it: the seat's long face is the board's face
# there, so the fingers that stand a screw in a hole hang in front of the board (they reach 10 mm below the screw tip).
BOARD_L, BOARD_H = 0.200, 0.025           # square side; board top (= seat top = hole tops) above the table
BOARD_OFF = (BOARD_L / 2 - RAIL_W / 2, 0.0)   # board centre from the middle hole, board frame (x across the holes, y along)
SEAT_H, FIT, KEY = 0.0085, 0.0002, 0.004  # seat height = pocket depth; gap to the pocket walls; cut corner (+x, +y)
TRAY_XY, TRAY_L, TRAY_D = (0.044, 0.0), 0.050, 0.0015   # screw tray: centre (board frame), square floor, depth; walls at 45 deg
TRAY_EDGE, TRAY_GAP = 0.004, 0.012        # screws start: tip and head centre this far inside the floor edge; between screw centres
# ---- start layout [user]. Driver: on the table in a strip beside the board, on its -y side (towards the right arm),
# lying along the board's x. Bit: in the tray with the screws, its tip outwards.
DRV_STRIP, DRV_DX, DRV_DY = (0.090, -0.165), 0.025, 0.010   # driver middle (board frame) and its range along x, y
DRV_YAW_DEG, DRV_DYAW_DEG = 0.0, 10.0     # axis nose -> rear in the board frame, and its range
BIT_OUT_DEG, BIT_DYAW_DEG = -90.0, 30.0   # tip direction in the board frame (towards the right arm), and its range
# the hand that picks the bit goes into the tray: where its pads close (from the shank end), and half its footprint
# along and across the bit (fingers 42.7 mm wide, open 8 mm to either side) [robot pack, expert.py]
BIT_GRASP, BIT_HAND = 0.0215, (0.0214, 0.012)
TRAY_CLEAR = 0.004                        # screw tip and head centre start this far outside that footprint
# ---- driver: Xiaomi MJDDLSD003QW, 1:1 (cad/driver.py: visual meshes and the mass estimate; cad/README.md: source of
# every value). Lengths along the axis are from the nose tip.
DRV_L, DRV_R, DRV_MASS = 0.159, 0.0082, 0.059                # [spec]
DRV_COM, DRV_INERTIA = 0.0681, (1.19e-4, 1.89e-6)            # centre of mass, inertia about it (transverse, axial) [est, driver.py]
KNOB_L = 0.008                                                # torque knob at the rear end [photo]
NOSE_L, NOSE_R, NOSE_R_TIP = 0.0073, 0.0048, 0.0046          # stepped nose: length, radius at the shoulder and at the tip [photo]
KNURL_END, KNURL_R, KNURL_RIBS = 0.043, 0.0085, 60           # knurled sleeve from the nose shoulder to here [photo]
SLEEVE_BORE = 0.00495                                         # sleeve bore around the turning nose [est]
PAD_Z, PAD_LEN, PAD_W = 0.063, 0.0309, 0.0052                # L/R rocker pad: centre, length, width, rounded ends [photo]
BTN_Z, BTN_L_Z = 0.0515, 0.0755                               # centres of the letters R (the pressed point) and L [photo]
BTN_LEN, BTN_W = PAD_LEN / 2, PAD_W                           # the moving part: the R half of the pad
BTN_TRAVEL = 0.001                                            # [user]
BTN_PROUD, BTN_ON = 0.0012, 0.0006                            # pad top above the tube (more than the travel: the fingers are rigid), switching travel [est]
SOCKET_D, SOCKET_AF = 0.0123, 0.00404                         # depth [photo]; across flats: ISO 1173 D4 socket 3.99-4.04 mm, loosest
SPIN_ARMATURE, MOTOR_GAIN = 1e-4, 0.02                        # reflected rotor inertia, speed loop gain [est]
# ---- bit: PH1, C4 x 28 mm [spec]; lengths from the shank end. Full hex to BIT_HEX_L, cone to the shaft at
# BIT_TAPER_END [photo]; shaft = PH1 wing diameter 3 mm [est]
BIT_L, BIT_AF, BIT_HEX_L, BIT_TAPER_END, BIT_SHAFT_R = 0.028, 0.004, 0.0183, 0.0202, 0.0015
BIT_GROOVE = (0.003, 0.004, 0.0003)       # neck groove in the shank: from, to, depth below the flats (visual only) [est]
BIT_CORE = (0.0009, 0.0262)               # core between the wings: radius at this distance from the shank end [est]
BLADE = (0.0015, 0.0003, 0.002)           # cross wing: half width, half thickness, half length from the tip (it starts inside the shaft) [est]
BLADE_TIP = (0.0004, 0.00015, 0.0010)   # PH1 point: wing half length and half thickness at the very tip, taper length (estimate)
# ---- logical thread [user]
ENGAGE_TILT_DEG, ENGAGE_FORCE, ENGAGE_PHASE_DEG, ENGAGE_SPIN = 5.0, 1.0, 15.0, 1.0
FORCE_FILTER = 0.02                       # s, low-pass of the tip force
# ---- magnet [user]: 3 N at contact, zero at 2.5 mm
MAG_RANGE = 0.0025
NCONMAX, NJMAX = 320, 1280               # MJWarp buffers per world: contacts, constraint rows (gpu.py)
# ---- success
FLUSH_LO, FLUSH_HI, FLUSH_TILT_DEG = -0.0002, 0.00005, 2.0


@dataclass
class Params:
    dt: float = 0.0005
    board_xy: tuple = (0.24, 0.0)
    board_yaw: float = 0.0
    thread_phase: tuple = (0.0, 0.0, 0.0)
    screws: tuple = ()                            # tip x, y, yaw of the axis (tip -> head); in the tray (tray_layout)
    bit: tuple = ()                               # shank end x, y, yaw of the axis (shank end -> tip); in the tray
    bit_flat: int = 0
    driver: tuple = ()                            # nose tip x, y, yaw of the axis (nose -> rear); on the table
    driver_roll: float = 0.0                      # button direction from straight up
    spindle0: float = 0.0
    mu_part: float = 0.6
    mu_seat: float = 0.3
    thread_torque: float = 0.003
    rpm: float = 200.0
    torque: float = 0.05
    magnet: float = 3.0
    btn_force: float = 2.5

    def hole(self, i):
        """World xy of hole i (row along the board's y axis)."""
        c, s = math.cos(self.board_yaw), math.sin(self.board_yaw)
        y = (i - 1) * CELL
        return np.array([self.board_xy[0] - s * y, self.board_xy[1] + c * y])


def nominal(seed=0):
    """The nominal layout; seeds above 0 move the loose parts a little (5 mm, 5 deg) and draw the angles nobody sets
    by hand (spindle, thread start, driver roll within 10 deg)."""
    p = Params()
    p.bit, p.screws = tray_layout()
    yaw = math.radians(DRV_YAW_DEG)
    mid = np.array(p.board_xy) + DRV_STRIP
    p.driver = (*(mid - DRV_L / 2 * np.array([math.cos(yaw), math.sin(yaw)])), yaw)
    if seed:
        rng = np.random.default_rng(seed)
        jit = lambda v: (v[0] + rng.uniform(-0.005, 0.005), v[1] + rng.uniform(-0.005, 0.005), v[2] + math.radians(rng.uniform(-5, 5)))
        p.screws = tuple(jit(s) for s in p.screws)
        p.bit, p.driver = jit(p.bit), jit(p.driver)
        p.driver_roll = math.radians(rng.uniform(-10, 10))
        p.spindle0 = rng.uniform(-math.pi, math.pi)
        p.thread_phase = tuple(rng.uniform(-math.pi, math.pi, 3))
    return p


def tray_layout():
    """Nominal start of the bit and the screws in the tray (world poses at the nominal board pose): the bit on the far
    side of the tray, along the row of holes, the screws in a row on the robot's side."""
    a = math.radians(BIT_OUT_DEG)
    u, o = np.array([math.cos(a), math.sin(a)]), np.array(Params.board_xy) + TRAY_XY
    bit = (*(o + [0.012, 0] + (0.003 - BIT_GRASP) * u), a)
    screws = tuple((*(o + [-0.013, k * 0.014] - SCREW_L / 2 * np.array([math.cos(y), math.sin(y)])), y) for k, y in ((1, 0.5), (0, 2.2), (-1, -1.2)))
    return bit, screws


def sample(rng):
    """Random episode (README, randomisation table)."""
    p = Params()
    p.board_xy = (0.24 + rng.uniform(-0.03, 0.03), rng.uniform(-0.04, 0.04))
    p.board_yaw = math.radians(rng.uniform(-15, 15))
    p.thread_phase = tuple(rng.uniform(-math.pi, math.pi, 3))
    c, s = math.cos(p.board_yaw), math.sin(p.board_yaw)
    world = lambda q: (p.board_xy[0] + c * q[0] - s * q[1], p.board_xy[1] + s * q[0] + c * q[1])    # from the board frame
    # driver: on the table in its strip beside the board (board frame)
    yaw = math.radians(DRV_YAW_DEG + rng.uniform(-DRV_DYAW_DEG, DRV_DYAW_DEG))
    mid = np.array(DRV_STRIP) + [rng.uniform(-DRV_DX, DRV_DX), rng.uniform(-DRV_DY, DRV_DY)]
    p.driver = (*world(mid - DRV_L / 2 * np.array([math.cos(yaw), math.sin(yaw)])), yaw + p.board_yaw)
    lim, opening = TRAY_L / 2 - TRAY_EDGE, TRAY_L / 2 + TRAY_D

    def place():
        """Bit and screws on the tray floor (tray frame). Bit: tip outwards within BIT_DYAW_DEG, both ends on the floor,
        the picking hand's footprint inside the tray opening. Screws: any yaw, clear of that footprint and of each other."""
        for _ in range(1000):
            a = math.radians(BIT_OUT_DEG + rng.uniform(-BIT_DYAW_DEG, BIT_DYAW_DEG))
            u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            end = rng.uniform(-lim, lim, 2)                   # shank end
            g = end + BIT_GRASP * u                           # where the pads close
            corners = [g + i * BIT_HAND[0] * u + j * BIT_HAND[1] * v for i in (-1, 1) for j in (-1, 1)]
            if np.all(np.abs(end + BIT_L * u) < lim) and np.all(np.abs(corners) < opening):
                break
        else:
            raise RuntimeError('no free spot')
        p.bit = (*world(end + TRAY_XY), a + p.board_yaw)
        clear = lambda q: abs((q - g) @ u) > BIT_HAND[0] + TRAY_CLEAR or abs((q - g) @ v) > BIT_HAND[1] + TRAY_CLEAR
        sc, mids = [], []
        for _ in range(3000):
            tip, yaw = rng.uniform(-lim, lim, 2), rng.uniform(-math.pi, math.pi)     # tip on the floor (tray frame), world yaw
            head = tip + SCREW_L * np.array([math.cos(yaw - p.board_yaw), math.sin(yaw - p.board_yaw)])
            if np.all(np.abs(head) < lim) and clear(tip) and clear(head) and all(np.hypot(*((tip + head) / 2 - o)) > TRAY_GAP for o in mids):
                mids.append((tip + head) / 2)
                sc.append((*world(tip + TRAY_XY), yaw))
                if len(sc) == 3:
                    break
        else:
            raise RuntimeError('no free spot')
        p.screws = tuple(sc)

    for attempt in range(100):                # a crowded draw is drawn again as a whole
        try:
            place()
            break
        except RuntimeError:
            if attempt == 99:
                raise
    p.driver_roll = math.radians(rng.uniform(-30, 30))
    p.bit_flat = int(rng.integers(6))
    p.spindle0 = rng.uniform(-math.pi, math.pi)
    p.mu_part = rng.uniform(0.4, 0.8)
    p.mu_seat = rng.uniform(0.2, 0.4)
    p.thread_torque = rng.uniform(0.002, 0.004)
    p.rpm = rng.uniform(170, 200)
    p.torque = rng.uniform(0.04, 0.06)
    p.magnet = rng.uniform(2.0, 4.0)
    p.btn_force = rng.uniform(2.0, 3.0)
    return p

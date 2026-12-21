"""Station 2: two hands open a free 500 mL bottle. The left hand picks it up, the right-hand fingers unscrew the cap.

Nothing on the bench holds the bottle. Roles follow what people do with a bottle this size:
  - Left hand (`ur10e` + `sharpa-wave-left`): wraps the bottle body, lifts it 40 mm and steadies it.
  - Right hand (`ur10e` + `sharpa-wave-right`): thumb, index and middle roll the cap by finger gaiting (press, roll
    ~100 deg, let go, come back). The arm holds one commanded pose for the whole unscrewing; only finger joints move.
Then the right fingers lift the cap off and put it on the bench, and the left hand sets the bottle down.

Framework capabilities used:
  - 2.2.11 `behavior.threads`: right-hand helix, 3 mm lead, 1.25 turns engaged, dry thread torque 0.015 N*m.
  - 4.4 `MultiTipSolver`: fingertip gait in the measured hand frame, and arm poses.
  - 3.4.10 compliant fingertip pads (part of the hand packs).
Every contact is ordinary friction contact; the fingertip targets follow the measured cap pose.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ars.base.project.loading import load_project
from ars.base.project.media import Video
from ars.base.sim.solvers import mujoco_solver
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.robots.ik.multi_tip import MultiTipSolver
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[3]

BENCH_Z = 0.850
RISER_H = 0.014
SOUTH_Y = +1.45

# Round 500 mL reagent bottle (68 mm OD, 178 mm tall) standing free on the bench + 36 mm OD x 16 mm knurled cap.
STATION_2 = {
    "bench_xy": (-1.95, SOUTH_Y),
    "base_left": [-2.50, SOUTH_Y + 0.05, BENCH_Z + RISER_H],
    "base_right": [-1.27, SOUTH_Y + 0.05, BENCH_Z + RISER_H],
    "bottle": [-1.82, SOUTH_Y - 0.13, BENCH_Z],
    "bottle_body_r": 0.034,
    "bottle_neck_r": 0.0138,      # 27.6 mm neck collider OD (1.2 mm radial clearance inside cap bore)
    "mouth_z": 0.178,
    "cap_outer_r": 0.0180,
    "cap_inner_r": 0.0150,
    "cap_skirt_lo": -0.0080,
    "cap_skirt_hi": +0.0055,
    "cap_top_z": +0.0080,
    "cap_anchor_z": -0.0035,      # 4.5 mm unthreaded skirt lead-in below the first internal thread
    "lead": 0.0030,
    "turns": 1.50,
    "init_turns": 1.25,           # 450 deg of unscrewing
    "turn_torque": 0.015,         # thread dry friction torque (N*m)
    "capture_turn": 0.45,         # deliberate ~26 deg CW turn needed to re-engage
}

LEFT, RIGHT = "st2_left", "st2_right"
ARM = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
SEED_LEFT = (0.0, -2.02, -2.45, -1.75, -1.57, -3.11)     # elbow up, hand low beside the bottle
SEED_RIGHT = (-3.0, -1.75, 2.35, -0.30, 1.65, -1.75)     # elbow up, hand above the cap

# ---- Left hand: wrap around the bottle body ----
R_LEFT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # fingers +X, thumb side up, palm -Y
WRAP_AXIS = np.array([0.0521, -0.018, 0.0963])   # bottle axis point in the hand frame
WRAP_HEIGHT = 0.0754                             # height of that point above the bottle base
WRAP_CLOSED = {"thumb_CMC_FE": 1.8, "thumb_CMC_AA": -0.3, "thumb_MCP_FE": 0.6704, "thumb_IP": 0.5651, "pinky_CMC": 0.1}
WRAP_OPEN = {"thumb_CMC_FE": 1.0, "thumb_CMC_AA": -0.3, "thumb_MCP_FE": -0.1, "thumb_IP": 0.1, "pinky_CMC": 0.1}
for _f in ("index", "middle", "ring", "pinky"):
    WRAP_CLOSED.update({f"{_f}_MCP_FE": 0.6, f"{_f}_PIP": 1.3671, f"{_f}_DIP": 1.2})
    WRAP_OPEN.update({f"{_f}_MCP_FE": 0.05, f"{_f}_PIP": 0.15, f"{_f}_DIP": 0.15})
LIFT = 0.040

# ---- Right hand: cap gait. Tip-centre targets are cylinder coordinates about the cap axis ----
# Pose found by a search over wrist poses for the longest finger-only stroke (117-131 deg reachable, ~100 used).
FINGERS = ("thumb", "index", "middle")
GAIT_CAP = np.array([0.0556, 0.0212, 0.1400])            # cap centre in the hand frame
GAIT_AXIS = np.array([-0.9211, -0.1566, -0.3565])        # cap axis in the hand frame
GAIT_PHASE = np.array([-0.3419, 3.8241, 2.2687])
GAIT_HEIGHT = np.array([-0.0033, -0.0060, 0.0046])
GAIT_SEED = {
    "thumb_CMC_FE": 0.7663, "thumb_CMC_AA": 0.0658, "thumb_MCP_FE": 0.7171, "thumb_MCP_AA": -0.1602, "thumb_IP": 0.6805,
    "index_MCP_FE": 0.1410, "index_MCP_AA": -0.1105, "index_PIP": 0.7550, "index_DIP": 0.7784,
    "middle_MCP_FE": 0.0711, "middle_MCP_AA": 0.1578, "middle_PIP": 0.9499, "middle_DIP": 0.9254,
    # Ring and little finger stay half-extended beside the bottle neck.
    "ring_MCP_FE": 0.0, "ring_MCP_AA": 0.30, "ring_PIP": 0.50, "ring_DIP": 0.30,
    "pinky_MCP_FE": 0.05, "pinky_MCP_AA": 0.33, "pinky_PIP": 0.50, "pinky_DIP": 0.30,
}
STROKE_DEG = (-45.0, 55.0)
PRESS = 0.005          # commanded depth of the tip centres past contact (compliant finger servos turn it into force)
OPEN = 0.008           # radial opening while the fingers come back
CLEAR_Z = 0.12         # hand height above the cap before the approach
CAP_PLACE = np.array([0.12, -0.07])   # where the cap goes on the bench, relative to the bottle's first position


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def body_pose(ex, match) -> tuple[np.ndarray, np.ndarray]:
    idx = next(i for i, lbl in enumerate(ex.model.body_label) if match(lbl))
    with ex.read_state() as st:
        q = np.asarray(st.body_q.numpy()[idx], float)
    return q[:3], Rotation.from_quat(q[3:7]).as_matrix()


def obj_pose(ex, name: str) -> tuple[np.ndarray, np.ndarray]:
    return body_pose(ex, lambda lbl: f"{name}/" in lbl)


def _tilt(axis: np.ndarray) -> np.ndarray:
    """Smallest rotation taking world +Z onto `axis`."""
    v = np.cross([0.0, 0.0, 1.0], axis)
    s = float(np.linalg.norm(v))
    return np.eye(3) if s < 1e-9 else Rotation.from_rotvec(v / s * math.atan2(s, float(axis[2]))).as_matrix()


class Hand:
    """One Sharpa Wave hand alone: forward kinematics and gait IK in its own base frame."""

    def __init__(self, repo_root: Path, side: str) -> None:
        self.side = side
        pack = repo_root / "content" / "robots" / "hands" / f"sharpa-wave-{side}"
        entry = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))["entry"]
        spec = mujoco.MjSpec.from_file(str(pack / entry))
        self.pad: dict[str, float] = {}
        for f in FINGERS:   # a site at the centre of each spherical fingertip end
            g = next(g for g in spec.geoms if g.name == f"{side}_{f}_fingertip_collision")
            axis = Rotation.from_quat(np.array(g.quat)[[1, 2, 3, 0]]).as_matrix()[:, 2]
            spec.body(f"{side}_{f}_DP").add_site(name=f"{f}_centre", pos=np.array(g.pos) + axis * g.size[1])
            self.pad[f] = float(g.size[0])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.solver = MultiTipSolver(self.model)

    def named(self, short: dict[str, float]) -> dict[str, float]:
        joints = {self.model.joint(j).name: 0.0 for j in range(self.model.njnt)}
        joints.update({f"{self.side}_{k}": v for k, v in short.items()})
        return joints

    def fingertips(self, joints: dict[str, float]) -> dict[str, np.ndarray]:
        """Fingertip centres in the hand base frame."""
        for k, v in joints.items():
            self.data.qpos[self.model.joint(k).qposadr[0]] = v
        mujoco.mj_kinematics(self.model, self.data)
        return {f: self.data.site(f"{f}_centre").xpos.copy() for f in FINGERS}


class Station2Controller:
    """Left hand holds the bottle, right-hand fingers gait the cap off. `play()` yields once per control step."""

    def __init__(self, ex, repo_root: Path = REPO, *, planned: bool = False) -> None:
        self.ex = ex
        self.planned = planned     # open loop on nominal poses (perf schedule); otherwise poses are measured
        self.hands = {LEFT: Hand(Path(repo_root), "left"), RIGHT: Hand(Path(repo_root), "right")}
        self.arms = {b.instance: MultiTipSolver(b.kinematic_xml, mount_pose=self._mount(b.instance))
                     for b in ex.model_bindings if b.instance in (LEFT, RIGHT)}
        self.palm = {inst: self._palm_offset(inst) for inst in self.arms}
        self.rigid = mujoco_solver(ex.solver)
        self.mj_m = self.rigid.mj_model
        self.body_names = [self.mj_m.body(i).name for i in range(self.mj_m.nbody)]

        # Right-hand orientation: cap axis up, fingers reaching over from +X (the right arm's side).
        z = GAIT_AXIS / np.linalg.norm(GAIT_AXIS)
        x = np.cross(z, [0.0, 1.0, 0.01])
        x /= np.linalg.norm(x)
        up = np.column_stack([x, np.cross(z, x), z]).T
        yaw = math.pi - math.atan2(up[1, 2], up[0, 2])
        self.R_right = Rotation.from_euler("z", yaw).as_matrix() @ up
        self.phase0 = GAIT_PHASE + yaw

        self.bottle0 = np.array(STATION_2["bottle"], float)
        self.cap0 = self.bottle0 + [0.0, 0.0, STATION_2["mouth_z"] - STATION_2["cap_anchor_z"] - STATION_2["lead"] * STATION_2["init_turns"]]
        self.wrap = {k: self.hands[LEFT].named(v) for k, v in (("open", WRAP_OPEN), ("closed", WRAP_CLOSED))}
        self.fingers = self.hands[RIGHT].named(GAIT_SEED)
        self.arm_q = {LEFT: dict(zip(ARM, SEED_LEFT)), RIGHT: dict(zip(ARM, SEED_RIGHT))}
        self.hand_target: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # commanded pose of each hand base
        self.cmd: dict[str, dict[str, float]] = {}
        self.max_ik_mm = 0.0
        self.phase = "start"
        self.log: list[dict] = []
        self.audit = {"cap": {}, "bottle": {}, "hands": 0.0, "left_bottle": {}, "left_cap": {}}
        self.wrist: list[np.ndarray] = []
        self.gaiting = False
        self.turns_at: dict[str, float] = {}   # thread turns left at the end of each phase
        self.metrics: dict = {}

        # Start: left hand open beside the bottle (north-west of it), right hand open above the cap.
        self._arm(LEFT, self._wrap_position(self.bottle0) + [-0.04, 0.10, 0.0], R_LEFT, self.wrap["open"], first=True)
        self._gait(math.radians(STROKE_DEG[0]), OPEN, self.cap0, np.array([0.0, 0.0, 1.0]),
                   (self._above(self.cap0), self.R_right), delta=2.5)
        self._arm(RIGHT, self._above(self.cap0) + [0.06, 0.02, CLEAR_Z + LIFT], self.R_right, self.fingers, first=True)

    # ---- kinematics ----
    def _mount(self, inst: str) -> tuple[float, ...]:
        yaw = 0.0 if inst == LEFT else math.pi
        return (*STATION_2["base_left" if inst == LEFT else "base_right"], 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))

    def _palm_offset(self, inst: str) -> tuple[str, np.ndarray, np.ndarray]:
        """Palm site of the composed robot, expressed in the hand base body frame."""
        m, d = self.arms[inst].mjm, self.arms[inst].data
        mujoco.mj_kinematics(m, d)
        b = d.body(f"hand__{self.hands[inst].side}_hand_C_MC")
        s = d.site("hand__palm")
        R = b.xmat.reshape(3, 3)
        return "hand__palm", R.T @ (s.xpos - b.xpos), R.T @ s.xmat.reshape(3, 3)

    @staticmethod
    def _wrap_position(bottle: np.ndarray) -> np.ndarray:
        return bottle + [0.0, 0.0, WRAP_HEIGHT] - R_LEFT @ WRAP_AXIS

    def _above(self, cap: np.ndarray) -> np.ndarray:
        return cap - self.R_right @ GAIT_CAP

    def _arm(self, inst: str, p: np.ndarray, R: np.ndarray, fingers: dict[str, float], *, first: bool = False) -> dict[str, float]:
        """Arm command that puts the hand base at (p, R), with the given finger joints."""
        site, off, R_off = self.palm[inst]
        r = self.arms[inst].solve(
            {site: {"position": (p + R @ off).tolist(), "quaternion": Rotation.from_matrix(R @ R_off).as_quat().tolist()}},
            frame="world", seed=self.arm_q[inst], max_joint_delta=1.6 if first else 0.6, restarts=0,
            max_iterations=300 if first else 80, orientation_weight=0.5, allowed_actuators=self._arm_actuators(inst),
        )
        err = r["max_position_error_m"] * 1000.0
        if err > 1.0:
            raise RuntimeError(f"{inst}: arm IK misses the hand pose by {err:.2f} mm in phase {self.phase}: {r}")
        self.max_ik_mm = max(self.max_ik_mm, err)
        self.arm_q[inst] = {j: r["joints"][j] for j in ARM}
        self.hand_target[inst] = (np.array(p, float), R)
        cmd = {a: v for a, v in r["actuators"].items() if not a.startswith("hand__")}
        cmd.update({f"hand__{k}": v for k, v in fingers.items()})
        if first:
            self.cmd[inst] = cmd
        return cmd

    def _arm_actuators(self, inst: str) -> list[str]:
        m = self.arms[inst].mjm
        return [m.actuator(i).name for i in range(m.nu) if not m.actuator(i).name.startswith("hand__")]

    def _gait(self, angle: float, gap: float, cap: np.ndarray, axis: np.ndarray, hand, delta: float = 0.5) -> dict[str, float]:
        """Finger joints with the three tip centres `gap` outside the cap surface, rolled by `angle` about its axis."""
        p, R = hand
        W = _tilt(axis)
        side = self.hands[RIGHT].side
        targets = {}
        for f, ph, h in zip(FINGERS, self.phase0, GAIT_HEIGHT):
            rad = STATION_2["cap_outer_r"] + self.hands[RIGHT].pad[f] + gap
            w = cap + W @ np.array([rad * math.cos(ph + angle), rad * math.sin(ph + angle), h])
            targets[f"{f}_centre"] = (R.T @ (w - p)).tolist()
        r = self.hands[RIGHT].solver.solve(targets, seed=self.fingers, max_joint_delta=delta, restarts=0)
        out = dict(r["joints"])
        out.update({f"{side}_{k}": v for k, v in GAIT_SEED.items() if k.startswith(("ring", "pinky"))})
        if gap <= 0:
            self.max_ik_mm = max(self.max_ik_mm, r["max_position_error_m"] * 1000.0)
        self.fingers = out
        return out

    # ---- measurement ----
    def cap(self) -> tuple[np.ndarray, np.ndarray]:
        if self.planned:
            return self.cap0 + [0.0, 0.0, LIFT], np.array([0.0, 0.0, 1.0])
        p, R = obj_pose(self.ex, "bottle_cap")
        return p, R[:, 2]

    def hand(self, inst: str) -> tuple[np.ndarray, np.ndarray]:
        if self.planned:
            return self.hand_target[inst]
        side = self.hands[inst].side
        return body_pose(self.ex, lambda lbl: f"{inst}/" in lbl and lbl.endswith(f"{side}_hand_C_MC"))

    def states(self) -> dict:
        return {} if self.planned else self.ex.snapshot()["object_states"]

    def unscrewed(self) -> bool:
        return self.states().get("bottle_cap.unscrewed", 0.0) > 0.5

    def contacts(self) -> list[tuple[str, str, float]]:
        """Active contacts as (body, body, gap in mm; negative = penetration)."""
        d = getattr(self.rigid, "mjw_data", None)
        if d is not None and not getattr(self.rigid, "use_mujoco_cpu", False):
            n = int(d.nacon.numpy()[0])
            geom, dist = d.contact.geom.numpy()[:n], d.contact.dist.numpy()[:n]
        else:
            c = self.rigid.mj_data.contact
            geom, dist = c.geom, c.dist
        body = self.mj_m.geom_bodyid
        return [(self.body_names[int(body[int(a)])], self.body_names[int(body[int(b)])], float(s) * 1000.0)
                for (a, b), s in zip(geom, dist)]

    def observe(self) -> None:
        """Accumulate contact and wrist telemetry (call after a physics step)."""
        def worst(table: dict, key: str, gap: float) -> None:
            table[key] = round(min(table.get(key, 0.0), gap), 3)

        for a, b, gap in self.contacts():
            if gap > 0.0:
                continue
            for x, y in ((a, b), (b, a)):
                part = y.split("hand__")[-1]
                if LEFT in y and "bottle_cap" in x:
                    worst(self.audit["left_cap"], part, gap)
                elif LEFT in y and "reagent_bottle" in x:
                    worst(self.audit["left_bottle"], part, gap)
                elif RIGHT in y and "bottle_cap" in x:
                    worst(self.audit["cap"], part, gap)
                elif RIGHT in y and "reagent_bottle" in x:
                    worst(self.audit["bottle"], part, gap)
                elif RIGHT in y and LEFT in x:
                    self.audit["hands"] = round(min(self.audit["hands"], gap), 3)
        self.turns_at[self.phase] = round(self.states().get("bottle_cap.turns", 0.0), 3)
        if self.gaiting:
            self.wrist.append(self.hand(RIGHT)[1])

    # ---- motion ----
    def set_initial_pose(self) -> None:
        for inst, cmd in self.cmd.items():
            joints = {k: v for k, v in cmd.items() if k.startswith("hand__")}
            joints.update(self.arm_q[inst])
            self.ex.robots.set_joint_positions(inst, joints)
            self.ex.robots.set_actuator_controls(inst, cmd)

    def _apply(self, inst: str, a: dict[str, float], b: dict[str, float], u: float) -> None:
        self.cmd[inst] = {k: a[k] + (v - a[k]) * u for k, v in b.items()}
        if not self.planned:
            self.ex.robots.set_actuator_controls(inst, self.cmd[inst])

    def _move(self, n: int, goals: dict[str, dict[str, float]] | None = None) -> Iterator[dict]:
        start = {i: dict(self.cmd[i]) for i in goals or {}}
        for k in range(1, n + 1):
            for inst, goal in (goals or {}).items():
                self._apply(inst, start[inst], goal, smoothstep(k / n))
            yield self.cmd

    def _fingers(self, inst: str, joints: dict[str, float]) -> dict[str, dict[str, float]]:
        """Goal that changes finger joints and leaves the arm command alone."""
        return {inst: {**self.cmd[inst], **{f"hand__{k}": v for k, v in joints.items()}}}

    def _line(self, inst: str, n: int, p1: np.ndarray, fingers: dict[str, float], parts: int = 4) -> Iterator[dict]:
        """Straight hand translation at fixed orientation with one smooth speed profile."""
        p0, R = self.hand_target[inst]
        knots = [dict(self.cmd[inst])]
        knots += [self._arm(inst, p0 + (p1 - p0) * k / parts, R, fingers) for k in range(1, parts + 1)]
        for k in range(1, n + 1):
            u = smoothstep(k / n) * parts
            i = min(int(u), parts - 1)
            self._apply(inst, knots[i], knots[i + 1], u - i)
            yield self.cmd

    def play(self, *, max_cycles: int = 9) -> Iterator[dict]:
        up = np.array([0.0, 0.0, 1.0])
        lo, hi = (math.radians(a) for a in STROKE_DEG)
        self.phase = "settle"
        yield from self._move(20)
        b0 = self.bottle0 if self.planned else obj_pose(self.ex, "reagent_bottle")[0]

        self.phase = "left_reach"
        p_wrap = self._wrap_position(b0)
        yield from self._line(LEFT, 130, p_wrap, self.wrap["open"])
        self.phase = "left_wrap"
        yield from self._move(110, self._fingers(LEFT, self.wrap["closed"]))
        self.phase = "left_lift"
        yield from self._line(LEFT, 100, p_wrap + LIFT * up, self.wrap["closed"])
        yield from self._move(20)

        self.phase = "right_reach"
        cap, _ = self.cap()
        yield from self._line(RIGHT, 80, self._above(cap) + CLEAR_Z * up, self.fingers, parts=2)
        yield from self._line(RIGHT, 110, self._above(cap), self.fingers)
        yield from self._move(10)
        b_hold = None if self.planned else obj_pose(self.ex, "reagent_bottle")

        self.gaiting = True
        cycle, angle = 0, lo
        while cycle < max_cycles and not self.unscrewed():
            cycle += 1
            turns0 = self.states().get("bottle_cap.turns", 0.0)
            self.phase = f"cycle{cycle}_press"
            yield from self._move(24, self._fingers(RIGHT, self._gait(lo, -PRESS, *self.cap(), self.hand(RIGHT))))
            self.phase = f"cycle{cycle}_roll"
            for angle in np.linspace(lo, hi, 9)[1:]:
                yield from self._move(12, self._fingers(RIGHT, self._gait(angle, -PRESS, *self.cap(), self.hand(RIGHT))))
                if self.unscrewed():
                    break
            turns1 = self.states().get("bottle_cap.turns", 0.0)
            if not self.unscrewed():
                self.phase = f"cycle{cycle}_release"
                yield from self._move(20, self._fingers(RIGHT, self._gait(angle, OPEN, *self.cap(), self.hand(RIGHT))))
                self.phase = f"cycle{cycle}_return"
                for a in np.linspace(hi, lo, 7)[1:]:
                    yield from self._move(9, self._fingers(RIGHT, self._gait(a, OPEN, *self.cap(), self.hand(RIGHT))))
            turns2 = self.states().get("bottle_cap.turns", 0.0)
            self.log.append({"cycle": cycle, "rolled_deg": round((turns0 - turns1) * 360.0, 1),
                             "slipped_back_deg": round((turns2 - turns1) * 360.0, 1), "turns_left": round(turns2, 4)})
            if not self.planned:
                print("station2", self.log[-1], file=sys.stderr, flush=True)
        self.gaiting = False
        opened = self.unscrewed()
        b_open = None if self.planned else obj_pose(self.ex, "reagent_bottle")

        if opened or self.planned:
            self.phase = "cap_off"
            yield from self._line(RIGHT, 110, self.hand_target[RIGHT][0] + 0.075 * up, self.fingers)
            self.phase = "cap_carry"
            place = np.array([b0[0] + CAP_PLACE[0], b0[1] + CAP_PLACE[1], BENCH_Z - STATION_2["cap_skirt_lo"] + 0.003])
            shift = place - self.cap()[0]
            yield from self._line(RIGHT, 150, self.hand_target[RIGHT][0] + [shift[0], shift[1], 0.0], self.fingers)
            self.phase = "cap_down"
            yield from self._line(RIGHT, 150, self.hand_target[RIGHT][0] + (place - self.cap()[0]), self.fingers)
            self.phase = "cap_release"
            yield from self._move(40, self._fingers(RIGHT, self._gait(angle, OPEN, *self.cap(), self.hand(RIGHT))))
            yield from self._line(RIGHT, 120, self.hand_target[RIGHT][0] + 0.14 * up, self.fingers)
        self.phase = "bottle_down"
        yield from self._line(LEFT, 120, self.hand_target[LEFT][0] - (LIFT - 0.001) * up, self.wrap["closed"])
        self.phase = "left_release"
        yield from self._move(90, self._fingers(LEFT, self.wrap["open"]))
        yield from self._line(LEFT, 120, self.hand_target[LEFT][0] + [-0.04, 0.10, 0.0], self.wrap["open"])
        self.phase = "rest"
        yield from self._move(50)
        if not self.planned:
            self._finish(cycle, opened, b0, b_hold, b_open)

    def _finish(self, cycles: int, opened: bool, b0, b_hold, b_open) -> None:
        bp, bR = obj_pose(self.ex, "reagent_bottle")
        cp, cR = obj_pose(self.ex, "bottle_cap")

        def turned(a: np.ndarray, b: np.ndarray) -> float:
            return math.degrees(Rotation.from_matrix(a.T @ b).magnitude())

        def lean(R: np.ndarray) -> float:
            return round(math.degrees(math.acos(np.clip(float(R[2, 2]), -1.0, 1.0))), 2)

        W = self.wrist
        self.metrics = {
            "unscrewed": bool(opened),
            "engaged": float(self.states().get("bottle_cap.engaged", -1.0)),
            "cycles": cycles,
            "cap_rolled_by_fingers_deg": round(sum(r["rolled_deg"] for r in self.log), 1),
            "cap_slipped_back_deg": round(sum(r["slipped_back_deg"] for r in self.log), 1),
            "wrist_max_rotation_deg": round(max((turned(W[0], r) for r in W), default=0.0), 2),
            "wrist_total_rotation_deg": round(sum(turned(a, b) for a, b in zip(W[::10], W[10::10])), 2),
            "bottle_shift_while_gaiting_mm": round(float(np.linalg.norm(b_open[0] - b_hold[0])) * 1000.0, 2),
            "bottle_rotation_while_gaiting_deg": round(turned(b_hold[1], b_open[1]), 2),
            "bottle_lift_mm": round(float(b_hold[0][2] - b0[2]) * 1000.0, 1),
            "bottle_final_tilt_deg": lean(bR),
            "bottle_final_height_mm": round(float(bp[2] - BENCH_Z) * 1000.0, 2),
            "cap_final_tilt_deg": lean(cR),
            "cap_final_height_mm": round(float(cp[2] - BENCH_Z) * 1000.0, 2),
            "cap_to_bottle_mm": round(float(np.linalg.norm(cp[:2] - bp[:2])) * 1000.0, 1),
            "right_hand_on_cap_mm": self.audit["cap"],
            "right_hand_on_bottle_mm": self.audit["bottle"],
            "left_hand_on_bottle_mm": self.audit["left_bottle"],
            "left_hand_on_cap_mm": self.audit["left_cap"],
            "hand_to_hand_mm": self.audit["hands"],
            "max_ik_error_mm": round(self.max_ik_mm, 2),
            "turns_left_by_phase": self.turns_at,
            "cycle_log": self.log,
        }


def plan_perf_schedule(ex, repo_root: Path = REPO) -> dict[str, list[dict[str, float]]]:
    """Open-loop control sequence of both Station 2 robots on nominal poses, for perf.py."""
    ctrl = Station2Controller(ex, repo_root=repo_root, planned=True)
    ctrl.set_initial_pose()
    out: dict[str, list[dict[str, float]]] = {LEFT: [], RIGHT: []}
    for cmd in ctrl.play(max_cycles=1):
        for inst in out:
            out[inst].append(dict(cmd[inst]))
    return out


def _make_view(eye, target, width: int = 1280, height: int = 720, fx_scale: float = 1.05, spp: int = 32) -> dict:
    return dict(
        width=width,
        height=height,
        intrinsics=dict(
            fx=fx_scale * height,
            fy=fx_scale * height,
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
        ),
        world_from_optical=look_at_matrix(tuple(eye), tuple(target)).tolist(),
        options=dict(spp=spp, denoise=True),
    )


def views(spp: int = 32) -> dict[str, dict]:
    """Close-up on both hands, bottle and cap; a tighter one on the gait; the whole station. Same intrinsics."""
    b = np.array(STATION_2["bottle"], float)
    return {
        "closeup": _make_view(b + [-0.045, -0.275, 0.345], b + [0.02, 0.0, 0.165], spp=spp),
        "gait": _make_view(b + [0.091, -0.133, 0.263], b + [0.005, 0.0, 0.205], spp=spp),
        "wide": _make_view(b + [0.45, -1.05, 0.62], b + [0.0, 0.10, 0.22], spp=spp),
    }


def _capture_rgb(renderer, ex, view: dict) -> np.ndarray:
    with ex.read_state() as state:
        img = renderer.capture(state, view)[0]["color"]
    arr = np.asarray(img.cpu() if hasattr(img, "cpu") else img)[..., :3]
    if arr.dtype != np.uint8 and arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _make_framesheet(frames: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 4, rows: int = 4) -> None:
    if not frames:
        return
    idx = np.linspace(0, len(frames) - 1, min(cols * rows, len(frames)), dtype=int)
    tw, th = 480, 270
    sheet = Image.new("RGB", (tw * cols, th * rows), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        rgb, label = frames[int(i)]
        x0, y0 = (k % cols) * tw, (k // cols) * th
        sheet.paste(Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + tw - 4, y0 + 24], fill=(12, 14, 18))
        draw.text((x0 + 10, y0 + 8), label, fill=(245, 245, 245))
    sheet.save(out_path, quality=92)


def run_station2_standalone(
    out_dir: Path,
    *,
    device: str = "cuda:0",
    cache_root: Path | None = None,
    media_dir: Path | None = None,
    renderer_name: str = "nyx_reference",
    spp: int = 32,
    repo_root: Path = REPO,
    offline: bool = False,
) -> dict:
    """Build the full dexhand-factory scene and run (and optionally film) Station 2 on its own."""
    import build_assets

    t0 = time.perf_counter()
    scene_path = Path(build_assets.build_scene(out_dir / "scene", repo_root=repo_root, offline=offline)["scene"])
    cfg, _ = load_project(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache_root)
    ex.reset()
    for rcfg in cfg.model_robots:
        if rcfg.name not in (LEFT, RIGHT) and rcfg.initial_joints:
            ex.robots.set_joint_positions(rcfg.name, dict(rcfg.initial_joints))
    ctrl = Station2Controller(ex, repo_root=repo_root)
    ctrl.set_initial_pose()

    rend, videos, frames, stills = None, {}, [], {}
    shots = views(spp)
    if media_dir is not None:
        media_dir = Path(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)
        app_json = scene_path.parent / "appearance.json"
        if app_json.is_file():
            os.environ["ARS_RENDER_APPEARANCE"] = str(app_json)
        rend = renderers()[renderer_name].create(ex, media_dir / "render-work-s2")
        videos = {k: Video(media_dir / f"station2-two-hand-cap-{k}.mp4", (1280, 720), fps=25) for k in shots}

    step_times: list[float] = []
    for i, _ in enumerate(ctrl.play(), 1):
        ts = time.perf_counter()
        ex.step(1)
        step_times.append(time.perf_counter() - ts)
        if i % 4:
            continue
        ctrl.observe()
        if rend is None:
            continue
        rgb = {k: _capture_rgb(rend, ex, v) for k, v in shots.items()}
        for k, img in rgb.items():
            videos[k].write(img)
        if ctrl.phase not in stills and ctrl.phase in ("left_lift", "cycle1_roll", "cycle2_return", "cap_carry", "rest"):
            stills[ctrl.phase] = str(media_dir / f"still-station2-{ctrl.phase}.jpg")
            Image.fromarray(rgb["closeup"]).save(stills[ctrl.phase], quality=92)
        if i % 20 == 0:
            turns = ctrl.states().get("bottle_cap.turns", 0.0)
            frames.append((rgb["closeup"], f"t={i * 0.01:5.2f}s {ctrl.phase} turns left={turns:.2f}"))
    if rend is not None:
        for v in videos.values():
            v.close()
        rend.close()
        _make_framesheet(frames, media_dir / "framesheet-station2-two-hand-cap.jpg", cols=6, rows=6)
    ex.close()
    return {
        "station2": ctrl.metrics,
        "steps": len(step_times),
        "sim_s": round(len(step_times) * 0.01, 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "median_step_ms": round(float(np.median(step_times) * 1000.0), 3),
        "media_dir": str(media_dir) if media_dir is not None else None,
        "stills": stills,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run and film Station 2 (two hands open a free bottle)")
    ap.add_argument("--out", required=True, help="Output scene work directory")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--media-dir", default=None)
    ap.add_argument("--renderer", default="nyx_reference")
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_station2_standalone(
        out_dir,
        device=args.device,
        cache_root=Path(args.cache_root).resolve() if args.cache_root else None,
        media_dir=Path(args.media_dir).resolve() if args.media_dir else None,
        renderer_name=args.renderer,
        spp=args.spp,
        offline=args.offline,
    )
    (out_dir / "station2_metrics.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

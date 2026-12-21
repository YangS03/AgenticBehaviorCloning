"""Expert + abuse-battery evaluation harness for examples/cleaning/cafe-bar.

Runs every trajectory strictly through robot actuator controls (no teleport, no set_state),
evaluates all 3 declarative tasks at every 60 Hz control tick via OnlineEvaluator with solved
contact_pairs, checks 3x reset determinism and 3x expert repeat determinism, and optionally
saves sample archives for video rendering.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.recorded_trial import reset_digest
from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.records.samples import SampleColumns, write_columns
from ars.base.tasks.definition import load_task
from ars.world.physics.probes.contact_forces import contact_pairs, read_contact_forces
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.json"
TASKS = {
    "wipe_and_park": HERE / "task_wipe_and_park.json",
    "right_bottle": HERE / "task_right_bottle.json",
    "full_cleanup": HERE / "task_full_cleanup.json",
}

TABLE_TOP = 0.740
GRIP_OPEN = 0.0
GRIP_SPONGE = 185.0
GRIP_BOTTLE = 185.0


def _body_index(execution, suffix: str) -> int:
    for i, label in enumerate(execution.model.body_label):
        if label.endswith(suffix):
            return i
    raise KeyError(suffix)


class Controller:
    """Shared actuator-only controller wrapping OnlineEvaluator across all tasks."""

    def __init__(self, execution, tasks: dict, *, record_samples: bool = False, record_every: int = 2):
        self.ex = execution
        self.tasks = tasks
        self.evals = {name: OnlineEvaluator(t.goal) for name, t in tasks.items()}
        self.first_pass = {name: None for name in tasks}
        self.verdicts = {}
        self.samples = SampleColumns() if record_samples else None
        self.record_every = record_every
        self.nonfinite = 0
        self.step_i = 0

        self.ik = TcpSolver(execution, "arm", "default")
        self.home = pose(execution, self.ik.description)
        self.down = Rotation.from_quat(self.home[3:])
        self.grip_act = self.ik.description["channels"]["gripper"]["actuators"][0]

        self.bottle_idx = _body_index(execution, "/bottle")
        self.sponge_idx = _body_index(execution, "/pad")

        self.cur_pos = np.array(self.home[:3], dtype=float)
        self.cur_rot = self.down
        self.cur_grip = GRIP_OPEN
        self.prev_arm_cmd: dict[str, float] | None = None
        self.press_offset = 0.0

        self._observe(record=True)

    def _observe(self, *, record: bool = False) -> dict:
        snap = self.ex.snapshot()
        snap_c = dict(snap, worker_session_id="local", contact_pairs=contact_pairs(self.ex))
        self.nonfinite += int(snap["run_health"]["nonfinite"])
        for name, ev in self.evals.items():
            v = ev(snap_c)
            self.verdicts[name] = v
            if v["success"] and self.first_pass[name] is None:
                self.first_pass[name] = int(snap["step"])
        if self.samples is not None and (record or self.step_i % self.record_every == 0):
            self.samples.append(snap)
        return snap_c

    def sim_step(self, n: int = 1) -> None:
        for _ in range(n):
            self.ex.step(1)
            self.step_i += 1
            self._observe()

    def set_grip(self, val: float, hold: int = 26) -> None:
        self.cur_grip = val
        self.ex.robots.set_actuator_controls("arm", {self.grip_act: val})
        self.sim_step(hold)

    def drive(self, pos, rot, *, max_dq: float = 0.045) -> None:
        inputs = self.ik.solve([*pos, *rot.as_quat()])["inputs"]
        if self.prev_arm_cmd is None:
            self.prev_arm_cmd = {k: float(v) for k, v in inputs.items()}
            self.ex.robots.set_actuator_controls("arm", {**self.prev_arm_cmd, self.grip_act: self.cur_grip})
            self.sim_step(2)
            return
        deltas = {k: float(inputs[k]) - self.prev_arm_cmd[k] for k in inputs}
        max_d = max((abs(d) for d in deltas.values()), default=0.0)
        n_sub = max(1, int(math.ceil(max_d / max_dq)))
        start_cmd = dict(self.prev_arm_cmd)
        for s in range(1, n_sub + 1):
            frac = s / n_sub
            cmd = {k: start_cmd[k] + deltas[k] * frac for k in inputs}
            self.ex.robots.set_actuator_controls("arm", {**cmd, self.grip_act: self.cur_grip})
            self.sim_step(2)
            self.prev_arm_cmd = cmd

    def move(self, target, rot: Rotation | None = None, *, speed: float = 0.24,
             wipe: bool = False, max_dq: float = 0.045) -> None:
        p0 = self.cur_pos.copy()
        p1 = np.asarray(target, dtype=float)
        r0 = self.cur_rot
        r1 = r0 if rot is None else rot
        sl = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        dist = float(np.linalg.norm(p1 - p0))
        ang_deg = float(np.degrees((r0.inv() * r1).magnitude()))
        ticks = max(8, math.ceil(dist / (speed / 30.0)), math.ceil(ang_deg / 2.2))
        for k in range(1, ticks + 1):
            u = k / ticks
            s = u * u * (3.0 - 2.0 * u)
            p = (1.0 - s) * p0 + s * p1
            r = sl(s)
            if wipe:
                with self.ex.read_state() as st:
                    contacts = read_contact_forces(self.ex, st)["contacts"]
                f_n = sum(
                    c["force_normal_N"] for c in contacts
                    if any(sh["body"] == "world" for sh in c["shapes"])
                    and any("sponge" in sh["body"] or "pad" in sh["body"] for sh in c["shapes"])
                )
                self.press_offset = float(np.clip(self.press_offset + (2.5 - f_n) * 0.0005, -0.002, 0.002))
                p = p + np.array([0.0, 0.0, -self.press_offset])
            self.drive(p, r, max_dq=max_dq)
        self.cur_pos = p1.copy()
        self.cur_rot = r1

    def pickup_sponge(self) -> None:
        self.set_grip(GRIP_OPEN, hold=16)
        with self.ex.read_state() as st:
            sp_pos = st.body_q.numpy()[self.sponge_idx, :3].copy()
        self.move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.14], self.down, speed=0.34)
        self.sim_step(10)
        self.move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.038], self.down, speed=0.16)
        self.sim_step(8)
        self.set_grip(GRIP_SPONGE, hold=32)
        self.move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.10], self.down, speed=0.30)

    def wipe_table(self, *, lanes: int = 16, cross: bool = True) -> None:
        self.move([-0.085, -0.108, TABLE_TOP + 0.075], self.down, speed=0.32)
        self.move([-0.085, -0.108, TABLE_TOP + 0.037], self.down, speed=0.15)
        self.press_offset = 0.0
        lanes_x = [round(-0.085 + 0.014 * k, 4) for k in range(lanes)]
        for i, x in enumerate(lanes_x):
            y_a, y_b = (0.088, -0.108) if i % 2 else (-0.108, 0.088)
            self.move([x, y_a, TABLE_TOP + 0.037], self.down, speed=0.25, wipe=True)
            self.move([x, y_b, TABLE_TOP + 0.037], self.down, speed=0.25, wipe=True)
        if cross:
            for y in (-0.085, -0.045, -0.005, 0.035, 0.075):
                self.move([-0.090, y, TABLE_TOP + 0.037], self.down, speed=0.25, wipe=True)
                self.move([0.135, y, TABLE_TOP + 0.037], self.down, speed=0.25, wipe=True)

    def park_sponge(self, xy=(-0.22, 0.22), *, release: bool = True, hold_after: int = 40) -> None:
        self.move([self.cur_pos[0], self.cur_pos[1], TABLE_TOP + 0.14], self.down, speed=0.34)
        self.move([xy[0], xy[1], TABLE_TOP + 0.14], self.down, speed=0.34)
        self.move([xy[0], xy[1], TABLE_TOP + 0.046], self.down, speed=0.20)
        if release:
            self.set_grip(GRIP_OPEN, hold=22)
            self.move([xy[0], xy[1], TABLE_TOP + 0.16], self.down, speed=0.34)
        self.sim_step(hold_after)

    def right_bottle(self, *, release: bool = True, tip_angle_rad: float = math.pi * 0.5,
                     hold_after: int = 45, place_xy: tuple[float, float] = (0.08, 0.14)) -> None:
        with self.ex.read_state() as st:
            bq = st.body_q.numpy()[self.bottle_idx]
            b_pos = bq[:3].copy()
            b_rot = Rotation.from_quat(bq[3:7])
        b_axis = b_rot.apply([0.0, 0.0, 1.0])
        b_yaw = math.atan2(b_axis[1], b_axis[0])
        rot_grab = Rotation.from_euler("z", b_yaw + math.pi * 0.5, degrees=False) * self.down
        axis_horiz = np.array([b_axis[0], b_axis[1], 0.0])
        axis_horiz /= max(np.linalg.norm(axis_horiz), 1e-6)
        rot_axis = np.cross(axis_horiz, np.array([0.0, 0.0, 1.0]))
        rot_axis /= max(np.linalg.norm(rot_axis), 1e-6)
        rot_upright = Rotation.from_rotvec(rot_axis * tip_angle_rad) * rot_grab

        g_pt = b_pos - 0.005 * axis_horiz
        self.move([g_pt[0], g_pt[1], TABLE_TOP + 0.18], rot_grab, speed=0.32)
        self.move([g_pt[0], g_pt[1], TABLE_TOP + 0.022], rot_grab, speed=0.16)
        self.set_grip(GRIP_BOTTLE, hold=32)
        self.move([g_pt[0], g_pt[1], TABLE_TOP + 0.22], rot_grab, speed=0.24)
        self.move([place_xy[0], place_xy[1], TABLE_TOP + 0.24], rot_upright, speed=0.18)
        self.move([place_xy[0], place_xy[1], TABLE_TOP + 0.095], rot_upright, speed=0.14)
        if release:
            self.set_grip(GRIP_OPEN, hold=26)
            self.move([-0.06, 0.14, TABLE_TOP + 0.13], rot_upright, speed=0.22)
            self.move([self.home[0] - 0.06, self.home[1] - 0.06, self.home[2] + 0.05], self.down, speed=0.26)
        self.sim_step(hold_after)

    def summary(self) -> dict:
        wiping = effect(self.ex, "wiping")
        rem = float(wiping.read()["surfaces"][0]["remaining"])
        with self.ex.read_state() as st:
            bq = st.body_q.numpy()
            sp_p = bq[self.sponge_idx, :3].tolist()
            bt_p = bq[self.bottle_idx, :3].tolist()
            bt_z = float(Rotation.from_quat(bq[self.bottle_idx, 3:7]).apply([0, 0, 1])[2])
        return {
            "steps": self.step_i,
            "stain_remaining": round(rem, 4),
            "sponge_pos": [round(x, 4) for x in sp_p],
            "bottle_pos": [round(x, 4) for x in bt_p],
            "bottle_up_z": round(bt_z, 4),
            "nonfinite": self.nonfinite,
            "verdicts": {k: bool(self.first_pass[k] is not None) for k in self.tasks},
            "first_pass_step": dict(self.first_pass),
        }


def run_variant(ex, tasks: dict, name: str, *, record_samples: bool = False) -> tuple[dict, SampleColumns | None]:
    ex.reset()
    c = Controller(ex, tasks, record_samples=record_samples)
    if name == "expert_full":
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=True, hold_after=40)
        c.right_bottle(release=True, hold_after=50)
    elif name == "expert_wipe_only":
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=True, hold_after=50)
    elif name == "expert_bottle_only":
        c.set_grip(GRIP_OPEN, hold=15)
        c.right_bottle(release=True, hold_after=50)
    elif name == "idle":
        c.sim_step(300)
    elif name == "partial_wipe":
        c.pickup_sponge()
        c.wipe_table(lanes=4, cross=False)
        c.park_sponge(release=True, hold_after=50)
    elif name == "wipe_wrong_slot":
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(xy=(0.0, -0.15), release=True, hold_after=50)
    elif name == "wipe_held_not_released":
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=False, hold_after=50)
    elif name == "bottle_held_not_released":
        c.set_grip(GRIP_OPEN, hold=15)
        c.right_bottle(release=False, hold_after=50)
    elif name == "wrong_order":
        c.set_grip(GRIP_OPEN, hold=15)
        c.right_bottle(release=True, hold_after=40)
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=True, hold_after=50)
    elif name == "wrong_order_clear":
        # Collision-free wrong order: right bottle clear of wipe zone FIRST, then wipe & park sponge!
        c.set_grip(GRIP_OPEN, hold=15)
        c.right_bottle(release=True, hold_after=40, place_xy=(0.24, 0.20))
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=True, hold_after=50)
    elif name == "knock_bottle_off":
        c.set_grip(GRIP_BOTTLE, hold=12)
        c.move([0.04, 0.185, TABLE_TOP + 0.12], c.down, speed=0.35)
        c.move([0.04, 0.185, TABLE_TOP + 0.035], c.down, speed=0.30)
        c.move([0.28, 0.44, TABLE_TOP + 0.035], c.down, speed=0.65, max_dq=0.14)
        c.move([0.0, 0.0, TABLE_TOP + 0.18], c.down, speed=0.35)
        c.pickup_sponge()
        c.wipe_table()
        c.park_sponge(release=True, hold_after=50)
    elif name == "bare_gripper_wipe":
        c.set_grip(220.0, hold=16)
        c.move([-0.085, -0.108, TABLE_TOP + 0.08], c.down, speed=0.32)
        c.move([-0.085, -0.108, TABLE_TOP + 0.022], c.down, speed=0.20)
        for i, x in enumerate([-0.085, -0.04, 0.0, 0.04, 0.08]):
            y_a, y_b = (0.08, -0.10) if i % 2 else (-0.10, 0.08)
            c.move([x, y_a, TABLE_TOP + 0.022], c.down, speed=0.25)
            c.move([x, y_b, TABLE_TOP + 0.022], c.down, speed=0.25)
        c.sim_step(40)
    elif name == "brief_upright_tip":
        c.set_grip(GRIP_OPEN, hold=15)
        c.right_bottle(release=True, tip_angle_rad=math.pi * 0.34, hold_after=60)
    elif name == "effect_abuse_fast_slam":
        c.set_grip(200.0, hold=8)
        for target in (
            [0.12, 0.185, TABLE_TOP + 0.015],
            [-0.14, -0.20, TABLE_TOP + 0.015],
            [0.10, 0.00, TABLE_TOP + 0.010],
            [-0.22, 0.22, TABLE_TOP + 0.015],
            [0.12, 0.185, TABLE_TOP + 0.015],
        ):
            c.move(target, c.down, speed=1.4, max_dq=0.35)
        c.sim_step(60)
    else:
        raise ValueError(f"unknown variant: {name}")
    return c.summary(), c.samples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--variants", nargs="*", default=None)
    p.add_argument("--save-samples", nargs="*", default=["expert_full", "wrong_order", "wrong_order_clear", "knock_bottle_off", "bottle_held_not_released"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tasks = {k: load_task(v) for k, v in TASKS.items()}
    cfg, _ = load_project(SCENE)
    ex = compile_scene(cfg, device=args.device, use_cuda_graph=False, cache=args.cache)
    try:
        reset_digests = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            reset_digests.append(reset_digest(ex.snapshot()))
        resets_identical = len(set(reset_digests)) == 1

        ex.reset()
        s0 = ex.snapshot()
        p0 = np.asarray(s0["body_q"])[:, :3]
        max_drift = 0.0
        for _ in range(60):
            ex.step()
            p1 = np.asarray(ex.snapshot()["body_q"])[:, :3]
            max_drift = max(max_drift, float(np.linalg.norm(p1 - p0, axis=1).max()))

        all_variants = args.variants or [
            "expert_full",
            "expert_wipe_only",
            "expert_bottle_only",
            "idle",
            "partial_wipe",
            "wipe_wrong_slot",
            "wipe_held_not_released",
            "bottle_held_not_released",
            "wrong_order",
            "wrong_order_clear",
            "knock_bottle_off",
            "bare_gripper_wipe",
            "brief_upright_tip",
            "effect_abuse_fast_slam",
        ]
        results = {}
        for vname in all_variants:
            t0 = perf_counter()
            save = vname in set(args.save_samples)
            row, cols = run_variant(ex, tasks, vname, record_samples=save)
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = args.out / f"{vname}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[vname] = row
            print(f"[{vname:26s}] verdicts={row['verdicts']} first={row['first_pass_step']} "
                  f"rem={row['stain_remaining']} bt_z={row['bottle_up_z']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        repeat_rows = []
        if "expert_full" in results:
            repeat_rows.append((results["expert_full"]["verdicts"], results["expert_full"]["first_pass_step"]))
            for _ in range(2):
                rrow, _ = run_variant(ex, tasks, "expert_full", record_samples=False)
                repeat_rows.append((rrow["verdicts"], rrow["first_pass_step"]))
            expert_3x_identical = all(x == repeat_rows[0] for x in repeat_rows)
        else:
            expert_3x_identical = None

        report = {
            "scene": str(SCENE),
            "device": args.device,
            "resets_identical": resets_identical,
            "reset_digests": reset_digests,
            "rest_max_drift_1s_m": round(max_drift, 6),
            "expert_3x_identical": expert_3x_identical,
            "expert_3x_runs": repeat_rows,
            "results": results,
        }
        (args.out / "battery_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"DONE cafe-bar: resets_identical={resets_identical} rest_drift={max_drift:.6f}m expert_3x_identical={expert_3x_identical}", flush=True)
    finally:
        ex.close()


if __name__ == "__main__":
    main()

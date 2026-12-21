"""Declarative task, reset/repeat stability and abuse battery for pen-letter (act 1: write, return the pen, keep the mug upright)."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from ars.app.evaluation.recorded_trial import reset_digest
from ars.base.contracts.physics.effects import effect
from ars.base.contracts.world_frame import rotation_matrix
from ars.base.tasks.definition import load_task
from ars.base.tasks.goals import GoalEvaluator, finite
from ars.world.physics.probes.contact_forces import contact_pairs
from ars.world.scene.compiler import compile_scene
import run as PLR
import scene as PLS


VARIANTS = ["expert", "idle", "missing_r_stem", "write_only_no_return", "pen_held_in_holder", "knock_cup_early", "fast_slam"]


def write_task():
    spath = HERE / "scene.json"
    sha = hashlib.sha256(spath.read_bytes()).hexdigest()
    goals = PLS.pen_letter_goals()
    # General declarative Goal:
    # 1. Always keep the water mug upright (not knocked over / spilled).
    # 2. Sequence: first write "ARS" on the sheet (every stroke covered, little ink beside the letters),
    #    then return the pen upright in the desk holder AND released (contact_force == 0) for 0.5 s.
    cup_upright = {
        "kind": "object_link_axis",
        "subject": "water_cup/part0",
        "frame": "world",
        "index": 2,
        "axis": 2,
        "lower": 0.94,
        "upper": 1.0,
    }
    pen_released = {
        "kind": "contact_force",
        "subject": "right_arm",
        "targets": ["pen"],
        "lower": 0.0,
        "upper": 0.0,
    }
    goal = {
        "kind": "all",
        "of": [
            {"kind": "always", "of": [cup_upright]},
            {
                "kind": "sequence",
                "of": [
                    goals["write"],
                    {
                        "kind": "hold_for",
                        "seconds": 0.5,
                        "of": [
                            {
                                "kind": "all",
                                "of": [goals["write"], goals["pen_in_holder"], pen_released],
                            }
                        ],
                    },
                ],
            },
        ],
    }
    tpath = HERE / "task_write_return.json"
    tpath.write_text(
        json.dumps(
            {
                "schema": "ars.task.v1",
                "name": "pen_letter_write_and_return",
                "scene": "scene.json",
                "scene_sha256": sha,
                "goal": goal,
                "max_steps": 4200,
                "seed": 0,
                "terminate_on_success": True,
                "instructions": [
                    "Pick up the fountain pen from the holder, write 'ARS' on the paper sheet without knocking over the water mug, then return the pen upright into the holder and release it for 0.5 s."
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return tpath


def run_variant(exe, task, ik, jmaps, arm_acts, variant: str, *, video_path: Path | None = None):
    exe.reset()
    ev = GoalEvaluator(task.goal)
    labels = list(exe.model.body_label)
    from ars.base.contracts.scene.rules import resolve
    pen_bi = int(resolve(labels, "pen/pen"))
    cup_bi = int(resolve(labels, "water_cup/part0"))
    rh_bi = int(resolve(labels, "right_arm/hand"))
    j_labels = list(exe.model.joint_label)
    j_qstart = exe.model.joint_q_start.numpy()
    arm_jidx = {}
    for arm in ("left_arm", "right_arm"):
        act_to_j = {v: k for k, v in jmaps[arm].items()}
        arm_jidx[arm] = {a: int(j_qstart[resolve(j_labels, f"{arm}/{j}")]) for a, j in act_to_j.items()}

    # Key waypoints matching pen-letter/run.py
    TOP = PLS.TOP
    L_PARK = ik["left_arm"]("l_park", [-0.28, -0.06, TOP + 0.18], PLR.H_down(0.0))
    R_PARK = ik["right_arm"]("r_park", [0.28, -0.06, TOP + 0.18], PLR.H_down(180.0))
    jq0 = exe.state_0.joint_q.numpy()
    cur_l = {a: float(jq0[arm_jidx["left_arm"][a]]) for a in arm_acts["left_arm"]}
    cur_r = {a: float(jq0[arm_jidx["right_arm"][a]]) for a in arm_acts["right_arm"]}
    gl_cur = 150.0
    gr_cur = 150.0
    OPEN_PEN = PLR.OPEN_PEN

    L_HOLD_PRE, L_HOLD = PLR.left_hold_poses(ik["left_arm"], L_PARK)
    cx_cup, cy_cup = PLS.PEN_CUP_POS[0], PLS.PEN_CUP_POS[1]
    R_PEN_PRE = ik["right_arm"]("r_pen_pre", [cx_cup, cy_cup, TOP + 0.16], PLR.H_down(180.0), previous=R_PARK)
    R_PEN_GRASP = ik["right_arm"]("r_pen_grasp", [cx_cup, cy_cup, PLS.DESK_TOP + 0.132], PLR.H_down(180.0), previous=R_PEN_PRE)
    R_PEN_LIFT = ik["right_arm"]("r_pen_lift", [cx_cup, cy_cup, TOP + 0.16], PLR.H_down(180.0), previous=R_PEN_GRASP)

    st = dict(step=0, nonfinite=False, first_success=None, done=False, last_snap=None)
    renderer, frames, view_cfg = None, [], None
    if video_path is not None:
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        os.environ["ARS_RENDER_APPEARANCE"] = str(HERE / "appearance.json")
        nyx_tmp = Path(os.environ["TMPDIR"]) / f"nyx-pen-letter-{variant}"
        nyx_tmp.mkdir(parents=True, exist_ok=True)
        renderer = RENDERERS["nyx_fast"].create(exe, nyx_tmp)
        W, H = 640, 480
        view_cfg = dict(
            width=W, height=H,
            intrinsics=dict(fx=1.35 * H, fy=1.35 * H, cx=(W - 1) / 2, cy=(H - 1) / 2),
            world_from_optical=look_at_matrix((0.26, -0.62, TOP + 0.56), (0.04, 0.02, TOP + 0.05)).tolist(),
            options=dict(spp=16, denoise=True),
        )

    uipc = effect(exe, "cloth_uipc")

    def pen_tip_state():
        return PLR.read_pen_tip(exe, pen_bi, rh_bi)[:5]

    def step_once(ql, gl, qr, gr):
        nonlocal cur_l, cur_r, gl_cur, gr_cur
        if st["done"] or st["step"] >= task.max_steps:
            return
        cmd_l = {a: float(ql[a]) for a in arm_acts["left_arm"]}
        cmd_l["actuator8"] = float(gl)
        cmd_r = {a: float(qr[a]) for a in arm_acts["right_arm"]}
        cmd_r["actuator8"] = float(gr)
        exe.robots.set_actuator_controls("left_arm", cmd_l)
        exe.robots.set_actuator_controls("right_arm", cmd_r)
        exe.step()
        st["step"] += 1
        cur_l, cur_r, gl_cur, gr_cur = dict(ql), dict(qr), float(gl), float(gr)
        snap = dict(exe.snapshot(), contact_pairs=contact_pairs(exe))
        st["last_snap"] = snap
        if not finite(snap):
            st["nonfinite"] = True
            st["done"] = True
            return
        v = ev(snap)
        if v.success and st["first_success"] is None:
            st["first_success"] = st["step"]
            if task.terminate_on_success:
                st["done"] = True
        if renderer is not None and (st["step"] % 24 == 0 or st["step"] == 1 or st["done"]):
            with exe.read_state() as s:
                img = renderer.capture(s, view_cfg)[0]["color"]
            arr = np.asarray(img.cpu() if hasattr(img, "cpu") else img)[..., :3]
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
            frames.append(arr.copy())

    def move(ql_t=None, gl_t=None, qr_t=None, gr_t=None, steps=36, settle_tol: float | None = None, max_extra: int = 120):
        ql0, gl0, qr0, gr0 = dict(cur_l), gl_cur, dict(cur_r), gr_cur
        ql1 = dict(ql_t) if ql_t is not None else ql0
        gl1 = gl0 if gl_t is None else float(gl_t)
        qr1 = dict(qr_t) if qr_t is not None else qr0
        gr1 = gr0 if gr_t is None else float(gr_t)
        for k in range(1, steps + 1):
            if st["done"] or st["step"] >= task.max_steps:
                return
            a = 0.5 * (1.0 - math.cos(math.pi * k / max(1, steps)))
            ql = {act: ql0[act] + (ql1[act] - ql0[act]) * a for act in arm_acts["left_arm"]}
            qr = {act: qr0[act] + (qr1[act] - qr0[act]) * a for act in arm_acts["right_arm"]}
            step_once(ql, gl1, qr, gr1)
        if settle_tol is not None:
            for _ in range(max_extra):
                if st["done"] or st["step"] >= task.max_steps:
                    return
                jq = exe.state_0.joint_q.numpy()
                el = max(abs(float(jq[arm_jidx["left_arm"][act]]) - ql1[act]) for act in arm_acts["left_arm"])
                er = max(abs(float(jq[arm_jidx["right_arm"][act]]) - qr1[act]) for act in arm_acts["right_arm"])
                if max(el, er) < settle_tol:
                    break
                step_once(ql1, gl1, qr1, gr1)

    def do_write(skip=()):
        # Pull both arms clear of default spawn pose before descending onto the pen cup.
        move(ql_t=L_PARK, gl_t=150.0, qr_t=R_PEN_PRE, gr_t=OPEN_PEN, steps=75, settle_tol=0.025)
        move(ql_t=L_HOLD_PRE, gl_t=0.0, qr_t=R_PEN_GRASP, gr_t=OPEN_PEN, steps=65, settle_tol=0.008)
        move(ql_t=L_HOLD, gl_t=0.0, gr_t=0.0, steps=135)
        move(qr_t=R_PEN_LIFT, gr_t=0.0, steps=65, settle_tol=0.020)
        bq = exe.state_0.body_q.numpy()
        R_write = PLR._align_hand_upright(np.asarray(rotation_matrix(bq[pen_bi, 3:7])), np.asarray(rotation_matrix(bq[rh_bi, 3:7])))
        strokes = [st_ for st_ in PLR.smooth_ars_strokes(PLS.WRITE_BOX, ds_m=0.0035) if st_[0] not in skip]
        ctl = PLR.writing_controls(exe, uipc, solve_right=ik["right_arm"], move=move, right_q=lambda: cur_r,
                                   pen_bi=pen_bi, hand_bi=rh_bi)
        PLR.write_strokes(ctl, strokes, R_write)

    def do_return_pen(release=True):
        bq_ret = exe.state_0.body_q.numpy()
        R_pen_ret = np.asarray(rotation_matrix(bq_ret[pen_bi, 3:7]))
        R_hand_ret = np.asarray(rotation_matrix(bq_ret[rh_bi, 3:7]))
        R_drop_orient = PLR._align_hand_upright(R_pen_ret, R_hand_ret)
        z_hi_drop = TOP + 0.175
        R_DROP_HI = ik["right_arm"]("r_drop_hi", [cx_cup, cy_cup, z_hi_drop], R_drop_orient, previous=cur_r)
        move(ql_t=L_HOLD_PRE, qr_t=R_DROP_HI, gr_t=0.0, steps=48)
        move(ql_t=L_PARK, gl_t=150.0, steps=30)
        move(steps=12)
        p_pos2, tip_w2, dz_ret2, _, tilt_ret2 = pen_tip_state()
        bq_ret2 = exe.state_0.body_q.numpy()
        R_pen_ret2 = np.asarray(rotation_matrix(bq_ret2[pen_bi, 3:7]))
        R_hand_ret2 = np.asarray(rotation_matrix(bq_ret2[rh_bi, 3:7]))
        R_drop_orient2 = PLR._align_hand_upright(R_pen_ret2, R_hand_ret2) if tilt_ret2 > 1.0 else R_drop_orient
        tcp_w2 = bq_ret2[rh_bi, :3] + R_hand_ret2 @ np.array([0.0, 0.0, 0.1034])
        dxy_mid = 0.5 * (tip_w2[:2] + p_pos2[:2]) - tcp_w2[:2]
        drop_x2, drop_y2 = cx_cup - float(dxy_mid[0]), cy_cup - float(dxy_mid[1])
        z_entry = PLS.PEN_CUP_FLOOR_Z + dz_ret2 + 0.064
        z_seat = PLS.PEN_CUP_FLOOR_Z + dz_ret2 + 0.004
        R_DROP_CTR = ik["right_arm"]("r_drop_ctr", [drop_x2, drop_y2, z_hi_drop], R_drop_orient2, previous=cur_r)
        R_DROP_ENT = ik["right_arm"]("r_drop_ent", [drop_x2, drop_y2, z_entry], R_drop_orient2, previous=R_DROP_CTR)
        R_DROP_SEAT = ik["right_arm"]("r_drop_seat", [drop_x2, drop_y2, z_seat], R_drop_orient2, previous=R_DROP_ENT)
        R_DROP_OUT = ik["right_arm"]("r_drop_out", [drop_x2, drop_y2, z_hi_drop], R_drop_orient2, previous=R_DROP_SEAT)
        move(qr_t=R_DROP_CTR, gr_t=0.0, steps=22)
        move(qr_t=R_DROP_ENT, gr_t=0.0, steps=34)
        move(qr_t=R_DROP_SEAT, gr_t=0.0, steps=42)
        move(steps=16)
        if release:
            move(gr_t=OPEN_PEN, steps=28)
            move(gr_t=165.0, steps=26)
            move(steps=24)
            move(qr_t=R_DROP_OUT, gr_t=165.0, steps=38)
            move(qr_t=R_PARK, gr_t=150.0, steps=34)
            move(steps=90)
        else:
            # Keep jaws clamped on pen inside holder (must FAIL contact_force == 0!)
            move(steps=120)

    try:
        if variant == "idle":
            move(steps=240)
        elif variant == "expert":
            do_write()
            do_return_pen(release=True)
        elif variant == "missing_r_stem":
            # An R without its left stem reads as a Greek gamma: the word is incomplete and must FAIL
            do_write(skip=("R_stem",))
            do_return_pen(release=True)
        elif variant == "write_only_no_return":
            do_write()
            move(steps=120)
        elif variant == "pen_held_in_holder":
            do_write()
            do_return_pen(release=False)
        elif variant == "knock_cup_early":
            # Knock water mug over BEFORE writing (breaches always(cup_upright)!)
            move(ql_t=L_PARK, gl_t=150.0, qr_t=R_PARK, gr_t=0.0, steps=60, settle_tol=0.03)
            mx, my = PLS.MUG_POS[0], PLS.MUG_POS[1]
            q_mug_pre = ik["right_arm"]("mug_pre", [mx + 0.11, my, TOP + 0.06], PLR.H_down(180.0), previous=cur_r)
            q_mug_hit = ik["right_arm"]("mug_hit", [mx - 0.09, my, TOP + 0.055], PLR.H_down(180.0), previous=q_mug_pre)
            move(qr_t=q_mug_pre, gr_t=0.0, steps=45, settle_tol=0.025)
            move(qr_t=q_mug_hit, gr_t=0.0, steps=25)
            move(qr_t=R_PARK, gr_t=150.0, steps=40)
            move(steps=80)
        elif variant == "fast_slam":
            # Effect abuse: slam right arm rapidly into paper/desk & mug
            q_slam = ik["right_arm"]("slam", [0.0, 0.0, TOP + 0.02], PLR.H_down(180.0), previous=cur_r)
            move(qr_t=q_slam, gr_t=0.0, steps=12)
            move(qr_t=R_PARK, gr_t=150.0, steps=15)
            move(steps=60)
        else:
            raise ValueError(variant)
    except Exception as err:
        return dict(variant=variant, error=f"{type(err).__name__}: {err}", success=False, nonfinite=st["nonfinite"])
    finally:
        if renderer is not None:
            renderer.close()
        if video_path is not None and frames:
            import av
            video_path.parent.mkdir(parents=True, exist_ok=True)
            container = av.open(str(video_path), mode="w")
            stream = container.add_stream("h264", rate=20)
            stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
            for fr in frames:
                container.mux(stream.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")))
            container.mux(stream.encode())
            container.close()

    snap = st["last_snap"] or {}
    canvas = snap.get("surface_canvas", {}).get("letter_canvas", {})
    bq = exe.state_0.body_q.numpy()
    R_cup = np.asarray(rotation_matrix(bq[cup_bi, 3:7]))
    cup_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R_cup[2, 2])))))
    return dict(
        variant=variant,
        success=st["first_success"] is not None,
        first_success_step=st["first_success"],
        steps_run=st["step"],
        nonfinite=st["nonfinite"],
        target_recall=round(float(canvas.get("target_recall", 0.0)), 4),
        target_precision=round(float(canvas.get("target_precision", 0.0)), 4),
        total_ink=round(float(canvas.get("total_ink", 0.0)), 6),
        cup_tilt_deg=round(cup_tilt, 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--repeats", type=int, default=3, help="Expert repeats for the stability check")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tpath = write_task()
    task = load_task(tpath)
    print(f"EXPORTED & LOADED pen-letter: {tpath}", flush=True)
    if args.export_only:
        return
    cache = Path(os.environ["ARS_CACHE_ROOT"])
    ik_dir = Path(os.environ["TMPDIR"]) / "pen-letter-ik"
    ik_dir.mkdir(parents=True, exist_ok=True)
    ik, _jmap, _seed = PLR._make_dual_ik(ik_dir, cache)
    arm_acts = {name: [f"actuator{i}" for i in range(1, 8)] for name in ("left_arm", "right_arm")}

    exe = compile_scene(task.scene, device=args.device, use_cuda_graph=False, cache=cache)
    try:
        resets = []
        for _ in range(3):
            exe.step(1)
            exe.reset()
            resets.append(reset_digest(exe.snapshot()))
        repeats = [run_variant(exe, task, ik, _jmap, arm_acts, "expert") for _ in range(args.repeats)]
        vset = {"expert", "missing_r_stem", "pen_held_in_holder", "knock_cup_early"}
        rows = {}
        for v in args.variants:
            vpath = (args.out / f"pen_letter_{v}.mp4") if (args.render and v in vset) else None
            rows[v] = run_variant(exe, task, ik, _jmap, arm_acts, v, video_path=vpath)
            r = rows[v]
            print(
                f"[pen-letter] {v}: success={r.get('success')} step={r.get('first_success_step')} "
                f"recall={r.get('target_recall')} precision={r.get('target_precision')} cup_tilt={r.get('cup_tilt_deg')} nf={r.get('nonfinite')} err={r.get('error')}",
                flush=True,
            )
        summary = {
            task.name: dict(
                resets_identical=len(set(resets)) == 1,
                reset_digests=resets,
                expert_repeats_identical=len({(r.get("success"), r.get("first_success_step")) for r in repeats}) <= 1,
                expert_repeats=repeats,
                battery=rows,
            )
        }
    finally:
        exe.close()
        _seed.close()

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()

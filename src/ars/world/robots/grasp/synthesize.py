"""Dexterous grasp synthesis for any MJCF hand and any scene object."""
from __future__ import annotations

import math
import time
from typing import Any

import mujoco
import numpy as np

from ars.world.robots.grasp.cache import (
    cache_get,
    cache_put,
    compute_cache_key,
    materialize_cached_candidates,
)
from ars.world.robots.grasp.geometry import ObjectGeometry
from ars.world.robots.grasp.hand import FingerSpec, HandSpec
from ars.world.robots.grasp.hand_probe import introspect_hand
from ars.world.robots.grasp.kinematics import (
    HandObjectProbe,
    check_arm_reachability,
    palm_world_to_site_pose_xyzw,
    solve_multi_fingertip_ik,
)
from ars.world.robots.grasp.metrics import ferrari_canny_epsilon, gravity_wrench_margin
from ars.world.robots.grasp.seeds import (
    GraspConstraints,
    _assign_finger_contacts,
    _generate_wrist_seeds,
    _pinch_seeds,
    _hand_fingerprint,
    _pose_world_to_object_local,
)
from ars.world.robots.grasp.verify import SimCheckConfig, VerificationWorld, verify_candidates_parallel

def _finger_squeeze_depth_m(model: mujoco.MjModel, finger: FingerSpec, max_force_n: float | None = None) -> float:
    """Compute stiffness-scaled inward squeeze offset (m) along -normal for a finger."""
    kps = [float(model.actuator_gainprm[a, 0]) for a in finger.actuator_ids if a < model.nu and model.actuator_gainprm[a, 0] > 1e-3]
    mean_kp = float(np.median(kps)) if kps else 3.0
    scale = min(float(max_force_n) / 10.0, 1.5) if max_force_n is not None else 1.0
    # Soft servos (kp~1, e.g. Allegro) need ~26-30 mm inward IK virtual penetration for firm squeeze;
    # stiff servos (kp>=3) need ~12-16 mm so fingertips compress along -normal without sliding off rims.
    return float(np.clip((0.009 + 0.019 / max(mean_kp, 0.7)) * scale, 0.011, 0.034))


def _pinch_squeeze_depth_m(model: mujoco.MjModel, finger: FingerSpec, obj: ObjectGeometry, max_force_n: float) -> float:
    """Pad target depth past the face (m) for a pinch: the servo error that presses with a normal force holding the
    object's weight by friction with a 3x margin (at least 1 N, at most half the finger force cap), using the
    finger's tip stiffness ~ servo kp / reach^2."""
    kps = [float(model.actuator_gainprm[a, 0]) for a in finger.actuator_ids if a < model.nu and model.actuator_gainprm[a, 0] > 1e-3]
    kp = float(np.median(kps)) if kps else 3.0
    k_tip = kp / max(finger.workspace_radius_m, 0.03) ** 2
    force = float(np.clip(3.0 * obj.mass_kg * 9.81 / max(obj.friction, 0.2), 1.0, 0.5 * max_force_n))
    return float(np.clip(force / k_tip, 0.003, 0.015))


def _make_squeeze_ctrl(
    model: mujoco.MjModel,
    hand: HandSpec,
    selected_fingers: tuple[FingerSpec, ...],
    contact_ctrl: dict[int, float],
    squeeze_ik_ctrl: dict[int, float],
    pregrasp_ctrl: dict[int, float],
    *,
    max_force_n: float | None = None,
) -> dict[int, float]:
    """Build final closing actuator targets from inward-normal IK squeeze.

    For multi-DoF fingers, trusts the coordinated inward-normal IK solution (with mild
    stiffness-aware boost when servo kp is very low) so fingertips move directly along -normal
    rather than curling upward off thin rims. For 1-DoF underactuated/tendon fingers, adds a
    small closing bias toward closed_ctrl so PD servos always apply firm inward force.
    """
    act_by_id = {a.id: a for a in hand.actuators}
    out = dict(pregrasp_ctrl)
    for f in selected_fingers:
        is_underactuated = len(f.actuator_ids) <= 1
        for aid in f.actuator_ids:
            sp = act_by_id[aid]
            u_c = float(contact_ctrl.get(aid, hand.cage_ctrl[aid]))
            u_s = float(squeeze_ik_ctrl.get(aid, u_c))
            u_cl = float(hand.closed_ctrl.get(aid, u_c))
            u_op = float(hand.open_ctrl.get(aid, u_c))
            close_span = abs(u_cl - u_op)
            u_final = u_s
            if close_span > 1e-3:
                close_sign = 1.0 if u_cl > u_op else -1.0
                kp = float(model.actuator_gainprm[aid, 0]) if aid < model.nu else 3.0
                if is_underactuated:
                    min_du = 0.22 * close_span
                elif kp > 1e-3 and kp < 1.8 and not sp.is_spatial_tendon:
                    # Very soft PD servo (e.g. kp=1): ensure sufficient joint over-travel in closing dir.
                    min_du = float(np.clip(0.35 / kp, 0.12 * close_span, 0.42 * close_span))
                else:
                    min_du = 0.05 * close_span
                min_push = u_c + close_sign * min_du
                if close_sign > 0:
                    u_final = max(u_s, min_push)
                else:
                    u_final = min(u_s, min_push)
            out[aid] = float(np.clip(u_final, sp.ctrl_low, sp.ctrl_high))
    return out


def synthesize_grasps(
    hand_model: mujoco.MjModel,
    semantics: dict[str, Any],
    obj: ObjectGeometry,
    *,
    hand_model_xml: str = "",
    hand: str | None = None,
    constraints: GraspConstraints | dict[str, Any] | None = None,
    execution: Any | None = None,
    robot_instance: str | None = None,
    mount_pose_world: list[float] | None = None,
    sim_workers: int = 4,
) -> dict[str, Any]:
    """Synthesize and rank dexterous grasp candidates for any hand and any object geometry."""
    t_start = time.perf_counter()
    c_spec = constraints if isinstance(constraints, GraspConstraints) else GraspConstraints.from_dict(constraints)
    h_spec = introspect_hand(hand_model, semantics, model_xml=hand_model_xml, hand=hand)
    sel_fingers = h_spec.select_fingers(c_spec.fingers)

    # Check deterministic hash cache keyed by (hand, object geometry, constraints in object frame).
    h_fp = _hand_fingerprint(h_spec, hand_model)
    c_key = compute_cache_key(h_fp, obj.geometry_hash, c_spec.to_cache_dict(obj))
    if c_spec.use_cache:
        cached = cache_get(c_key)
        if cached is not None:
            cands = materialize_cached_candidates(cached, obj.world_pos, obj.world_mat)
            # Refresh base-frame wrist poses & live arm reachability at current scene pose.
            for cand in cands:
                cand["wrist_pose_in_base"] = _to_base_pose(cand["wrist_pose"], execution, robot_instance, mount_pose_world)
                cand["reachability"] = check_arm_reachability(
                    h_spec,
                    cand["wrist_pose"],
                    execution=execution,
                    robot_instance=robot_instance,
                    mount_pose_world=mount_pose_world,
                )
            return {
                "robot": robot_instance,
                "hand_channel": h_spec.channel_name,
                "palm_site": h_spec.palm_site,
                "object": obj.name,
                "fingers_used": [f.name for f in sel_fingers],
                "cache_hit": True,
                "cache_key": c_key,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "candidates": cands[: c_spec.num_candidates],
                "note": "Optional candidate grasps; the agent decides whether and how to use them.",
            }

    # Exact hand-object distance model and working MjData.
    probe = HandObjectProbe(h_spec, obj)
    kin_data = mujoco.MjData(hand_model)
    max_finger_force = float(c_spec.max_force) if c_spec.max_force is not None else 15.0
    seeds = [(*sd, None) for sd in _generate_wrist_seeds(h_spec, obj, c_spec)] + _pinch_seeds(h_spec, sel_fingers, obj, c_spec)

    # Stage 1: Fast contact-only kinematic solve + analytic scoring across all wrist seeds.
    # Pregrasp & squeeze IK are deferred to the diverse top-K shortlist for ~4x speedup.
    analytic_pool: list[dict[str, Any]] = []
    act_by_id = {a.id: a for a in h_spec.actuators}
    jnt_id_to_name = {j: (mujoco.mj_id2name(hand_model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j_{j}") for j in h_spec.hand_joint_ids}
    sup_z_floor = (obj.support_z_world + 0.002) if obj.support_z_world is not None else -1e9
    obj_z_max = float(np.max(obj.points_world[:, 2]))
    tip_z_floor = min(sup_z_floor, 0.5 * ((obj.support_z_world or 0.0) + obj_z_max)) if obj.support_z_world is not None else -1e9

    open_seed = dict(h_spec.open_ctrl)
    cage_seed = dict(h_spec.open_ctrl)
    for f in sel_fingers:
        for aid in f.actuator_ids:
            cage_seed[aid] = h_spec.cage_ctrl[aid]

    # Why seeds were dropped: reported as `reason` when nothing survives (never an empty list without a cause).
    rejects = {"no_finger_contacts": 0, "ik_residual": 0, "palm_penetration": 0}
    best = {"ik_residual_m": math.inf, "palm_penetration_m": math.inf}
    for palm_pos_w, palm_mat_w, tgt_c, tag, pinch_contacts in seeds:
        contacts_map = pinch_contacts or _assign_finger_contacts(h_spec, sel_fingers, obj, palm_pos_w, palm_mat_w, c_spec)
        if contacts_map is None or len(contacts_map) < 2:
            rejects["no_finger_contacts"] += 1
            continue

        contact_targets = {}
        for fn, (pt, nrm) in contacts_map.items():
            p_c = pt + 0.002 * nrm
            if p_c[2] < tip_z_floor and pinch_contacts is None:
                p_c = p_c.copy()
                p_c[2] = tip_z_floor
            contact_targets[fn] = p_c

        ik_contact = solve_multi_fingertip_ik(
            hand_model, h_spec, palm_pos_w, palm_mat_w, contact_targets,
            seed_ctrl=cage_seed, semantics=semantics, max_iters=14, data=kin_data,
        )
        if pinch_contacts is not None:
            ik_contact, contact_targets = _place_pads(
                probe, hand_model, h_spec, palm_pos_w, palm_mat_w, contact_targets, {k: v[1] for k, v in contacts_map.items()},
                sel_fingers, cage_seed, semantics, kin_data, ik_contact,
                points={k: v[0] for k, v in contacts_map.items()} if len(contacts_map) == 2 else None)
        best["ik_residual_m"] = min(best["ik_residual_m"], float(ik_contact.mean_residual_m))
        if ik_contact.mean_residual_m > 0.042:
            rejects["ik_residual"] += 1
            continue

        palm_pen = probe.penetration_m(ik_contact.qpos, palm_pos_w, palm_mat_w, palm_only=True)
        best["palm_penetration_m"] = min(best["palm_penetration_m"], float(palm_pen))
        if palm_pen > 0.018:
            rejects["palm_penetration"] += 1
            continue

        pen_contact = probe.penetration_m(ik_contact.qpos, palm_pos_w, palm_mat_w, palm_only=False)
        # Any part of the hand inside the support surface: there the hand is propped up and the fingertips never
        # reach the object (a pinch places its pads clear of it; a fingertip may still rest on it, hence the slack).
        pen_support = probe.support_penetration_m()

        active_pts = []
        active_nrms = []
        for f in sel_fingers:
            pt, nrm = contacts_map[f.name]
            if ik_contact.residuals_m.get(f.name, 1.0) <= 0.028:
                active_pts.append(pt)
                active_nrms.append(nrm)
        if len(active_pts) < 2:
            active_pts = [contacts_map[f.name][0] for f in sel_fingers]
            active_nrms = [contacts_map[f.name][1] for f in sel_fingers]

        pts_arr = np.stack(active_pts, axis=0)
        nrms_arr = np.stack(active_nrms, axis=0)
        eff_mu = min(0.8, max(0.35, obj.friction))
        is_fc, fc_eps = ferrari_canny_epsilon(
            pts_arr, nrms_arr, obj.com_world, friction=eff_mu, characteristic_radius_m=obj.characteristic_radius_m
        )
        g_margin_n, g_factor = gravity_wrench_margin(
            pts_arr, nrms_arr, obj.com_world, obj.mass_kg, friction=eff_mu, max_finger_force_n=max_finger_force
        )

        analytic_score = (
            (1.0 if is_fc else 0.0)
            + 2.5 * max(0.0, fc_eps)
            + 0.35 * min(g_factor, 8.0)
            - 14.0 * ik_contact.mean_residual_m
            - 10.0 * max(0.0, pen_contact - 0.008)
            - 40.0 * max(0.0, pen_support - 0.002)
            + 0.12 * len(active_pts)
        )

        analytic_pool.append(
            {
                "_palm_pos_w": palm_pos_w,
                "_palm_mat_w": palm_mat_w,
                "_contacts_map": contacts_map,
                "_ik_contact": ik_contact,
                "_pen_contact": pen_contact,
                "_is_fc": is_fc,
                "_fc_eps": fc_eps,
                "_g_margin_n": g_margin_n,
                "_g_factor": g_factor,
                "_analytic_score": analytic_score,
                "_tag": tag,
                "_pen_support": pen_support,
                "_targets": contact_targets,
            }
        )

    # Sort by analytic score and select a diverse top-K shortlist for full pregrasp/squeeze IK + sim check!
    analytic_pool.sort(key=lambda x: x["_analytic_score"], reverse=True)
    sim_budget = min(len(analytic_pool), max(c_spec.num_candidates + 5, 10))
    shortlist_raw = _select_diverse_shortlist(analytic_pool, sim_budget)

    shortlist: list[dict[str, Any]] = []
    for raw in shortlist_raw:
        palm_pos_w = raw["_palm_pos_w"]
        palm_mat_w = raw["_palm_mat_w"]
        contacts_map = raw["_contacts_map"]
        ik_contact = raw["_ik_contact"]
        tag = raw["_tag"]

        pregrasp_targets = {}
        squeeze_targets = {}
        finger_by_name = {f.name: f for f in sel_fingers}
        pinch = raw["_tag"].startswith("pinch_")
        for fn, (pt, nrm) in contacts_map.items():
            if pinch:  # pads placed on the faces: open and squeeze along the face normal from there
                pt = raw["_targets"][fn]
            p_pre = pt + 0.015 * nrm
            if p_pre[2] < tip_z_floor and not pinch:
                p_pre = p_pre.copy()
                p_pre[2] = tip_z_floor
            pregrasp_targets[fn] = p_pre
            d_sq = (_pinch_squeeze_depth_m(hand_model, finger_by_name[fn], obj, max_finger_force) if pinch
                    else _finger_squeeze_depth_m(hand_model, finger_by_name[fn], c_spec.max_force))
            p_sq = pt - d_sq * nrm
            if p_sq[2] < tip_z_floor and not pinch:
                p_sq = p_sq.copy()
                p_sq[2] = tip_z_floor
            squeeze_targets[fn] = p_sq

        ik_pre = solve_multi_fingertip_ik(
            hand_model, h_spec, palm_pos_w, palm_mat_w, pregrasp_targets,
            seed_ctrl=open_seed, semantics=semantics, max_iters=14, data=kin_data,
        )
        ik_sq = solve_multi_fingertip_ik(
            hand_model, h_spec, palm_pos_w, palm_mat_w, squeeze_targets,
            seed_ctrl=ik_contact.ctrl, semantics=semantics, max_iters=14, data=kin_data,
        )
        if pinch:  # the opened pads clear the support too (the closing sweep starts there)
            ik_pre, _ = _place_pads(probe, hand_model, h_spec, palm_pos_w, palm_mat_w, pregrasp_targets, {}, sel_fingers,
                                    open_seed, semantics, kin_data, ik_pre, touch=False, clear_m=0.004)
        if pinch:  # pads pressed along the face normal by the servo error alone (no extra curl, which lifts the pads)
            grasp_ctrl = {**ik_pre.ctrl, **{a: ik_sq.ctrl[a] for f in sel_fingers for a in f.actuator_ids}}
        else:
            grasp_ctrl = _make_squeeze_ctrl(
                hand_model, h_spec, sel_fingers, ik_contact.ctrl, ik_sq.ctrl, ik_pre.ctrl, max_force_n=c_spec.max_force
            )
        pen_pre = probe.penetration_m(ik_pre.qpos, palm_pos_w, palm_mat_w, palm_only=False)

        q_grasp = h_spec.ctrl_to_qpos(hand_model, ik_contact.qpos, grasp_ctrl)
        joints_grasp = {jnt_id_to_name[j]: round(float(q_grasp[int(hand_model.jnt_qposadr[j])]), 5) for j in h_spec.hand_joint_ids}
        joints_pre = {jnt_id_to_name[j]: round(float(ik_pre.qpos[int(hand_model.jnt_qposadr[j])]), 5) for j in h_spec.hand_joint_ids}
        acts_grasp = {act_by_id[a].name: round(float(grasp_ctrl[a]), 5) for a in grasp_ctrl if a in act_by_id}
        acts_pre = {act_by_id[a].name: round(float(ik_pre.ctrl[a]), 5) for a in ik_pre.ctrl if a in act_by_id}

        per_finger_joints: dict[str, dict[str, float]] = {}
        per_finger_actuators: dict[str, dict[str, float]] = {}
        for f in h_spec.fingers:
            per_finger_joints[f.name] = {jn: joints_grasp[jn] for jn in f.joint_names if jn in joints_grasp}
            per_finger_actuators[f.name] = {an: acts_grasp[an] for an in f.actuator_names if an in acts_grasp}

        wrist_site_w = palm_world_to_site_pose_xyzw(h_spec, palm_pos_w, palm_mat_w)
        palm_norm_w = palm_mat_w @ h_spec.palm_normal_palm
        pre_palm_pos_w = palm_pos_w - 0.035 * palm_norm_w
        pre_wrist_site_w = palm_world_to_site_pose_xyzw(h_spec, pre_palm_pos_w, palm_mat_w)

        contacts_out: dict[str, Any] = {}
        fingertip_targets_out: dict[str, Any] = {}
        for f in sel_fingers:
            pt, nrm = contacts_map[f.name]
            pre_pt = pregrasp_targets[f.name]
            l_pt = obj.world_to_local(pt[None, :])[0]
            l_nrm = obj.world_mat.T @ nrm
            l_pre = obj.world_to_local(pre_pt[None, :])[0]
            res_m = float(ik_contact.residuals_m.get(f.name, 0.0))
            contacts_out[f.name] = {
                "point": [round(float(x), 5) for x in pt],
                "normal": [round(float(x), 5) for x in nrm],
                "local_point": [round(float(x), 5) for x in l_pt],
                "local_normal": [round(float(x), 5) for x in l_nrm],
                "tip_site": f.tip_site,
                "ik_residual_m": round(res_m, 5),
            }
            tkey = f.tip_site or f.name
            fingertip_targets_out[tkey] = {
                "site": f.tip_site,
                "finger": f.name,
                "point": [round(float(x), 5) for x in pt],
                "normal": [round(float(x), 5) for x in nrm],
                "pregrasp_point": [round(float(x), 5) for x in pre_pt],
                "local_point": [round(float(x), 5) for x in l_pt],
                "local_normal": [round(float(x), 5) for x in l_nrm],
                "local_pregrasp_point": [round(float(x), 5) for x in l_pre],
            }

        shortlist.append(
            {
                "_palm_pos_w": palm_pos_w,
                "_palm_mat_w": palm_mat_w,
                "_pregrasp_ctrl": ik_pre.ctrl,
                "_grasp_ctrl": grasp_ctrl,
                "_analytic_score": raw["_analytic_score"] - 14.0 * pen_pre,
                "_tag": tag,
                "strategy": tag,
                "wrist_pose": [round(x, 5) for x in wrist_site_w],
                "wrist_pose_in_object": [round(x, 5) for x in _pose_world_to_object_local(wrist_site_w, obj.world_pos, obj.world_mat)],
                "pregrasp_wrist_pose": [round(x, 5) for x in pre_wrist_site_w],
                "pregrasp_wrist_pose_in_object": [round(x, 5) for x in _pose_world_to_object_local(pre_wrist_site_w, obj.world_pos, obj.world_mat)],
                "palm_site": h_spec.palm_site,
                "hand_channel": h_spec.channel_name,
                "joints": joints_grasp,
                "pregrasp_joints": joints_pre,
                "actuators": acts_grasp,
                "pregrasp_actuators": acts_pre,
                "per_finger_joints": per_finger_joints,
                "per_finger_actuators": per_finger_actuators,
                "fingertip_targets": fingertip_targets_out,
                "contacts": contacts_out,
                "quality": {
                    "force_closure": bool(raw["_is_fc"]),
                    "force_closure_epsilon": round(float(raw["_fc_eps"]), 5),
                    "wrench_margin_gravity_n": round(float(raw["_g_margin_n"]), 3),
                    "gravity_load_factor": round(float(raw["_g_factor"]), 3),
                    "penetration_m": round(float(raw["_pen_contact"]), 5),
                    "support_penetration_m": round(float(raw["_pen_support"]), 5),
                    "pregrasp_penetration_m": round(float(pen_pre), 5),
                    "mean_ik_residual_m": round(float(ik_contact.mean_residual_m), 5),
                },
            }
        )

    # Stage 2: Parallel MuJoCo simulation verification (close with force caps -> lift -> hold -> shake).
    if c_spec.sim_verify and shortlist and h_spec.model_xml:
        sim_cfg = SimCheckConfig(max_force_n=c_spec.max_force)
        vworld = VerificationWorld(h_spec, obj, config=sim_cfg)
        tasks = [
            (
                item["_palm_pos_w"],
                item["_palm_mat_w"],
                item["_pregrasp_ctrl"],
                item["_grasp_ctrl"],
                item["pregrasp_joints"],
            )
            for item in shortlist
        ]
        sim_results = verify_candidates_parallel(vworld, tasks, max_workers=sim_workers)
    else:
        sim_results = [
            {
                "checked": False,
                "passed": None,
                "lift_m": None,
                "slip_m": None,
                "tilt_deg": None,
                "contact_fingers": [],
                "contacts_count": 0,
                "peak_contact_force_n": None,
                "mean_hold_force_n": None,
                "failure_reason": None,
            }
            for _ in shortlist
        ]

    # Combine analytic metrics, arm reachability, and simulation verification into final ranking.
    final_list: list[dict[str, Any]] = []
    for item, sim_res in zip(shortlist, sim_results):
        reach = check_arm_reachability(
            h_spec,
            item["wrist_pose"],
            execution=execution,
            robot_instance=robot_instance,
            mount_pose_world=mount_pose_world,
        )
        sim_passed = 1.0 if sim_res.get("passed") is True else 0.0
        sim_bonus = 0.0
        if sim_res.get("checked"):
            lift_m = float(sim_res.get("lift_m") or 0.0)
            slip_m = float(sim_res.get("slip_m") or 0.05)
            n_cf = int(sim_res.get("contacts_count") or 0)
            sim_bonus = 4.0 * sim_passed + 8.0 * max(0.0, min(lift_m, 0.12)) - 12.0 * min(slip_m, 0.1) + 0.2 * n_cf
        reach_bonus = 0.5 if reach.get("reachable") is True else (-0.8 if reach.get("reachable") is False else 0.0)
        total_score = float(item["_analytic_score"]) + sim_bonus + reach_bonus

        clean = {k: v for k, v in item.items() if not k.startswith("_")}
        clean["wrist_pose_in_base"] = _to_base_pose(clean["wrist_pose"], execution, robot_instance, mount_pose_world)
        clean["reachability"] = reach
        clean["sim_check"] = sim_res
        clean["score"] = round(total_score, 4)
        final_list.append(clean)

    final_list.sort(
        key=lambda c: (
            1 if c["sim_check"].get("passed") is True else 0,
            1 if c["reachability"].get("reachable") is not False else 0,
            c["score"],
        ),
        reverse=True,
    )

    for rank_i, cand in enumerate(final_list, start=1):
        cand["rank"] = rank_i

    # Store full ranked shortlist in cache (object-local poses survive object moves).
    if c_spec.use_cache and final_list:
        cache_put(c_key, {"candidates": final_list[: max(c_spec.num_candidates, 8)]})

    search = {
        "wrist_seeds": len(seeds),
        "rejected": rejects,
        "analytic_pool": len(analytic_pool),
        "best_ik_residual_m": round(best["ik_residual_m"], 4) if math.isfinite(best["ik_residual_m"]) else None,
        "best_palm_penetration_m": round(best["palm_penetration_m"], 4) if math.isfinite(best["palm_penetration_m"]) else None,
        "object_extents_m": [round(float(x), 4) for x in obj.obb_extents],
        "hand_span_m": round(float(h_spec.hand_span_m), 4),
    }
    out = {
        "robot": robot_instance,
        "hand_channel": h_spec.channel_name,
        "palm_site": h_spec.palm_site,
        "object": obj.name,
        "fingers_used": [f.name for f in sel_fingers],
        "cache_hit": False,
        "cache_key": c_key,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "candidates": final_list[: c_spec.num_candidates],
        "search": search,
        "note": "Optional candidate grasps; the agent decides whether and how to use them.",
    }
    if not final_list:
        out["reason"] = _no_candidate_reason(search, c_spec)
    return out


def _place_pads(probe, hand_model, h_spec, palm_pos_w, palm_mat_w, targets, normals, fingers, seed_ctrl, semantics, data,
                ik, iters: int = 8, touch: bool = True, clear_m: float = 0.002, points=None):
    """Move each pinching fingertip target until the finger's own geometry (not its tip site) just touches the object
    beside its face and its tip link clears the support surface: out or in along the face normal by the gap or depth
    measured along the separation direction, and up by the tip's depth in the support. With `points` (finger -> planned
    contact on the object) it also slides along the face until the finger is nearest to that point: a curved pad
    touches away from its tip site, and two pads that touch at different heights turn the object. Returns the IK result
    and targets."""
    targets = {k: np.asarray(v, dtype=float).copy() for k, v in targets.items()}
    by_name = {f.name: f for f in fingers}
    for _ in range(iters):
        probe.penetration_m(ik.qpos, palm_pos_w, palm_mat_w)
        moved = False
        for fn in targets:
            d_obj, away, d_sup, near = probe.finger_distances_m(by_name[fn])
            n = normals.get(fn, np.zeros(3))
            along = (0.0005 - d_obj) / max(float(away @ n), 0.3) if touch else 0.0
            step = float(np.clip(along, -0.02, 0.02)) * n + np.array([0.0, 0.0, max(0.0, clear_m - d_sup)])
            if points and near is not None:
                slide = points[fn] - near
                slide = slide - float(slide @ n) * n
                if float(np.linalg.norm(slide)) > 0.001:
                    step += np.clip(slide, -0.02, 0.02)
            if float(np.linalg.norm(step)) > 0.0003:
                targets[fn] += step
                moved = True
        if not moved:
            break
        ik = solve_multi_fingertip_ik(hand_model, h_spec, palm_pos_w, palm_mat_w, targets,
                                      seed_ctrl=ik.ctrl, semantics=semantics, max_iters=14, data=data)
    return ik, targets


def _no_candidate_reason(search: dict[str, Any], constraints: GraspConstraints) -> str:
    """Plain-language cause when no candidate survives, from the seed rejection counts."""
    if not search["wrist_seeds"]:
        return ("no wrist pose was tried: every seeded palm pose fell inside `keep_out`; shrink or move the "
                "keep-out regions") if constraints.keep_out else "no wrist pose could be seeded for this object"
    rej = search["rejected"]
    cause, count = max(rej.items(), key=lambda kv: kv[1])
    text = {
        "no_finger_contacts": "too few reachable surface points for the selected fingers (object outside the "
                              "finger workspaces or masked by `keep_out`)",
        "ik_residual": f"fingertips could not reach the chosen contact points (best mean IK residual "
                       f"{search['best_ik_residual_m']} m > 0.042 m); the object may be too large or too small "
                       f"for this hand (object extents {search['object_extents_m']} m, hand span "
                       f"{search['hand_span_m']} m)",
        "palm_penetration": f"the palm would intersect the object in every pose (least palm penetration "
                            f"{search['best_palm_penetration_m']} m > 0.018 m)",
    }[cause]
    hint = " Try without `approach_direction`, with other `fingers`, or plan the grasp with ars_hand_ik."         if constraints.approach_direction is not None or constraints.fingers else " Plan the grasp with ars_hand_ik."
    return f"no candidate grasp: {count} of {search['wrist_seeds']} wrist seeds failed because {text}.{hint}"


def _select_diverse_shortlist(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Select top-k candidates while encouraging diversity across approach orientations/strategies."""
    if len(pool) <= k:
        return list(pool)
    selected: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    # First pick top candidate of each distinct strategy family (side/top/rim/subpart).
    seen_fam: set[str] = set()
    for idx, item in enumerate(pool):
        fam = item["_tag"].split("_")[0]
        if fam not in seen_fam:
            selected.append(item)
            used_idx.add(idx)
            seen_fam.add(fam)
            if len(selected) >= k:
                return selected
    # Fill remaining slots greedily preferring distinct palm positions/orientations.
    for idx, item in enumerate(pool):
        if idx in used_idx:
            continue
        p = item["_palm_pos_w"]
        R = item["_palm_mat_w"]
        too_close = False
        for s in selected:
            dp = float(np.linalg.norm(p - s["_palm_pos_w"]))
            tr = float(np.clip((np.trace(R.T @ s["_palm_mat_w"]) - 1.0) * 0.5, -1.0, 1.0))
            ang = math.degrees(math.acos(tr))
            if dp < 0.02 and ang < 25.0:
                too_close = True
                break
        if not too_close:
            selected.append(item)
            used_idx.add(idx)
            if len(selected) >= k:
                return selected
    # Fill any remaining slots in score order.
    for idx, item in enumerate(pool):
        if idx not in used_idx:
            selected.append(item)
            if len(selected) >= k:
                break
    return selected


def _to_base_pose(
    wrist_world_xyzw: list[float],
    execution: Any | None,
    robot_instance: str | None,
    mount_pose_world: list[float] | None,
) -> list[float]:
    from ars.base.contracts.world_frame import tcp_pose_in_base

    base_pose = mount_pose_world
    if base_pose is None and execution is not None and robot_instance:
        binding = next((b for b in execution.model_bindings if b.instance == robot_instance and b.world_id == 0), None)
        if binding is not None:
            base_pose = list(binding.mount_pose)
    if base_pose is None:
        return list(wrist_world_xyzw)
    return [round(float(x), 5) for x in tcp_pose_in_base(base_pose, wrist_world_xyzw)]



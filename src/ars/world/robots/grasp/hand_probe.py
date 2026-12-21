"""Kinematic probing and finger discovery for generic MJCF hands."""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ars.world.robots.grasp.hand import (
    ActuatorSpec,
    EqualityCoupling,
    FingerSpec,
    HandSpec,
    _clean_finger_name,
    _distal_tip_local_pos,
    _extract_actuator_spec,
    _find_hand_channels,
    _is_descendant,
    _lca_body,
    _mj_name,
    _select_channel,
    _unit,
)

def introspect_hand(
    mjm: mujoco.MjModel,
    semantics: dict[str, Any],
    *,
    model_xml: str = "",
    hand: str | None = None,
) -> HandSpec:
    """Build a HandSpec purely from an MjModel and its ARS semantics dict."""
    found_channels = _find_hand_channels(semantics)
    channel_name, ch_cfg = _select_channel(found_channels, hand)
    ch_act_names = list(ch_cfg.get("actuators") or [])

    base_qpos = mjm.qpos0.copy()
    home_key = semantics.get("home")
    if isinstance(home_key, str):
        kid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_KEY, home_key)
        if kid >= 0:
            base_qpos = mjm.key_qpos[kid].copy()

    data = mujoco.MjData(mjm)
    data.qpos[:] = base_qpos
    mujoco.mj_forward(mjm, data)

    act_specs: list[ActuatorSpec] = []
    act_id_set: set[int] = set()
    for aname in ch_act_names:
        aid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if aid >= 0:
            spec = _extract_actuator_spec(mjm, data, base_qpos, aid)
            act_specs.append(spec)
            act_id_set.add(aid)
    if not act_specs:
        raise ValueError(f"hand channel {channel_name!r} has no valid actuators in model")

    driven_jids: set[int] = set()
    for a in act_specs:
        for jid, _ in a.joint_weights:
            driven_jids.add(jid)

    # Discover joint equality couplings attached to hand joints (e.g., Inspire, Aero).
    eq_couplings: list[EqualityCoupling] = []
    hand_jids: set[int] = set(driven_jids)
    changed = True
    while changed:
        changed = False
        for e in range(mjm.neq):
            if int(mjm.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
                continue
            j1 = int(mjm.eq_obj1id[e])
            j2 = int(mjm.eq_obj2id[e])
            if j2 in hand_jids and j1 >= 0 and j1 not in hand_jids:
                poly = tuple(float(x) for x in mjm.eq_data[e, :5])
                eq_couplings.append(EqualityCoupling(j1, j2, poly))
                hand_jids.add(j1)
                changed = True
            elif j1 in hand_jids and j2 >= 0 and j2 not in hand_jids:
                p0, p1 = float(mjm.eq_data[e, 0]), float(mjm.eq_data[e, 1])
                if abs(p1) > 1e-6:
                    eq_couplings.append(EqualityCoupling(j2, j1, (-p0 / p1, 1.0 / p1, 0.0, 0.0, 0.0)))
                    hand_jids.add(j2)
                    changed = True

    # Find palm site & body.
    tcp_frames = semantics.get("tcp_frames") or {}
    palm_site: str | None = None
    palm_site_id = -1
    attached_arm_tcp: str | None = None
    arm_joints: tuple[str, ...] = ()
    arm_actuators: tuple[str, ...] = ()

    ch_prefix = channel_name.rsplit("/", 1)[0] + "/" if "/" in channel_name else ""
    side_hint = "right" if "right" in channel_name.lower() else ("left" if "left" in channel_name.lower() else "")

    for fname, fcfg in tcp_frames.items():
        if not isinstance(fcfg, dict):
            continue
        fsite = fcfg.get("site")
        facts = list(fcfg.get("actuators") or [])
        fjoints = list(fcfg.get("joints") or [])
        fgripper = list(fcfg.get("gripper") or [])
        if not fsite:
            continue
        sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, fsite)
        if sid < 0:
            continue
        act_ids_f = {mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, x) for x in facts}
        is_arm_frame = bool(facts) and not (act_ids_f & act_id_set)
        if not is_arm_frame:
            continue
        matches_gripper = bool(fgripper) and set(fgripper) == set(ch_act_names)
        matches_side = bool(side_hint) and (side_hint in fname.lower() or side_hint in fsite.lower())
        matches_palm = "palm" in fsite.lower()
        if matches_gripper or (matches_side and (matches_palm or not attached_arm_tcp)):
            attached_arm_tcp = fname
            arm_joints = tuple(fjoints)
            arm_actuators = tuple(facts)
            palm_site = fsite
            palm_site_id = sid
            if matches_gripper:
                break

    if palm_site_id < 0:
        tcp_single = semantics.get("tcp")
        cand_sites = []
        if isinstance(tcp_single, dict) and tcp_single.get("site"):
            cand_sites.append(tcp_single["site"])
        if ch_prefix:
            cand_sites.append(ch_prefix.replace("/", "__") + "palm")
        cand_sites.append("palm")
        for sname in cand_sites:
            sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, sname)
            if sid >= 0:
                palm_site = sname
                palm_site_id = sid
                break

    if palm_site_id >= 0:
        palm_body_id = int(mjm.site_bodyid[palm_site_id])
    else:
        joint_bodies = [int(mjm.jnt_bodyid[j]) for j in hand_jids]
        palm_body_id = _lca_body(mjm, joint_bodies)
        if palm_body_id == 0 and joint_bodies:
            parents = [int(mjm.body_parentid[b]) for b in joint_bodies]
            palm_body_id = _lca_body(mjm, parents)

    palm_body_name = _mj_name(mjm, mujoco.mjtObj.mjOBJ_BODY, palm_body_id)
    if palm_site_id >= 0:
        p_pos = data.xpos[palm_body_id]
        p_mat = data.xmat[palm_body_id].reshape(3, 3)
        s_pos = data.site_xpos[palm_site_id]
        s_mat = data.site_xmat[palm_site_id].reshape(3, 3)
        site_local_pos = tuple(float(x) for x in (p_mat.T @ (s_pos - p_pos)))
        site_local_mat = tuple(tuple(float(v) for v in row) for row in (p_mat.T @ s_mat))
    else:
        site_local_pos = (0.0, 0.0, 0.0)
        site_local_mat = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    wrist_jids = tuple(
        sorted(j for j in hand_jids if _is_descendant(mjm, palm_body_id, int(mjm.jnt_bodyid[j])))
    )
    wrist_jid_set = set(wrist_jids)
    wrist_aids = tuple(
        a.id for a in act_specs if a.joint_weights and all(j in wrist_jid_set for j, _ in a.joint_weights)
    )
    finger_jids_all = hand_jids - wrist_jid_set

    # Discover fingers from semantics tcp_frames first, falling back to kinematic tree.
    raw_fingers: list[dict[str, Any]] = []
    for fname, fcfg in tcp_frames.items():
        if not isinstance(fcfg, dict):
            continue
        fsite = fcfg.get("site")
        facts = list(fcfg.get("actuators") or [])
        fjoints = list(fcfg.get("joints") or [])
        if not fsite or not facts:
            continue
        aids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in facts]
        if not aids or not all(a in act_id_set for a in aids):
            continue
        sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, fsite)
        if sid < 0:
            continue
        tip_bid = int(mjm.site_bodyid[sid])
        if tip_bid == palm_body_id:
            continue
        jids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in fjoints]
        jids = [j for j in jids if j >= 0 and j not in wrist_jid_set]
        faids = [a for a in aids if a not in set(wrist_aids)]
        # Walk up from tip_bid until hitting palm_body_id OR a branching body that owns other fingers.
        tip_bodies_all = {
            int(mjm.site_bodyid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, fc["site"])])
            for fc in tcp_frames.values()
            if isinstance(fc, dict)
            and fc.get("site")
            and mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, fc["site"]) >= 0
            and int(mjm.site_bodyid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, fc["site"])]) != palm_body_id
        }
        body_set: set[int] = set()
        cur = tip_bid
        while cur > 0 and cur != palm_body_id:
            # Stop if cur is an ancestor of another fingertip (i.e. an intermediate palm body).
            other_under = any(tb != tip_bid and _is_descendant(mjm, tb, cur) for tb in tip_bodies_all)
            if other_under:
                break
            body_set.add(cur)
            cur = int(mjm.body_parentid[cur])
        for b in range(mjm.nbody):
            if any(_is_descendant(mjm, b, fb) for fb in list(body_set)):
                body_set.add(b)
        for j in finger_jids_all:
            if int(mjm.jnt_bodyid[j]) in body_set and j not in jids:
                jids.append(j)
        raw_fingers.append(
            dict(
                name=_clean_finger_name(fname, ch_prefix),
                tip_site=fsite,
                tip_site_id=sid,
                tip_body_id=tip_bid,
                tip_local_pos=(0.0, 0.0, 0.0),
                joint_ids=tuple(jids),
                actuator_ids=tuple(faids),
                body_ids=tuple(sorted(body_set)),
            )
        )

    if not raw_fingers:
        search_palm = palm_body_id
        finger_roots: list[int] = []
        while True:
            finger_roots = []
            for b in range(mjm.nbody):
                if int(mjm.body_parentid[b]) == search_palm:
                    sub_jids = [j for j in finger_jids_all if _is_descendant(mjm, int(mjm.jnt_bodyid[j]), b)]
                    if sub_jids:
                        finger_roots.append(b)
            if len(finger_roots) >= 2:
                palm_body_id = search_palm
                palm_body_name = _mj_name(mjm, mujoco.mjtObj.mjOBJ_BODY, palm_body_id)
                break
            if len(finger_roots) == 1:
                search_palm = finger_roots[0]
            else:
                break

        for idx, root_b in enumerate(finger_roots):
            sub_bodies = [b for b in range(mjm.nbody) if _is_descendant(mjm, b, root_b)]
            sub_jids = sorted(j for j in finger_jids_all if int(mjm.jnt_bodyid[j]) in set(sub_bodies))
            sub_jid_set = set(sub_jids)
            sub_aids = [
                a.id
                for a in act_specs
                if a.id not in set(wrist_aids) and any(j in sub_jid_set for j, _ in a.joint_weights)
            ]

            def _depth(b: int) -> int:
                d = 0
                c = b
                while c > 0 and c != palm_body_id:
                    d += 1
                    c = int(mjm.body_parentid[c])
                return d

            tip_bid = max(sub_bodies, key=_depth)
            tip_sid = -1
            tip_sname = None
            for s in range(mjm.nsite):
                if int(mjm.site_bodyid[s]) == tip_bid:
                    tip_sid = s
                    tip_sname = _mj_name(mjm, mujoco.mjtObj.mjOBJ_SITE, s)
                    break
            tip_lpos = (0.0, 0.0, 0.0) if tip_sid >= 0 else _distal_tip_local_pos(mjm, tip_bid)
            raw_name = _clean_finger_name(_mj_name(mjm, mujoco.mjtObj.mjOBJ_BODY, root_b))
            if not raw_name:
                raw_name = f"finger_{idx}"
            raw_fingers.append(
                dict(
                    name=raw_name,
                    tip_site=tip_sname,
                    tip_site_id=tip_sid,
                    tip_body_id=tip_bid,
                    tip_local_pos=tip_lpos,
                    joint_ids=tuple(sub_jids),
                    actuator_ids=tuple(sub_aids),
                    body_ids=tuple(sorted(sub_bodies)),
                )
            )

    if len(raw_fingers) < 2:
        raise ValueError(f"hand channel {channel_name!r} has fewer than 2 fingers ({len(raw_fingers)})")

    seen_names: dict[str, int] = {}
    for rf in raw_fingers:
        n = rf["name"]
        if n in seen_names:
            seen_names[n] += 1
            rf["name"] = f"{n}_{seen_names[n]}"
        else:
            seen_names[n] = 0

    # Build a temporary HandSpec stub to reuse ctrl_to_qpos cleanly during probing.
    tmp_spec = HandSpec(
        model_xml=model_xml,
        channel_name=channel_name,
        palm_body_id=palm_body_id,
        palm_body_name=palm_body_name,
        palm_site=palm_site,
        palm_site_id=palm_site_id,
        palm_site_local_pos=site_local_pos,
        palm_site_local_mat=site_local_mat,
        fingers=(),
        actuators=tuple(act_specs),
        wrist_joint_ids=wrist_jids,
        wrist_actuator_ids=wrist_aids,
        hand_joint_ids=tuple(sorted(hand_jids)),
        equality_couplings=tuple(eq_couplings),
        home_qpos=base_qpos,
        open_ctrl={},
        cage_ctrl={},
        closed_ctrl={},
        grasp_center_palm=np.zeros(3),
        palm_normal_palm=np.array([0.0, 0.0, 1.0]),
        palm_forward_palm=np.array([1.0, 0.0, 0.0]),
        palm_lateral_palm=np.array([0.0, 1.0, 0.0]),
        hand_span_m=0.1,
        cage_radius_m=0.04,
        opposable_finger=None,
    )
    act_by_id = {a.id: a for a in act_specs}
    home_ctrl = tmp_spec.qpos_to_ctrl(mjm, base_qpos)

    def _eval_tips_palm(ctrl_map: dict[int, float]) -> dict[str, np.ndarray]:
        q = tmp_spec.ctrl_to_qpos(mjm, base_qpos, ctrl_map)
        data.qpos[:] = q
        mujoco.mj_kinematics(mjm, data)
        p_pos = data.xpos[palm_body_id]
        p_mat = data.xmat[palm_body_id].reshape(3, 3)
        tips: dict[str, np.ndarray] = {}
        for rf in raw_fingers:
            if rf["tip_site_id"] >= 0:
                wpt = data.site_xpos[rf["tip_site_id"]]
            else:
                wpt = data.xpos[rf["tip_body_id"]] + data.xmat[rf["tip_body_id"]].reshape(3, 3) @ np.asarray(
                    rf["tip_local_pos"], dtype=float
                )
            tips[rf["name"]] = p_mat.T @ (wpt - p_pos)
        return tips

    # Probe from home_ctrl (pack open/extended neutral pose) so flexion & thumb opposition
    # are measured cleanly without over-curling past the grasp center!
    tips_home = _eval_tips_palm(home_ctrl)

    # First identify the geometric outlier finger at home (opposable finger) if any:
    # A thumb has its proximal base / open tip direction strongly separated from the parallel finger row.
    palm_site_vec = np.asarray(site_local_pos, dtype=float)
    home_vecs = {rf["name"]: _unit(tips_home[rf["name"]] - palm_site_vec) for rf in raw_fingers}
    opposable_finger: str | None = None
    if len(raw_fingers) >= 3:
        best_gap = 0.06
        for rf in raw_fingers:
            n = rf["name"]
            others = [home_vecs[k] for k in home_vecs if k != n]
            mean_other = _unit(np.mean(np.stack(others, axis=0), axis=0))
            other_cohesion = float(np.mean([np.dot(v, mean_other) for v in others]))
            self_align = float(np.dot(home_vecs[n], mean_other))
            gap = other_cohesion - self_align
            if other_cohesion > 0.85 and gap > best_gap:
                best_gap = gap
                opposable_finger = n

    # Determine open / cage / closed actuator values by probing each actuator from home_ctrl.
    # For each actuator, compare moving toward ctrl_high vs ctrl_low:
    # - A flexion actuator bends the fingertip toward the palm / opposing fingers (decreasing distance
    #   to the opposing fingers or to the palm-front grasp point).
    # - A pure lateral abduction actuator on a non-opposable finger sweeps sideways perpendicular to
    #   the palm-tip plane and stays near home_ctrl.
    open_ctrl: dict[int, float] = dict(home_ctrl)
    cage_ctrl: dict[int, float] = dict(home_ctrl)
    closed_ctrl: dict[int, float] = dict(home_ctrl)

    home_centroid = np.mean(np.stack(list(tips_home.values()), axis=0), axis=0)
    non_opp_tips = [tips_home[rf["name"]] for rf in raw_fingers if rf["name"] != opposable_finger]
    non_opp_centroid = np.mean(np.stack(non_opp_tips, axis=0), axis=0) if non_opp_tips else home_centroid

    # Step 1: First determine flexion direction of the primary (non-opposable) fingers to find curl direction.
    # For each finger actuator, test moving 50% toward lo and 50% toward hi from home_ctrl.
    for rf in raw_fingers:
        fname = rf["name"]
        is_opp = fname == opposable_finger
        if is_opp:
            # Opposable finger targets the centroid of the non-opposable fingers (midway toward palm).
            target_pt = 0.55 * non_opp_centroid + 0.45 * palm_site_vec
        else:
            # Non-opposable fingers curl toward the palm site (or toward the opposable finger if present).
            if opposable_finger is not None:
                opp_pt = tips_home[opposable_finger]
                target_pt = 0.45 * palm_site_vec + 0.35 * home_centroid + 0.20 * opp_pt
            else:
                # Symmetric hand (e.g., 3-finger Dexee): curl toward central axis of tips.
                other_pts = [tips_home[k] for k in tips_home if k != fname]
                target_pt = np.mean(np.stack(other_pts, axis=0), axis=0)

        # Also track finger-base-to-tip axis at home to detect pure abduction joints.
        f_root_pos = data.xpos[rf["body_ids"][0]]
        p_pos = data.xpos[palm_body_id]
        p_mat = data.xmat[palm_body_id].reshape(3, 3)
        f_base_palm = p_mat.T @ (f_root_pos - p_pos)
        f_ext_dir = _unit(tips_home[fname] - f_base_palm)

        # Find actuator that causes the largest pure closure motion for this finger.
        for aid in rf["actuator_ids"]:
            sp = act_by_id[aid]
            span = sp.ctrl_high - sp.ctrl_low
            if span < 1e-6:
                continue
            # Evaluate endpoints starting from home_ctrl.
            u_lo = sp.ctrl_low + 0.05 * span
            u_hi = sp.ctrl_high - 0.05 * span
            c_lo = dict(home_ctrl)
            c_lo[aid] = u_lo
            c_hi = dict(home_ctrl)
            c_hi[aid] = u_hi
            p_lo = _eval_tips_palm(c_lo)[fname]
            p_hi = _eval_tips_palm(c_hi)[fname]
            disp = float(np.linalg.norm(p_hi - p_lo))
            if disp < 1e-4:
                continue

            # Distance to target_pt AND distance to finger base (flexion shortens reach from base/palm).
            d_lo = float(np.linalg.norm(p_lo - target_pt))
            d_hi = float(np.linalg.norm(p_hi - target_pt))
            r_lo = float(np.linalg.norm(p_lo - palm_site_vec))
            r_hi = float(np.linalg.norm(p_hi - palm_site_vec))

            # For a non-opposable finger, pure abduction moves tip laterally without shortening
            # distance to palm or bending back along -f_ext_dir (symmetric around home_ctrl).
            delta_d = abs(d_hi - d_lo)
            delta_r = abs(r_hi - r_lo)
            is_symmetric_abduction = (
                (not is_opp)
                and len(rf["actuator_ids"]) >= 3
                and abs(sp.ctrl_low + sp.ctrl_high) < 0.25 * span
                and delta_r < 0.12 * disp
                and delta_d < 0.25 * disp
            )
            if is_symmetric_abduction:
                u_neut = float(np.clip(home_ctrl[aid], sp.ctrl_low + 0.1 * span, sp.ctrl_high - 0.1 * span))
                open_ctrl[aid] = u_neut
                cage_ctrl[aid] = u_neut
                closed_ctrl[aid] = u_neut
                continue

            # Choose closing end: smaller distance to target_pt (tie-break by smaller distance to palm).
            score_hi = (d_lo - d_hi) + 0.35 * (r_lo - r_hi)
            if score_hi >= 0.0:
                # ctrl_high is the closing direction; home_ctrl or near ctrl_low is open.
                u_open_end = max(sp.ctrl_low + 0.05 * span, min(home_ctrl[aid], sp.ctrl_low + 0.20 * span))
                u_close_end = sp.ctrl_high - 0.10 * span
            else:
                u_open_end = min(sp.ctrl_high - 0.05 * span, max(home_ctrl[aid], sp.ctrl_high - 0.20 * span))
                u_close_end = sp.ctrl_low + 0.10 * span
            open_ctrl[aid] = float(u_open_end)
            cage_ctrl[aid] = float(u_open_end + 0.45 * (u_close_end - u_open_end))
            closed_ctrl[aid] = float(u_open_end + 0.85 * (u_close_end - u_open_end))

    tips_open = _eval_tips_palm(open_ctrl)
    tips_cage = _eval_tips_palm(cage_ctrl)
    tips_closed = _eval_tips_palm(closed_ctrl)

    close_dirs: dict[str, np.ndarray] = {}
    for rf in raw_fingers:
        n = rf["name"]
        close_dirs[n] = _unit(tips_closed[n] - tips_open[n], _unit(palm_site_vec - tips_open[n]))

    # Refine opposable finger if not detected at home (check closing vector opposition).
    if opposable_finger is None and len(raw_fingers) >= 3:
        best_opp = 0.15
        for rf in raw_fingers:
            n = rf["name"]
            others = [close_dirs[k] for k in close_dirs if k != n]
            mean_other = _unit(np.mean(np.stack(others, axis=0), axis=0))
            dot = float(np.dot(close_dirs[n], mean_other))
            if dot < best_opp:
                best_opp = dot
                opposable_finger = n

    cage_arr = np.stack(list(tips_cage.values()), axis=0)
    open_arr = np.stack(list(tips_open.values()), axis=0)
    grasp_center_palm = np.mean(cage_arr, axis=0)

    # Palm forward: direction from palm site toward the open non-opposable fingertips (or all tips).
    open_non_opp = [tips_open[rf["name"]] for rf in raw_fingers if rf["name"] != opposable_finger]
    fwd_target = np.mean(np.stack(open_non_opp, axis=0), axis=0) if open_non_opp else np.mean(open_arr, axis=0)
    palm_forward = _unit(fwd_target - palm_site_vec)

    # Palm normal: direction non-opposable fingers curl from open -> cage (out of palm face into cavity).
    curl_vecs = [
        tips_cage[rf["name"]] - tips_open[rf["name"]]
        for rf in raw_fingers
        if rf["name"] != opposable_finger
    ]
    if not curl_vecs:
        curl_vecs = [tips_cage[rf["name"]] - tips_open[rf["name"]] for rf in raw_fingers]
    mean_curl = np.mean(np.stack(curl_vecs, axis=0), axis=0)
    normal_cand = mean_curl - float(np.dot(mean_curl, palm_forward)) * palm_forward
    if float(np.linalg.norm(normal_cand)) < 1e-4:
        # Symmetric gripper (e.g. Dexee): tips close radially inward toward palm_forward axis.
        palm_normal = palm_forward.copy()
        arb = np.array([1.0, 0.0, 0.0]) if abs(palm_normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        palm_forward = _unit(arb - float(np.dot(arb, palm_normal)) * palm_normal)
    else:
        palm_normal = _unit(normal_cand)
    palm_lateral = _unit(np.cross(palm_forward, palm_normal))
    palm_forward = _unit(np.cross(palm_normal, palm_lateral))

    dists = [
        float(np.linalg.norm(open_arr[i] - open_arr[j]))
        for i in range(len(open_arr))
        for j in range(i + 1, len(open_arr))
    ]
    hand_span_m = max(dists) if dists else 0.08
    cage_dists = [float(np.linalg.norm(p - grasp_center_palm)) for p in cage_arr]
    cage_radius_m = float(np.median(cage_dists)) if cage_dists else 0.04

    fingers: list[FingerSpec] = []
    all_bodies: set[int] = {palm_body_id}
    for rf in raw_fingers:
        n = rf["name"]
        all_bodies.update(rf["body_ids"])
        p_o, p_ca, p_cl = tips_open[n], tips_cage[n], tips_closed[n]
        ws_center = 0.5 * (p_o + p_cl)
        ws_radius = max(0.035, 0.65 * float(np.linalg.norm(p_o - p_cl)) + 0.025)
        fingers.append(
            FingerSpec(
                name=n,
                tip_site=rf["tip_site"],
                tip_site_id=rf["tip_site_id"],
                tip_body_id=rf["tip_body_id"],
                tip_local_pos=rf["tip_local_pos"],
                joint_ids=rf["joint_ids"],
                joint_names=tuple(_mj_name(mjm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in rf["joint_ids"]),
                actuator_ids=rf["actuator_ids"],
                actuator_names=tuple(_mj_name(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in rf["actuator_ids"]),
                body_ids=rf["body_ids"],
                workspace_center_palm=tuple(float(x) for x in ws_center),
                workspace_radius_m=float(ws_radius),
                close_dir_palm=tuple(float(x) for x in close_dirs[n]),
                open_tip_palm=tuple(float(x) for x in p_o),
                cage_tip_palm=tuple(float(x) for x in p_ca),
                closed_tip_palm=tuple(float(x) for x in p_cl),
                is_opposable=(n == opposable_finger),
            )
        )

    return HandSpec(
        model_xml=model_xml,
        channel_name=channel_name,
        palm_body_id=palm_body_id,
        palm_body_name=palm_body_name,
        palm_site=palm_site,
        palm_site_id=palm_site_id,
        palm_site_local_pos=site_local_pos,
        palm_site_local_mat=site_local_mat,
        fingers=tuple(fingers),
        actuators=tuple(act_specs),
        wrist_joint_ids=wrist_jids,
        wrist_actuator_ids=wrist_aids,
        hand_joint_ids=tuple(sorted(hand_jids)),
        equality_couplings=tuple(eq_couplings),
        open_ctrl=open_ctrl,
        cage_ctrl=cage_ctrl,
        closed_ctrl=closed_ctrl,
        grasp_center_palm=grasp_center_palm,
        palm_normal_palm=palm_normal,
        palm_forward_palm=palm_forward,
        palm_lateral_palm=palm_lateral,
        hand_span_m=float(hand_span_m),
        cage_radius_m=float(cage_radius_m),
        opposable_finger=opposable_finger,
        attached_arm_tcp=attached_arm_tcp,
        arm_joints=arm_joints,
        arm_actuators=arm_actuators,
        all_body_ids=frozenset(all_bodies),
        available_hands=tuple(sorted(found_channels)),
        home_qpos=base_qpos,
        _couplings=tmp_spec._couplings,
    )

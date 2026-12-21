"""Franka Panda parallel-gripper examples for loose-part threaded engagement (2.2.11).

Generates four realistic Blender-prop scenes (no bare primitives):
  1. bulb-socket      : A19 glass bulb screwed into a walnut/brass E26 socket (lights up via behavior.look on seat)
  2. bottle-cap       : contoured ribbed cap screwed onto a glass/PET bottle neck
  3. nut-bolt         : chamfered hex nut screwed onto a flange-mounted steel bolt
  4. nut-push-no-turn : hex nut engaged on the bolt, then pressed straight down by the closed gripper without turning

All clips include a live HUD + curve overlay of `axial_dz` vs `lead x turns`.
Run via:
    python examples/articulated/screw-engage/run.py all --out <work_dir> --video-dir <out_videos>
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from ars.base.records.example_assets import example_assets

REPO = Path(__file__).resolve().parents[3]
PANDA_MANIFEST = REPO / 'content' / 'robots' / 'arms' / 'franka-panda' / 'manifest.json'
SOURCE = REPO / 'third_party' / 'mujoco_menagerie'
MESH_DIR = example_assets('screw-engage')
ALL_KINDS = ('bulb-socket', 'bottle-cap', 'nut-bolt', 'nut-push-no-turn')


def _look_at(eye, target):
    """Optical camera xyzw quaternion (x right, y down, z forward) from eye to target, world Z up."""
    from scipy.spatial.transform import Rotation
    fwd = np.subtract(target, eye)
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, (0.0, 0.0, 1.0))
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    return Rotation.from_matrix(np.column_stack((right, down, fwd))).as_quat().tolist()


def _ring_boxes_xml(prefix, n_seg, r_in, r_out, z_lo, z_hi, mass_total, friction='1.2 0.005 0.0001'):
    """Hollow cylinder collider built from `n_seg` non-overlapping convex boxes around Z."""
    r_mid = 0.5 * (r_in + r_out)
    thick = 0.5 * (r_out - r_in)
    half_len = r_mid * math.tan(math.pi / n_seg) * 0.96
    hz = 0.5 * (z_hi - z_lo)
    cz = 0.5 * (z_hi + z_lo)
    lines = []
    for i in range(n_seg):
        a = 2.0 * math.pi * i / n_seg
        cx, cy = r_mid * math.cos(a), r_mid * math.sin(a)
        qw, qz = math.cos(a * 0.5), math.sin(a * 0.5)
        m_attr = f' mass="{mass_total / n_seg:.6f}"' if mass_total > 0 else ''
        lines.append(
            f'      <geom name="{prefix}_{i}" type="box" pos="{cx:.5f} {cy:.5f} {cz:.5f}" '
            f'quat="{qw:.6f} 0 0 {qz:.6f}" size="{thick:.5f} {half_len:.5f} {hz:.5f}"'
            f'{m_attr} group="3" friction="{friction}"/>'
        )
    return '\n'.join(lines)


def _write_pack(root, name, xml_text, mesh_files):
    src = root / 'source' / name
    src.mkdir(parents=True, exist_ok=True)
    for f in mesh_files:
        shutil.copy2(f, src / f.name)
    (src / f'{name}.xml').write_text(xml_text, encoding='utf-8')
    folder = root / 'packs' / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
    manifest = dict(
        schema_version=2,
        id=name.replace('_', '-'),
        source='screw-engage-example',
        entry=f'{name}/{name}.xml',
        semantics='semantics.json',
        semantics_sha256=hashlib.sha256(b'{}\n').hexdigest(),
    )
    mpath = folder / 'manifest.json'
    mpath.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return mpath


def _init_source_git(source_dir):
    git = ['git', '-c', f'safe.directory={source_dir.as_posix()}', '-c', 'core.longpaths=true', '-C', str(source_dir)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'props']):
        subprocess.run([*git, *args], check=True)


def _solve_panda_ik(m, d, target_pos, yaw):
    """Damped least-squares IK for Franka Panda TCP (`hand` + [0, 0, 0.1034]) facing straight down (-Z) at `yaw`."""
    hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    R_des = np.array([
        [math.cos(yaw), math.sin(yaw), 0.0],
        [math.sin(yaw), -math.cos(yaw), 0.0],
        [0.0, 0.0, -1.0],
    ])
    for _ in range(80):
        mujoco.mj_kinematics(m, d)
        R = d.xmat[hand_id].reshape(3, 3)
        p = d.xpos[hand_id] + R @ np.array([0.0, 0.0, 0.1034])
        ep = target_pos - p
        eR = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1]) + np.cross(R[:, 2], R_des[:, 2]))
        err = np.concatenate([ep, 0.35 * eR])
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(eR) < 1e-4:
            break
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, Jp, Jr, p, hand_id)
        J = np.vstack([Jp[:, :7], 0.35 * Jr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        d.qpos[:7] = np.clip(d.qpos[:7] + 0.5 * dq, m.jnt_range[:7, 0], m.jnt_range[:7, 1])
    return d.qpos[:7].copy()


def build_example(kind, out_dir, mesh_dir, cache_dir):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    xy = (0.45, 0.0)
    prop_kind = 'nut-bolt' if kind == 'nut-push-no-turn' else kind

    if prop_kind == 'bulb-socket':
        # Socket at [0.45, 0, 0], mouth at z=0.056. Bulb anchor at z_local=-0.042 -> at mouth z_bulb=0.098.
        sock_xml = f"""<mujoco model="lamp_socket">
  <asset><mesh name="socket_vis" file="lamp_socket.obj"/></asset>
  <worldbody>
    <body name="base">
      <geom name="socket_visual" type="mesh" mesh="socket_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="ped_c" type="cylinder" pos="0 0 0.011" size="0.048 0.011" group="3" friction="0.8 0.005 0.0001"/>
      <geom name="floor_c" type="cylinder" pos="0 0 0.024" size="0.014 0.002" group="3" friction="0.8 0.005 0.0001"/>
{_ring_boxes_xml('cup', 8, 0.0148, 0.0215, 0.022, 0.056, 0.0)}
    </body>
  </worldbody>
</mujoco>"""
        bulb_xml = """<mujoco model="light_bulb">
  <asset>
    <mesh name="base_vis" file="bulb_base.obj"/>
    <mesh name="glass_vis" file="bulb_glass.obj"/>
  </asset>
  <worldbody>
    <body name="body">
      <freejoint name="root"/>
      <geom name="base_visual" type="mesh" mesh="base_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="glass_visual" type="mesh" mesh="glass_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="grip_c" type="cylinder" pos="0 0 0.010" size="0.0235 0.018" mass="0.035" group="3" friction="1.8 0.01 0.0005"/>
      <geom name="base_c" type="cylinder" pos="0 0 -0.038" size="0.0124 0.012" mass="0.020" group="3" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
        p_cp = _write_pack(out_dir, 'lamp_socket', sock_xml, [mesh_dir / 'lamp_socket.obj', mesh_dir / 'lamp_socket.mtl'])
        p_pt = _write_pack(out_dir, 'light_bulb', bulb_xml,
                           [mesh_dir / 'bulb_base.obj', mesh_dir / 'bulb_base.mtl',
                            mesh_dir / 'bulb_glass.obj', mesh_dir / 'bulb_glass.mtl'])
        mouth_z, part_anchor_z, grip_z_off, grip_half_w = 0.056, -0.042, 0.010, 0.0235
        lead, turns = 0.0036, 1.5
        cp_name, pt_name, cp_body, pt_body = 'socket', 'bulb', 'socket/base', 'bulb/body'
        tid, radius = 'bulb_socket', 0.0124
        look = [
            dict(state=f'{tid}.seated', levels=[0.5], shapes='bulb/*glass_visual*',
                 materials=[dict(base_color=[0.95, 0.94, 0.90], roughness=0.22),
                            dict(base_color=[1.0, 0.88, 0.55], roughness=0.15, emission_color=[1.0, 0.78, 0.30], emission_strength=18.0)]),
            dict(state=f'{tid}.seated', levels=[0.5],
                 light=dict(type='point', position=[xy[0], xy[1], mouth_z + 0.055], range=1.2,
                            color=[1.0, 0.84, 0.45], intensity_cd=18.0),
                 intensity=[0.0, 1.0]),
        ]
        cam_eye, cam_tgt = [0.76, -0.34, 0.28], [xy[0], xy[1], 0.11]

    elif prop_kind == 'bottle-cap':
        bottle_xml = """<mujoco model="bottle">
  <asset><mesh name="bottle_vis" file="bottle.obj"/></asset>
  <worldbody>
    <body name="base">
      <geom name="bottle_visual" type="mesh" mesh="bottle_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="body_c" type="cylinder" pos="0 0 0.052" size="0.0315 0.052" group="3" friction="0.8 0.005 0.0001"/>
      <geom name="neck_c" type="cylinder" pos="0 0 0.119" size="0.0124 0.011" group="3" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
        cap_xml = f"""<mujoco model="bottle_cap">
  <asset><mesh name="cap_vis" file="bottle_cap.obj"/></asset>
  <worldbody>
    <body name="body">
      <freejoint name="root"/>
      <geom name="cap_visual" type="mesh" mesh="cap_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="top_c" type="cylinder" pos="0 0 0.0085" size="0.0182 0.0015" mass="0.008" group="3" friction="1.4 0.01 0.0005"/>
{_ring_boxes_xml('skirt', 8, 0.0144, 0.0185, -0.010, 0.007, 0.012, friction='1.4 0.01 0.0005')}
    </body>
  </worldbody>
</mujoco>"""
        p_cp = _write_pack(out_dir, 'bottle', bottle_xml, [mesh_dir / 'bottle.obj', mesh_dir / 'bottle.mtl'])
        p_pt = _write_pack(out_dir, 'bottle_cap', cap_xml, [mesh_dir / 'bottle_cap.obj', mesh_dir / 'bottle_cap.mtl'])
        mouth_z, part_anchor_z, grip_z_off, grip_half_w = 0.130, -0.004, 0.000, 0.0185
        lead, turns = 0.0030, 1.5
        cp_name, pt_name, cp_body, pt_body = 'bottle', 'cap', 'bottle/base', 'cap/body'
        tid, radius = 'bottle_cap', 0.0124
        look = []
        cam_eye, cam_tgt = [0.74, -0.32, 0.30], [xy[0], xy[1], 0.12]

    elif prop_kind == 'nut-bolt':
        bolt_xml = """<mujoco model="bolt_fixture">
  <asset><mesh name="bolt_vis" file="bolt_fixture.obj"/></asset>
  <worldbody>
    <body name="base">
      <geom name="bolt_visual" type="mesh" mesh="bolt_vis" contype="0" conaffinity="0" density="0" group="1"/>
      <geom name="flange_c" type="cylinder" pos="0 0 0.0115" size="0.046 0.0115" group="3" friction="0.8 0.005 0.0001"/>
      <geom name="shank_c" type="cylinder" pos="0 0 0.048" size="0.0102 0.026" group="3" friction="0.5 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
        nut_xml = f"""<mujoco model="hex_nut">
  <asset><mesh name="nut_vis" file="hex_nut.obj"/></asset>
  <worldbody>
    <body name="body">
      <freejoint name="root"/>
      <geom name="nut_visual" type="mesh" mesh="nut_vis" contype="0" conaffinity="0" density="0" group="1"/>
{_ring_boxes_xml('hex', 6, 0.0118, 0.0182, -0.009, 0.009, 0.035, friction='1.4 0.01 0.0005')}
    </body>
  </worldbody>
</mujoco>"""
        p_cp = _write_pack(out_dir, 'bolt_fixture', bolt_xml, [mesh_dir / 'bolt_fixture.obj', mesh_dir / 'bolt_fixture.mtl'])
        p_pt = _write_pack(out_dir, 'hex_nut', nut_xml, [mesh_dir / 'hex_nut.obj', mesh_dir / 'hex_nut.mtl'])
        mouth_z, part_anchor_z, grip_z_off, grip_half_w = 0.072, -0.002, 0.000, 0.0182
        lead, turns = 0.0040, 2.0
        cp_name, pt_name, cp_body, pt_body = 'bolt', 'nut', 'bolt/base', 'nut/body'
        tid, radius = 'nut_bolt', 0.0102
        look = []
        cam_eye, cam_tgt = [0.72, -0.30, 0.24], [xy[0], xy[1], 0.075]
    else:
        raise ValueError(f'unknown example: {kind}')

    _init_source_git(out_dir / 'source')

    from ars.world.robots.manager import RobotManager
    prepared = RobotManager(SOURCE, cache_dir).prepare(PANDA_MANIFEST)
    m = mujoco.MjModel.from_xml_path(str(prepared.xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
    mujoco.mj_forward(m, d)

    start_gap = 0.012 if prop_kind == 'bulb-socket' else 0.016
    part_z_mouth = mouth_z - part_anchor_z
    part_z_start = part_z_mouth + start_gap
    tcp_z_start = part_z_start + grip_z_off

    pinch = 0.011 if prop_kind == 'bulb-socket' else 0.009
    close_ctrl = max(0.0, (grip_half_w - pinch) / 0.04 * 255.0)
    open_ctrl = min(255.0, (grip_half_w + 0.012) / 0.04 * 255.0)
    yaw_start = 1.0
    q_start = _solve_panda_ik(m, d, np.array([xy[0], xy[1], tcp_z_start]), yaw=yaw_start)
    init_joints = {f'joint{i+1}': float(q_start[i]) for i in range(7)}
    init_joints.update(finger_joint1=max(0.0, min(0.04, grip_half_w - 0.0002)),
                       finger_joint2=max(0.0, min(0.04, grip_half_w - 0.0002)))
    init_ctrl = {f'actuator{i+1}': float(q_start[i]) for i in range(7)}
    init_ctrl['actuator8'] = close_ctrl

    thread_spec = dict(
        id=tid,
        part=dict(body=pt_body, anchor=[0.0, 0.0, part_anchor_z], axis=[0.0, 0.0, -1.0]),
        counterpart=dict(body=cp_body, anchor=[0.0, 0.0, mouth_z], axis=[0.0, 0.0, -1.0]),
        lead=lead,
        handedness='right',
        turns=turns,
        self_locking=True,
        turn_torque=0.04,
        capture_angle=0.30,
        capture_radial=0.010,
        capture_axial=0.010,
        radius=radius,
    )
    behavior = dict(schema='ars.object-behavior.v1', threads=[thread_spec])
    if look:
        behavior['look'] = look
    (out_dir / 'behavior.json').write_text(json.dumps(behavior, indent=2) + '\n', encoding='utf-8')

    scene = dict(
        schema_version=1,
        solver='mujoco',
        control_hz=50,
        substeps=4,
        solver_iterations=50,
        ground_height=0.0,
        bodies=[],
        objects=[
            dict(name=cp_name, pack=f'packs/{p_cp.parent.name}/manifest.json',
                 pack_sha256=hashlib.sha256(p_cp.read_bytes()).hexdigest(),
                 source_root='source', position=[xy[0], xy[1], 0.0], quaternion=[0, 0, 0, 1]),
            dict(name=pt_name, pack=f'packs/{p_pt.parent.name}/manifest.json',
                 pack_sha256=hashlib.sha256(p_pt.read_bytes()).hexdigest(),
                 source_root='source', position=[xy[0], xy[1], part_z_start], quaternion=[0, 0, 0, 1]),
        ],
        robots=[dict(
            name='arm',
            pack=str(PANDA_MANIFEST),
            source_root=str(SOURCE),
            position=[0.0, 0.0, 0.0],
            initial_joints=init_joints,
            initial_ctrl=init_ctrl,
        )],
        behavior='behavior.json',
        camera_rig=dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='closeup', model='pinhole', width=720, height=540,
            intrinsics=dict(fx=680, fy=680, cx=359.5, cy=269.5),
            mount=dict(kind='world', position=cam_eye, quaternion=_look_at(cam_eye, cam_tgt)),
        )]),
    )
    scene_path = out_dir / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    meta = dict(kind=kind, tid=tid, pt_name=pt_name, xy=xy, mouth_z=mouth_z, part_z_mouth=part_z_mouth,
                grip_z_off=grip_z_off, lead=lead, turns=turns, open_ctrl=open_ctrl, close_ctrl=close_ctrl,
                yaw_start=yaw_start, q_start=q_start.tolist(), start_gap=start_gap)
    return scene_path, meta, m, d


def _load_font(size):
    from PIL import ImageFont
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _extract_trace(samples, meta):
    tid = meta['tid']
    lead = meta['lead']
    z_mouth = meta['part_z_mouth']
    pt_name = meta['pt_name']
    bnames = list(samples[0]['body_names'])
    pb = [i for i, b in enumerate(bnames) if b.startswith(pt_name + '/') or b == pt_name][0]
    eng_arr, turns_arr, seat_arr, axial_arr, exp_arr, err_arr, step_arr = [], [], [], [], [], [], []
    for s in samples:
        st = s['object_states']
        eng = float(st[f'{tid}.engaged'])
        turns = float(st[f'{tid}.turns'])
        seat = float(st[f'{tid}.seated'])
        pz = float(np.asarray(s['body_q'])[pb, 2])
        axial = (z_mouth - pz) * 1e3
        exp = turns * lead * 1e3
        eng_arr.append(eng)
        turns_arr.append(turns)
        seat_arr.append(seat)
        axial_arr.append(axial)
        exp_arr.append(exp)
        err_arr.append((axial - exp) if eng > 0.5 else 0.0)
        step_arr.append(int(s['step']))
    return dict(
        step=np.array(step_arr), eng=np.array(eng_arr), turns=np.array(turns_arr),
        seat=np.array(seat_arr), axial=np.array(axial_arr), exp=np.array(exp_arr), err=np.array(err_arr),
    )


def _overlay_video(raw_mp4, out_mp4, samples_path, meta, push_step_range=None):
    import av
    from PIL import Image, ImageDraw
    from ars.base.records.samples import read_samples

    samples = read_samples(samples_path)
    tr = _extract_trace(samples, meta)
    f_title = _load_font(14)
    f_mono = _load_font(13)
    f_sm = _load_font(11)

    in_c = av.open(str(raw_mp4))
    in_s = in_c.streams.video[0]
    frames = [fr.to_image() for fr in in_c.decode(in_s)]
    fps = float(in_s.average_rate) if in_s.average_rate else 25.0
    in_c.close()

    n_fr = len(frames)
    n_smp = len(samples)
    y_max = max(meta['lead'] * meta['turns'] * 1e3 * 1.15, 2.0)
    eng_idx = np.flatnonzero(tr['eng'] > 0.5)
    eng_steady = eng_idx[1:] if len(eng_idx) > 1 else eng_idx
    max_abs_err = float(np.max(np.abs(tr['err'][eng_steady]))) if len(eng_steady) else 0.0

    out_c = av.open(str(out_mp4), mode='w')
    out_s = out_c.add_stream('libx264', rate=int(round(fps)))
    out_s.width, out_s.height = frames[0].size
    out_s.pix_fmt = 'yuv420p'
    out_s.options = {'crf': '18', 'preset': 'fast'}

    for k, img in enumerate(frames):
        idx = min(n_smp - 1, int(round(k * (n_smp - 1) / max(1, n_fr - 1))))
        rgba = img.convert('RGBA')
        ov = Image.new('RGBA', rgba.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        step_now = int(tr['step'][idx])
        eng = tr['eng'][idx] > 0.5
        seat = tr['seat'][idx] > 0.5
        turns = float(tr['turns'][idx])
        ax_mm = float(tr['axial'][idx])
        ex_mm = float(tr['exp'][idx])
        er_mm = float(tr['err'][idx])
        pushing = push_step_range is not None and (push_step_range[0] <= step_now <= push_step_range[1])

        # Top-left HUD (below ars video's 22 px top bar)
        dr.rounded_rectangle([10, 26, 398, 108], radius=8, fill=(14, 18, 26, 210), outline=(80, 95, 115, 220), width=1)
        if pushing:
            badge, bcol = 'STRAIGHT-DOWN PUSH (NO TURN)', (235, 140, 35, 255)
        elif seat:
            badge, bcol = 'SEATED', (46, 185, 105, 255)
        elif eng:
            badge, bcol = 'ENGAGED', (45, 165, 225, 255)
        else:
            badge, bcol = 'FREE', (110, 120, 135, 255)
        dr.text((20, 33), meta['kind'], fill=(240, 245, 252, 255), font=f_title)
        bw = dr.textlength(badge, font=f_sm) + 14
        dr.rounded_rectangle([390 - bw, 31, 390, 49], radius=4, fill=bcol)
        dr.text((390 - bw + 7, 33), badge, fill=(10, 14, 20, 255), font=f_sm)

        dr.text((20, 54), f"turns: {turns:5.3f} / {meta['turns']:.1f}   lead: {meta['lead']*1e3:.1f} mm/turn",
                fill=(215, 224, 235, 255), font=f_mono)
        if eng:
            ec = (85, 235, 145, 255) if abs(er_mm) < 0.20 else (255, 95, 95, 255)
            dr.text((20, 72), f"axial_dz: {ax_mm:+5.2f} mm   lead*turns: {ex_mm:+5.2f} mm",
                    fill=(105, 225, 255, 255), font=f_mono)
            dr.text((20, 89), f"helix err: {er_mm:+5.3f} mm   (max |err| {max_abs_err:.3f} mm)",
                    fill=ec, font=f_sm)
        else:
            dr.text((20, 72), f"mouth offset: {-ax_mm:+5.2f} mm  (free rigid body)",
                    fill=(185, 195, 210, 255), font=f_mono)
            dr.text((20, 89), "awaiting coaxial twist at mouth", fill=(150, 160, 175, 255), font=f_sm)

        # Top-right live plot: axial_dz (cyan) vs lead*turns (gold)
        W = rgba.size[0]
        px0, py0, px1, py1 = W - 252, 26, W - 10, 134
        dr.rounded_rectangle([px0, py0, px1, py1], radius=8, fill=(14, 18, 26, 210), outline=(80, 95, 115, 220), width=1)
        dr.text((px0 + 8, py0 + 5), 'axial_dz (cyan) vs lead*t (gold)', fill=(220, 228, 238, 255), font=f_sm)
        gx0, gy0, gx1, gy1 = px0 + 30, py0 + 24, px1 - 10, py1 - 14
        dr.rectangle([gx0, gy0, gx1, gy1], outline=(70, 82, 98, 220), width=1)
        dr.text((px0 + 5, gy0 - 3), f'{y_max:.0f}', fill=(160, 170, 185, 255), font=f_sm)
        dr.text((px0 + 12, gy1 - 8), '0', fill=(160, 170, 185, 255), font=f_sm)

        def pt(i_s, val):
            x = gx0 + (gx1 - gx0) * (i_s / max(1, n_smp - 1))
            y = gy1 - (gy1 - gy0) * max(0.0, min(1.0, val / y_max))
            return (x, y)

        if idx >= 1:
            # Draw only engaged segment points cleanly
            pts_ax, pts_ex = [], []
            for j in range(0, idx + 1, max(1, n_smp // 180)):
                if tr['eng'][j] > 0.5:
                    pts_ax.append(pt(j, tr['axial'][j]))
                    pts_ex.append(pt(j, tr['exp'][j]))
            if tr['eng'][idx] > 0.5:
                pts_ax.append(pt(idx, tr['axial'][idx]))
                pts_ex.append(pt(idx, tr['exp'][idx]))
            if len(pts_ax) >= 2:
                dr.line(pts_ax, fill=(60, 220, 255, 255), width=3)
                for j in range(0, len(pts_ex) - 1, 2):
                    dr.line([pts_ex[j], pts_ex[j + 1]], fill=(255, 200, 65, 255), width=2)
        if push_step_range is not None:
            p0 = int(np.searchsorted(tr['step'], push_step_range[0]))
            p1 = int(np.searchsorted(tr['step'], push_step_range[1]))
            sx0 = gx0 + (gx1 - gx0) * (p0 / max(1, n_smp - 1))
            sx1 = gx0 + (gx1 - gx0) * (p1 / max(1, n_smp - 1))
            dr.rectangle([sx0, gy0 + 1, sx1, gy1 - 1], fill=(235, 140, 35, 50))

        comp = Image.alpha_composite(rgba, ov).convert('RGB')
        vf = av.VideoFrame.from_image(comp)
        for pkt in out_s.encode(vf):
            out_c.mux(pkt)

    for pkt in out_s.encode():
        out_c.mux(pkt)
    out_c.close()
    return dict(max_abs_err_mm=round(max_abs_err, 4))


def run_example(kind, out_root, video_dir, device, cache_dir, render=True):
    ex_dir = out_root / kind
    scene_path, meta, m, d = build_example(kind, ex_dir, MESH_DIR, cache_dir)

    from ars.base.project.loading import load_project
    from ars.base.records.samples import write_samples
    from ars.world.physics.control.stack import ControlStack
    from ars.world.scene.compiler import compile_scene

    cfg, _ = load_project(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=(device != 'cpu'), cache=cache_dir)
    xy = meta['xy']
    tid = meta['tid']
    open_c, close_c = meta['open_ctrl'], meta['close_ctrl']
    lead = meta['lead']
    part_z_mouth, grip_z_off = meta['part_z_mouth'], meta['grip_z_off']
    samples = [ex.snapshot()]
    every = 2
    step_i = 0

    def step_cmd(q7, grip, n=1):
        nonlocal step_i
        vals = {f'actuator{i+1}': float(q7[i]) for i in range(7)}
        vals['actuator8'] = float(grip)
        ex.robots.set_actuator_controls('arm', vals)
        for _ in range(n):
            ex.step(1)
            step_i += 1
            if step_i % every == 0:
                samples.append(ex.snapshot())

    ramps = ControlStack.of(ex)
    hz = cfg.control_hz

    def n_steps(q7, grip, n):
        """At least n steps, more when the joint speed limits need them, so a straight path stays straight."""
        goal = {f'actuator{i+1}': float(q7[i]) for i in range(7)}
        return max(n, math.ceil(ramps.seconds_to('arm', {**goal, 'actuator8': float(grip)}) * hz))

    def arrive(q7, grip, limit_s=2.0):
        """Hold a command until the arm and the fingers have received all of it."""
        for _ in range(round(limit_s * hz)):
            step_cmd(q7, grip)
            if not ramps.joints('arm').moving():
                break

    q_cur = np.array(meta['q_start'], dtype=np.float64)
    yaw_hi, yaw_lo = 1.0, -1.0  # 2.0 rad (~115 deg) clockwise twist per stroke
    stroke_rad = yaw_hi - yaw_lo
    ramp_steps = int(abs(open_c - close_c) / 1.1) + 15
    push_step_range = None
    push_metrics = None

    def stroke_end(z):
        """Arm joints at the end of a twist from height z; the next IK still starts from the present pose."""
        qpos = d.qpos.copy()
        q7 = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z - (stroke_rad / (2.0 * math.pi)) * lead]), yaw=yaw_lo)
        d.qpos[:] = qpos
        return q7

    # Phase 0: firm grasp & lower loose part straight down into the thread mouth
    step_cmd(q_cur, close_c, n=12)
    arrive(q_cur, close_c)
    z_mouth_tcp = part_z_mouth + grip_z_off
    q_mouth = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_mouth_tcp]), yaw=yaw_hi)
    n = n_steps(q_mouth, close_c, 28)
    for k in range(n):
        w = (k + 1) / n
        step_cmd((1 - w) * q_cur + w * q_mouth, close_c)
    q_cur = q_mouth

    if kind == 'nut-push-no-turn':
        # Engage nut cleanly by ~0.3 turns
        q_end = stroke_end(z_mouth_tcp)
        n = n_steps(q_end, close_c, 55)
        for k in range(n):
            w = (k + 1) / n
            yaw_k = yaw_hi - stroke_rad * w
            z_k = z_mouth_tcp - (stroke_rad * w / (2.0 * math.pi)) * lead
            q_k = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_k]), yaw=yaw_k)
            step_cmd(q_k, close_c)
            q_cur = q_k
        # Release nut cleanly, lift up, close fingers into solid flat pusher, press straight down WITHOUT turning
        arrive(q_cur, close_c)
        step_cmd(q_cur, open_c, n=ramp_steps)
        arrive(q_cur, open_c)
        z_engaged_tcp = z_mouth_tcp - ex.object_states()[f'{tid}.turns'] * lead
        q_up = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_engaged_tcp + 0.055]), yaw=yaw_lo)
        n = n_steps(q_up, open_c, 22)
        for k in range(n):
            w = (k + 1) / n
            step_cmd((1 - w) * q_cur + w * q_up, open_c)
        q_cur = q_up
        # Close fingers completely into a flat pusher
        arrive(q_cur, open_c)
        step_cmd(q_cur, 0.0, n=int(open_c / 1.1) + 20)
        arrive(q_cur, 0.0)
        # Descend straight onto top of the nut and press firmly (-16 mm plunge past top contact) without turning!
        pb = [i for i, b in enumerate(ex.model.body_label) if b.startswith('nut/')][0]
        z_before = float(ex.state_0.body_q.numpy()[pb, 2])
        t_before = float(ex.object_states()[f'{tid}.turns'])
        push_start = step_i
        q_press = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_engaged_tcp - 0.008]), yaw=yaw_lo)
        max_push_dz = 0.0
        max_push_dt = 0.0
        n = n_steps(q_press, 0.0, 45)
        for k in range(n):
            w = (k + 1) / n
            step_cmd((1 - w) * q_cur + w * q_press, 0.0)
            dz = abs(float(ex.state_0.body_q.numpy()[pb, 2]) - z_before)
            dt = abs(float(ex.object_states()[f'{tid}.turns']) - t_before)
            max_push_dz = max(max_push_dz, dz)
            max_push_dt = max(max_push_dt, dt)
        q_cur = q_press
        for _ in range(55):
            step_cmd(q_cur, 0.0)
            dz = abs(float(ex.state_0.body_q.numpy()[pb, 2]) - z_before)
            dt = abs(float(ex.object_states()[f'{tid}.turns']) - t_before)
            max_push_dz = max(max_push_dz, dz)
            max_push_dt = max(max_push_dt, dt)
        push_end = step_i
        push_step_range = (push_start, push_end)
        push_metrics = dict(max_push_dz_mm=round(max_push_dz * 1e3, 4), max_push_dturns=round(max_push_dt, 6))
        # Lift back up to confirm nut stayed put
        q_retract = _solve_panda_ik(m, d, np.array([xy[0] - 0.06, xy[1] + 0.06, z_mouth_tcp + 0.12]), yaw=0.0)
        n = n_steps(q_retract, 0.0, 28)
        for k in range(n):
            w = (k + 1) / n
            step_cmd((1 - w) * q_cur + w * q_retract, 0.0)
        step_cmd(q_retract, 0.0, n=30)
    else:
        # Phase 1: regrip twist cycles until seated
        max_strokes = 9
        for s_idx in range(max_strokes):
            st = ex.object_states()
            if st[f'{tid}.seated'] >= 0.5:
                break
            t_now = st[f'{tid}.turns']
            z_cur = z_mouth_tcp - t_now * lead
            if s_idx > 0:
                q_grasp = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_cur]), yaw=yaw_hi)
                n = n_steps(q_grasp, open_c, 22)
                for k in range(n):
                    w = (k + 1) / n
                    step_cmd((1 - w) * q_cur + w * q_grasp, open_c)
                q_cur = q_grasp
                arrive(q_cur, open_c)
                step_cmd(q_cur, close_c, n=ramp_steps)
                arrive(q_cur, close_c)

            q_end = stroke_end(z_cur)
            n = n_steps(q_end, close_c, 55)
            for k in range(n):
                w = (k + 1) / n
                yaw_k = yaw_hi - stroke_rad * w
                z_k = z_cur - (stroke_rad * w / (2.0 * math.pi)) * lead
                q_k = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_k]), yaw=yaw_k)
                step_cmd(q_k, close_c)
                q_cur = q_k
                if ex.object_states()[f'{tid}.seated'] >= 0.5:
                    break

            arrive(q_cur, close_c)
            step_cmd(q_cur, open_c, n=ramp_steps)
            arrive(q_cur, open_c)
            q_up = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_cur + 0.065]), yaw=yaw_k)
            n = n_steps(q_up, open_c, 20)
            for k in range(n):
                w = (k + 1) / n
                step_cmd((1 - w) * q_cur + w * q_up, open_c)
            q_cur = q_up
            if ex.object_states()[f'{tid}.seated'] >= 0.5:
                break
            q_rew = _solve_panda_ik(m, d, np.array([xy[0], xy[1], z_cur + 0.065]), yaw=yaw_hi)
            n = n_steps(q_rew, open_c, 22)
            for k in range(n):
                w = (k + 1) / n
                step_cmd((1 - w) * q_cur + w * q_rew, open_c)
            q_cur = q_rew

        # Phase 2: retract arm back & hold for hero view of seated part
        q_retract = _solve_panda_ik(m, d, np.array([xy[0] - 0.08, xy[1] + 0.08, z_mouth_tcp + 0.14]), yaw=0.0)
        n = n_steps(q_retract, open_c, 25)
        for k in range(n):
            w = (k + 1) / n
            step_cmd((1 - w) * q_cur + w * q_retract, open_c)
        step_cmd(q_retract, open_c, n=35)

    final_state = ex.object_states()
    samples_path = ex_dir / 'episode-samples.npz'
    write_samples(samples_path, samples)
    ex.close()

    from ars.base.records.samples import read_samples
    tr = _extract_trace(read_samples(samples_path), meta)
    eng_idx = np.flatnonzero(tr['eng'] > 0.5)
    max_err_mm = float(np.max(np.abs(tr['err'][eng_idx]))) if len(eng_idx) else 0.0
    result = dict(example=kind, steps=step_i, frames=len(samples), object_states=final_state,
                  max_helix_err_mm=round(max_err_mm, 4), samples=str(samples_path))
    if push_metrics is not None:
        result['push_metrics'] = push_metrics
    if render and video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = ex_dir / f'{kind}-raw.mp4'
        mp4 = video_dir / f'{kind}.mp4'
        subprocess.run([
            sys.executable, '-m', 'ars', 'video', str(samples_path),
            '--scene', str(scene_path), '--out', str(raw_mp4),
            '--renderer', 'nyx_fast', '--camera', 'closeup',
            '--height', '540', '--fps', '25', '--speed', '3', '--device', device,
        ], check=True)
        _overlay_video(raw_mp4, mp4, samples_path, meta, push_step_range=push_step_range)
        result['video'] = str(mp4)
    print(json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('example', choices=(*ALL_KINDS, 'all'), default='all', nargs='?')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--video-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--no-video', action='store_true')
    args = p.parse_args()
    cache_dir = Path(os.environ.get('ARS_CACHE_ROOT', str(args.out / 'cache')))
    kinds = ALL_KINDS if args.example == 'all' else (args.example,)
    for k in kinds:
        run_example(k, args.out, None if args.no_video else (args.video_dir or args.out / 'videos'),
                    args.device, cache_dir, render=not args.no_video)


if __name__ == '__main__':
    main()

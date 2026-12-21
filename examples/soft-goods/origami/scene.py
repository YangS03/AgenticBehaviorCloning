"""Origami paper folding scene (Franka Panda + Blender craft workbench & 4-DOF brass straightedge + 90 gsm paper).

Uses ARS framework cloth_uipc directly: calibrated paper_90gsm preset (StrainPlasticDiscreteShellBending,
30x30 alternating grid so halves and thirds sit on exact mesh lines), two-sided look (vermilion washi front +
cream fibrous back), contact+friction only, no welding or pinning.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

from ars.world.assets.sources import digest

HERE = Path(__file__).resolve().parent
TOP = 0.75
# Origami craft mat deck: 0.210 x 0.320 m so a 0.20 x 0.20 m sheet centered at (0, 0) has clean pickup overhangs:
#   +X overhang [+0.072, +0.100] = 28 mm (Fold 1 / Z-fold valley),
#   +Y overhang [+0.065, +0.100] = 35 mm (Fold 2 quarter),
#   -X overhang [-0.1667, -0.138] = 28.7 mm after 1/3 valley fold (Z-fold mountain).
TABLE_CENTER = (-0.018, -0.065)
TABLE_HALF = (0.092, 0.117, 0.025)
TABLE_XMIN = TABLE_CENTER[0] - TABLE_HALF[0]  # -0.110 (36 mm -X overhang for Z2 top flap; 0 before Z1)
TABLE_XMAX = TABLE_CENTER[0] + TABLE_HALF[0]  # +0.074 (26 mm +X overhang for Fold 1 / Z1)
TABLE_YMAX = TABLE_CENTER[1] + TABLE_HALF[1]  # +0.052 (48 mm +Y overhang for Fold 2; YMIN = -0.182 supports Z-fold)


def _write_pack(root: Path, pack_id: str, subdir: str, xml_text: str, mesh_files: list[Path]):
    if root.exists():
        shutil.rmtree(root)
    src = root / subdir
    src.mkdir(parents=True)
    files = {}
    for mf in mesh_files:
        dst = src / mf.name
        shutil.copy2(mf, dst)
        files[f'{subdir}/{mf.name}'] = digest(dst)
    xml = src / 'model.xml'
    xml.write_text(xml_text, encoding='utf-8')
    files[f'{subdir}/model.xml'] = digest(xml)
    semantics = root / 'semantics.json'
    semantics.write_text('{}', encoding='utf-8')
    (root / 'provenance.json').write_text(json.dumps(dict(schema='ars.robot-provenance.v1', files=files)), encoding='utf-8')
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(
        schema_version=2, id=pack_id, source='local_robot',
        entry=f'{subdir}/model.xml', semantics='semantics.json', semantics_sha256=digest(semantics),
    )), encoding='utf-8')
    return manifest


def make_craft_table(root: Path, *, friction: float = 1.8, center=TABLE_CENTER, half=TABLE_HALF) -> dict:
    """Blender-authored oak craft workbench with beveled self-healing cutting mat deck (top at z = TOP)."""
    cx, cy = center
    hx, hy, hz = half
    sx, sy = (2 * hx) / 0.45, (2 * hy) / 0.45
    xml = (
        '<mujoco model="origami_craft_table">'
        '<asset>'
        f'  <mesh name="mat_deck_mesh" file="cutting_mat_deck.obj" scale="{sx:.5f} {sy:.5f} 1.0"/>'
        f'  <mesh name="oak_frame_mesh" file="craft_table_frame.obj" scale="{sx:.5f} {sy:.5f} 1.0"/>'
        '</asset>'
        '<worldbody>'
        f'  <body name="table" pos="{cx} {cy} {TOP}">'
        '    <geom name="mat_visual" type="mesh" mesh="mat_deck_mesh" contype="0" conaffinity="0" group="1" rgba="0.16 0.36 0.30 1"/>'
        '    <geom name="oak_frame" type="mesh" mesh="oak_frame_mesh" contype="0" conaffinity="0" group="1" rgba="0.52 0.34 0.18 1"/>'
        f'    <geom name="top" type="box" size="{hx} {hy} {hz}" pos="0 0 {-hz}" mass="50" group="3" '
        f'      friction="{friction} .005 .0001" rgba="0.16 0.36 0.30 0"/>'
        '  </body>'
        '</worldbody>'
        '</mujoco>'
    )
    manifest = _write_pack(
        root, 'origami-craft-table', 'table', xml,
        [HERE / 'meshes/cutting_mat_deck.obj', HERE / 'meshes/craft_table_frame.obj'],
    )
    return dict(name='table', pack=str(manifest), pack_sha256=digest(manifest),
                source_root=str(root), position=[0, 0, 0])


def make_straightedge(root: Path, *, initial_pose: tuple[float, float, float, float] = (-0.014, 0.0, 0.06, math.pi / 2), ruler_half_z: float = 0.004, kp: float = 800.0, friction: float = 0.12) -> dict:
    """Blender-authored full-width (0.22 m) beveled brass drafting straightedge on a 4-DOF (X, Y, Z, yaw) rig.

    press_z = bottom clearance above TOP [m]; yaw = 0 aligns bar along X, yaw = pi/2 aligns bar along Y.
    Contact+friction only (mu = 0.12 polished brass on paper, > 0.10 to stay clear of KG-CLOTH-008)."""
    ix, iy, iz, iyaw = initial_pose
    xml = (
        '<mujoco model="brass_straightedge">'
        '<compiler angle="radian"/>'
        '<asset>'
        f'  <mesh name="straightedge_mesh" file="straightedge.obj" scale="1.0 {0.75 if ruler_half_z < 0.002 else 0.833} {ruler_half_z / 0.004:.3f}"/>'
        '</asset>'
        '<worldbody>'
        f'  <body name="rail_x" pos="0 0 {TOP + ruler_half_z}">'
        '    <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '    <joint name="press_x" type="slide" axis="1 0 0" range="-0.40 0.30" damping="2"/>'
        '    <body name="rail_y" pos="0 0 0">'
        '      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '      <joint name="press_y" type="slide" axis="0 1 0" range="-0.30 0.30" damping="2"/>'
        '      <body name="rail_z" pos="0 0 0">'
        '        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '        <joint name="press_z" type="slide" axis="0 0 1" range="-0.004 0.25" damping="2"/>'
        '        <body name="bar" pos="0 0 0">'
        '          <joint name="press_yaw" type="hinge" axis="0 0 1" range="-3.2 3.2" damping="1"/>'
        '          <geom name="ruler_visual" type="mesh" mesh="straightedge_mesh" contype="0" conaffinity="0" group="1" rgba="0.76 0.62 0.28 1"/>'
        f'          <geom name="ruler" type="box" size="0.110 {0.009 if ruler_half_z < 0.002 else 0.010} {ruler_half_z}" mass="0.20" group="3" '
        f'            friction="{friction:.2f} 0.005 0.0001" rgba="0.76 0.62 0.28 0"/>'
        '        </body>'
        '      </body>'
        '    </body>'
        '  </body>'
        '</worldbody>'
        '<actuator>'
        f'  <position name="act_x" joint="press_x" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        f'  <position name="act_y" joint="press_y" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        f'  <position name="act_z" joint="press_z" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        '  <position name="act_yaw" joint="press_yaw" kp="200" kv="12" forcerange="-20 20"/>'
        '</actuator>'
        '</mujoco>'
    )
    manifest = _write_pack(root, 'origami-straightedge', 'straightedge', xml, [HERE / 'meshes/straightedge.obj'])
    return dict(
        name='presser', pack=str(manifest), source_root=str(root), position=[0, 0, 0],
        initial_joints=dict(press_x=ix, press_y=iy, press_z=iz, press_yaw=iyaw),
        initial_ctrl=dict(act_x=ix, act_y=iy, act_z=iz, act_yaw=iyaw),
    )



def make_lifter(root: Path, *, initial_pose: tuple[float, float, float, float, float] = (-0.04, 0.36, -0.14, 0.0, 0.0), kp: float = 800.0) -> dict:
    """Thin beveled satin-brass origami folding blade on a 5-DOF (X, Y, Z, yaw, pitch) rig for lifting
    the doubled 2-layer half-sheet uniformly across both the folded spine and open edges (contact+friction only)."""
    ix, iy, iz, iyaw, ipitch = initial_pose
    xml = (
        '<mujoco model="brass_folder_blade">'
        '<compiler angle="radian"/>'
        '<worldbody>'
        f'  <body name="lx" pos="0 0 {TOP}">'
        '    <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '    <joint name="lift_x" type="slide" axis="1 0 0" range="-0.40 0.30" damping="2"/>'
        '    <body name="ly" pos="0 0 0">'
        '      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '      <joint name="lift_y" type="slide" axis="0 1 0" range="-0.30 0.40" damping="2"/>'
        '      <body name="lz" pos="0 0 0">'
        '        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '        <joint name="lift_z" type="slide" axis="0 0 1" range="-0.15 0.25" damping="2"/>'
        '        <body name="lyaw" pos="0 0 0">'
        '          <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        '          <joint name="lift_yaw" type="hinge" axis="0 0 1" range="-3.2 3.2" damping="1"/>'
        '          <body name="blade" pos="0 0 0">'
        '            <joint name="lift_pitch" type="hinge" axis="1 0 0" range="-0.3 3.4" damping="1.5"/>'
        '            <geom name="blade_geom" type="box" size="0.095 0.054 0.0050" pos="0 0.058 -0.0072" mass="0.15" '
        '              friction="0.15 0.005 0.0001" rgba="0.72 0.56 0.24 1"/>'
        '          </body>'
        '        </body>'
        '      </body>'
        '    </body>'
        '  </body>'
        '</worldbody>'
        '<actuator>'
        f'  <position name="l_x" joint="lift_x" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        f'  <position name="l_y" joint="lift_y" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        f'  <position name="l_z" joint="lift_z" kp="{kp:.0f}" kv="{max(28.0, kp*0.02):.0f}" forcerange="{-max(100.0, kp*0.0625):.0f} {max(100.0, kp*0.0625):.0f}"/>'
        '  <position name="l_yaw" joint="lift_yaw" kp="200" kv="12" forcerange="-20 20"/>'
        f'  <position name="l_pitch" joint="lift_pitch" kp="{max(200.0, kp*0.2):.0f}" kv="{max(12.0, kp*0.0075):.0f}" forcerange="{-max(30.0, kp*0.02):.0f} {max(30.0, kp*0.02):.0f}"/>'
        '</actuator>'
        '</mujoco>'
    )
    manifest = _write_pack(root, 'origami-lifter', 'lifter', xml, [])
    return dict(
        name='lifter', pack=str(manifest), source_root=str(root), position=[0, 0, 0],
        initial_joints=dict(lift_x=ix, lift_y=iy, lift_z=iz, lift_yaw=iyaw, lift_pitch=ipitch),
        initial_ctrl=dict(l_x=ix, l_y=iy, l_z=iz, l_yaw=iyaw, l_pitch=ipitch),
    )


def build_scene(repo_root: Path, work_dir: Path, *, robot_initial_joints: dict | None = None,
                robot_initial_ctrl: dict | None = None,
                size: float = 0.20, cells: int = 30, gsm: float = 90.0, plastic: bool = True,
                tolerance: str = 'tight', d_hat: float = 0.0008, triangulation: str = 'alternating',
                presser_pose: tuple[float, float, float, float] = (-0.014, 0.0, 0.06, math.pi / 2),
                table_center=TABLE_CENTER, table_half=TABLE_HALF, include_lifter: bool = False, ruler_half_z: float = 0.004,
                paper_thickness: float | None = None, tool_kp: float = 800.0, proxy_stiffness: float = 2000.0, ruler_friction: float = 0.12, creases: list[dict] | None = None) -> dict:
    """Return a SceneConfig-ready dict for the origami craft bench + Franka Panda + two-sided paper sheet."""
    table = make_craft_table(work_dir / 'table', friction=1.8, center=table_center, half=table_half)
    presser = make_straightedge(work_dir / 'straightedge', initial_pose=presser_pose, ruler_half_z=ruler_half_z, kp=tool_kp, friction=ruler_friction)
    panda_manifest = repo_root / 'content/robots/arms/franka-panda/manifest.json'
    menagerie = repo_root / 'third_party/mujoco_menagerie'
    robot = dict(
        name='arm', pack=str(panda_manifest),
        source_root=str(menagerie), position=[0.38, 0.44, 0.55], speed_fraction=1.0,
    )
    if robot_initial_joints:
        robot['initial_joints'] = dict(robot_initial_joints)
    if robot_initial_ctrl:
        robot['initial_ctrl'] = dict(robot_initial_ctrl)

    z_sheet = TOP + (paper_thickness + d_hat + 0.0002 if paper_thickness is not None else 0.0004 + 0.0005)
    paper = dict(
        name='paper',
        preset='paper_90gsm',
        gsm=gsm,
        **({'thickness': paper_thickness} if paper_thickness is not None else {}),
        position=[-0.5 * size, -0.5 * size, z_sheet],
        size=[size, size],
        cells=[cells, cells],
        triangulation=triangulation,
        color=[0.80, 0.17, 0.14],
        back_color=[0.95, 0.93, 0.88],
    )
    if creases:
        paper['creases'] = creases
    if not plastic:
        paper['plastic_bending'] = None

    return dict(
        schema_version=1,
        bodies=[],
        objects=[table],
        robots=[robot, presser, *([make_lifter(work_dir / "lifter", kp=tool_kp)] if include_lifter else [])],
        solver='mujoco',
        control_hz=120,
        substeps=4,
        solver_iterations=100,
        ground_height=0.0,
        cloth_uipc=dict(
            cloths=[paper],
            colliders=[
                dict(body='table/table', friction=1.8),
                dict(body='arm/left_finger', friction=1.0),
                dict(body='arm/right_finger', friction=1.0),
                dict(body='presser/bar', friction=ruler_friction),
                *([dict(body='lifter/blade', friction=0.15)] if include_lifter else []),
            ],
            cloth_friction=0.30,
            d_hat=d_hat,
            proxy_stiffness=proxy_stiffness,
            max_dt=1.0 / 120.0,
            tolerance=tolerance,
        ),
    )


def fold_goals(size: float = 0.20) -> dict:
    """Strict framework Goal specifications requiring angle, straight line position, edge/corner alignment,
    per-panel & stack flatness, median & max layer count, and rectangular folded outline."""
    mid = 0.5 * size
    t1, t2 = size / 3.0, 2.0 * size / 3.0
    l_x = [[mid, 0.0, 0.0], [mid, size, 0.0]]
    l_y = [[0.0, mid, 0.0], [size, mid, 0.0]]
    l_z1 = [[t1, 0.0, 0.0], [t1, size, 0.0]]
    l_z2 = [[t2, 0.0, 0.0], [t2, size, 0.0]]

    fold1 = dict(kind='all', of=[
        dict(kind='crease_angle', subject='paper', other='valley', points=l_x, lower=2.6, upper=3.15),
        dict(kind='fold_line_error', subject='paper', points=l_x, frame='rest', other='valley', lower=0.0, upper=0.012),
        dict(kind='fold_alignment', subject='paper', points=l_x, stat='max', lower=0.0, upper=0.016),
        dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0.0, upper=0.012),
        dict(kind='sheet_flatness', subject='paper', stat='height', lower=0.0, upper=0.015),
        dict(kind='sheet_layers', subject='paper', stat='median', lower=2, upper=2),
        dict(kind='sheet_layers', subject='paper', stat='max', lower=2, upper=2),
        dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=0.88, upper=1.0),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=0, lower=size - 0.012, upper=size + 0.012),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=1, lower=mid - 0.012, upper=mid + 0.014),
    ])

    fold2 = dict(kind='all', of=[
        dict(kind='crease_angle', subject='paper', points=l_x, lower=2.5, upper=3.15),
        dict(kind='crease_angle', subject='paper', points=l_y, lower=2.5, upper=3.15),
        dict(kind='fold_line_error', subject='paper', points=l_x, frame='rest', lower=0.0, upper=0.015),
        dict(kind='fold_line_error', subject='paper', points=l_y, frame='rest', lower=0.0, upper=0.015),
        dict(kind='fold_alignment', subject='paper', points=l_x, stat='max', lower=0.0, upper=0.018),
        dict(kind='fold_alignment', subject='paper', points=l_y, stat='max', lower=0.0, upper=0.018),
        dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0.0, upper=0.014),
        dict(kind='sheet_flatness', subject='paper', stat='height', lower=0.0, upper=0.018),
        dict(kind='sheet_layers', subject='paper', stat='median', lower=4, upper=4),
        dict(kind='sheet_layers', subject='paper', stat='max', lower=4, upper=4),
        dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=0.85, upper=1.0),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=0, lower=mid - 0.012, upper=mid + 0.016),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=1, lower=mid - 0.012, upper=mid + 0.016),
    ])

    zfold = dict(kind='all', of=[
        dict(kind='crease_angle', subject='paper', other='valley', points=l_z1, lower=2.5, upper=3.15),
        dict(kind='crease_angle', subject='paper', other='mountain', points=l_z2, lower=2.5, upper=3.15),
        dict(kind='fold_line_error', subject='paper', points=l_z1, frame='rest', other='valley', lower=0.0, upper=0.015),
        dict(kind='fold_line_error', subject='paper', points=l_z2, frame='rest', other='mountain', lower=0.0, upper=0.015),
        dict(kind='fold_alignment', subject='paper', points=l_z1, stat='max', lower=0.0, upper=0.018),
        dict(kind='fold_alignment', subject='paper', points=l_z2, stat='max', lower=0.0, upper=0.018),
        dict(kind='sheet_flatness', subject='paper', stat='panel', lower=0.0, upper=0.014),
        dict(kind='sheet_flatness', subject='paper', stat='height', lower=0.0, upper=0.018),
        dict(kind='sheet_layers', subject='paper', stat='median', lower=3, upper=3),
        dict(kind='sheet_layers', subject='paper', stat='max', lower=3, upper=3),
        dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=0.85, upper=1.0),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=0, lower=size - 0.012, upper=size + 0.012),
        dict(kind='sheet_outline', subject='paper', stat='extent', index=1, lower=t1 - 0.010, upper=t1 + 0.014),
    ])
    return dict(fold1=fold1, fold2=fold2, zfold=zfold)

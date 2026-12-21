"""Bimanual pen-writing, letter-fold in thirds, accidental water spill, wet crumple & bin scene.

Set in a warm walnut study corner (hardwood plank floor, plaster walls, recessed daylight window,
bookcase & open bookshelf with hardcover books, emerald banker's desk lamp, brass clock, notebooks,
framed print, potted plant, glazed ceramic pen holder, floor-standing office wastebasket, and
walnut-and-leather writing desk box). All visible geometry uses real meshes from the internal asset
library (SimReady CC-BY-4.0, USDCraft Apache-2.0), CC0 PBR textures, and Blender 4.5 modeling.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ars.world.assets.sources import digest

HERE = Path(__file__).resolve().parent


def find_menagerie(repo_root: Path) -> Path:
    local = repo_root / 'third_party/mujoco_menagerie'
    if (local / '.git').exists():
        return local
    git_file = repo_root / '.git'
    if git_file.is_file():
        txt = git_file.read_text(encoding='utf-8').strip()
        if txt.startswith('gitdir:'):
            gdir = Path(txt.split(':', 1)[1].strip())
            cand = gdir.parents[2] / 'third_party/mujoco_menagerie'
            if (cand / '.git').exists():
                return cand
    return local


DESK_TOP = 0.740     # Walnut writing desk top surface [m] (real desk height, legs flush on z=0 floor)
TOP = 0.860          # Walnut & leather writing box top surface [m] (120 mm above desk -> horizontal fold clearance)
ARM_Z = 0.660        # Franka Panda base height on floor pedestals [m]
ARM_X = 0.600        # Left/right Panda arm X offset outside desk wings [m]
ARM_Y = -0.040       # Panda arm base Y [m]

SHEET_W = 0.210      # ISO A5 landscape X extent [m]: thirds at u = 0.070 (x = -0.035) and u = 0.140 (x = +0.035)
SHEET_H = 0.148      # ISO A5 landscape Y extent [m] (210 x 148 mm real letter paper)
BLOTTER_HALF = (0.080, 0.200, 0.0600)
BLOTTER_CENTER = (0.0, 0.085)
WRITE_BOX = (0.14, 0.24, 0.86, 0.76)   # Where "ARS" goes on the sheet, in normalized sheet coordinates

MUG_POS = (0.015, 0.185, TOP + 0.001)                # Crimson ceramic mug on writing box behind A5 letter
PEN_CUP_POS = (0.315, -0.095, DESK_TOP)              # Glazed pen holder cup on front-right desk (clear of A5 & Acts 2-5)
PEN_CUP_FLOOR_Z = DESK_TOP + 0.006                   # Cup interior floor Z [m]
PEN_TIP_LOCAL_Z = -0.076                             # Pen nib tip in pen local frame [m]
PEN_START = (PEN_CUP_POS[0], PEN_CUP_POS[1], PEN_CUP_FLOOR_Z - PEN_TIP_LOCAL_Z + 0.002)
KNOB_Y = -0.090                                      # South grip knob on 180 mm brass ruler
RULER_START = (0.215, 0.165, DESK_TOP + 0.0028)      # Brass ruler resting on right-back desk, clear of A5 & fold-2 corridor
BIN_POS = (0.260, -0.320, 0.0)                       # Floor-standing office wastebasket flush on z=0 hardwood floor
BIN_RIM_Z = 0.440                                    # Top open rim of floor-standing wastebasket [m]


def _pack_obj(name: str, pack_dir: Path, pos, quat=(0.0, 0.0, 0.0, 1.0), *, rel_base: Path | None = None) -> dict:
    manifest = pack_dir / 'manifest.json'
    pack_str = (manifest.relative_to(rel_base).as_posix() if rel_base is not None else str(manifest.resolve()))
    src_str = (pack_dir.relative_to(rel_base).as_posix() if rel_base is not None else str(pack_dir.resolve()))
    return dict(
        name=name,
        pack=pack_str,
        pack_sha256=digest(manifest),
        source_root=src_str,
        position=list(pos),
        quaternion=list(quat),
    )


def study_lighting(repo_root: Path, *, rel_base: Path | None = None) -> dict:
    hdr_path = repo_root / 'content/environments/small_empty_room_1_2k.hdr'
    hdr_str = (Path('../../../content/environments/small_empty_room_1_2k.hdr').as_posix()
               if rel_base is not None else str(hdr_path.resolve()))
    return dict(
        key_light=False,
        lights=[
            # Warm tungsten pool from below the emerald banker's desk lamp shade onto the paper & blotter
            dict(type='spot', position=[-0.205, 0.220, DESK_TOP + 0.250], direction=[0.32, -0.26, -0.91],
                 inner_deg=32.0, outer_deg=62.0, range=2.8,
                 color=[1.0, 0.78, 0.45], intensity_cd=9.0),
            # Soft morning daylight entering through the left casement window (clear of left wall trim)
            dict(type='point', position=[-0.88, 0.25, 1.48], range=6.5,
                 color=[0.90, 0.96, 1.0], intensity_cd=24.0),
            # Gentle warm overhead room bounce so desk, arms, and floor bin read clearly without harsh shadows
            dict(type='point', position=[0.24, -0.50, 2.25], range=7.0,
                 color=[1.0, 0.94, 0.86], intensity_cd=24.0),
            # Soft warm accent illuminating the walnut bookcase, books, and framed art behind the desk
            dict(type='point', position=[0.18, 0.72, 1.55], range=4.0,
                 color=[1.0, 0.90, 0.75], intensity_cd=12.0),
        ],
        environment=dict(hdr=hdr_str, multiplier=0.28, rotation_deg=25.0),
        view=dict(tone_mapper='ACES_1_3', exposure_ev=-0.65),
    )


def build_scene(repo_root: Path, work_dir: Path | None = None, *,
                left_joints: dict | None = None, left_ctrl: dict | None = None,
                right_joints: dict | None = None, right_ctrl: dict | None = None,
                include_water: bool = True,
                tolerance: str = 'tight', d_hat: float = 0.0008,
                relative_paths: bool = False) -> dict:
    """Build full bimanual pen-letter-accident SceneConfig dict using only local committed packs."""
    packs = HERE / 'packs'
    rel_base = HERE if relative_paths else None

    desk = _pack_obj('desk', packs / 'study_room', (0.0, 0.0, 0.0), rel_base=rel_base)
    pen = _pack_obj('pen', packs / 'pen', PEN_START, rel_base=rel_base)
    ruler = _pack_obj('ruler', packs / 'ruler', RULER_START, rel_base=rel_base)
    mug = _pack_obj('water_cup', packs / 'water_cup', MUG_POS, rel_base=rel_base)
    wbin = _pack_obj('waste_bin', packs / 'waste_bin', BIN_POS, rel_base=rel_base)

    panda_manifest = repo_root / 'content/robots/arms/franka-panda/manifest.json'
    menagerie = find_menagerie(repo_root)
    panda_pack_str = '../../../content/robots/arms/franka-panda/manifest.json' if relative_paths else str(panda_manifest)
    menagerie_str = '../../../third_party/mujoco_menagerie' if relative_paths else str(menagerie)

    left_arm = dict(
        name='left_arm', pack=panda_pack_str,
        source_root=menagerie_str, position=[-ARM_X, ARM_Y, ARM_Z], quaternion=[0.0, 0.0, 0.0, 1.0],
        speed_fraction=1.0,
    )
    right_arm = dict(
        name='right_arm', pack=panda_pack_str,
        source_root=menagerie_str, position=[ARM_X, ARM_Y, ARM_Z], quaternion=[0.0, 0.0, 1.0, 0.0],
        speed_fraction=1.0,
    )
    if left_joints:
        left_arm['initial_joints'] = dict(left_joints)
    if left_ctrl:
        left_arm['initial_ctrl'] = dict(left_ctrl)
    if right_joints:
        right_arm['initial_joints'] = dict(right_joints)
    if right_ctrl:
        right_arm['initial_ctrl'] = dict(right_ctrl)

    z_sheet = TOP + 0.0010
    paper = dict(
        name='paper',
        preset='paper_80gsm',
        gsm=80.0,
        position=[-0.5 * SHEET_W, -0.5 * SHEET_H, z_sheet],
        size=[SHEET_W, SHEET_H],
        cells=[27, 18],
        triangulation='alternating',
        color=[0.88, 0.85, 0.79],
        back_color=[0.87, 0.84, 0.78],
    )

    writing = dict(surfaces=[dict(
        name='letter_canvas',
        target='paper',
        target_kind='cloth_uipc',
        resolution=512,
        base_color=[0.88, 0.85, 0.79],
        back_color=[0.87, 0.84, 0.78],
        tools=[dict(
            name='nib',
            body='pen/pen',
            tip_local=[0.0, 0.0, PEN_TIP_LOCAL_Z],
            axis_local=[0.0, 0.0, 1.0],
            preset='fountain',
            color=[0.006, 0.016, 0.18],
            min_load=0.04,
            reference_load=1.0,
            min_radius_m=0.0013,
            max_radius_m=0.0020,
            rate=4.8,
            tip_radius_m=0.022,
        )],
        absorbent=dict(
            preset='paper',
            liquids=['water'] if include_water else [],
            darken=0.38,
            bending_soften_min=0.06,
            wicking_m2_s=3.5e-5,
            ink_bleed_m2_s=5.5e-5,
            absorb_rate_s=18.0,
            capacity_ml_per_m2=120.0,
            back_bleed=0.45,
            contact_radius_m=0.015,
            soften_step=0.30,
        ),
        target_pattern=dict(
            text='ARS',
            box=list(WRITE_BOX),
            tolerance_m=0.004,
        ),
    )])

    scene = dict(
        schema_version=1,
        bodies=[],
        objects=[desk, pen, ruler, mug, wbin],
        robots=[left_arm, right_arm],
        solver='mujoco',
        control_hz=120,
        substeps=4,
        solver_iterations=100,
        ground_height=0.0,
        lighting=study_lighting(repo_root, rel_base=rel_base),
        cloth_uipc=dict(
            cloths=[paper],
            colliders=[
                dict(body='desk/desk', friction=2.2),
                dict(body='pen/pen', friction=0.12),
                dict(body='ruler/ruler', friction=0.10),
                dict(body='waste_bin/bin', friction=0.5),
                dict(body='left_arm/left_finger', friction=1.5),
                dict(body='left_arm/right_finger', friction=1.5),
                dict(body='right_arm/left_finger', friction=1.5),
                dict(body='right_arm/right_finger', friction=1.5),
            ],
            cloth_friction=0.35,
            d_hat=d_hat,
            proxy_stiffness=2000.0,
            max_dt=1.0 / 120.0,
            tolerance=tolerance,
        ),
        writing=writing,
    )
    if include_water:
        mx, my, mz = MUG_POS
        scene['particles'] = [dict(
            name='water',
            material='water',
            fill=dict(
                volume_ml=52.0,
                region=[[mx - 0.020, my - 0.020, mz + 0.014], [mx + 0.020, my + 0.020, mz + 0.066]],
            ),
        )]
        scene['particle_options'] = dict(coupling='two_way')
    return scene


def pen_in_holder_goal(max_tilt_deg: float = 10.0) -> dict:
    """General ARS goal verifying the pen is upright inside the pen holder cavity."""
    cx, cy, cz = PEN_CUP_POS
    return dict(kind='all', of=[
        # Pen tip sits inside the pen holder interior cavity (r <= 17 mm, z in [DESK_TOP+0.002, DESK_TOP+0.052])
        dict(kind='point_in_region', subject='pen/pen', points=[[0.0, 0.0, PEN_TIP_LOCAL_Z]],
             region=dict(cylinder=[0.020, 0.022]), position=[cx, cy, cz + 0.027],
             stat='fraction', lower=1.0, upper=1.0),
        # Pen center sits upright inside/above the holder cavity (r <= 20 mm, z in [DESK_TOP+0.050, DESK_TOP+0.120])
        dict(kind='point_in_region', subject='pen/pen', points=[[0.0, 0.0, 0.0]],
             region=dict(cylinder=[0.022, 0.035]), position=[cx, cy, cz + 0.085],
             stat='fraction', lower=1.0, upper=1.0),
        # Pen local +Z axis aligned with world +Z within max_tilt_deg (cos(tilt) >= cos(max_tilt_deg))
        dict(kind='object_link_axis', subject='pen/pen', frame='world', index=2, axis=2,
             lower=round(math.cos(math.radians(max_tilt_deg)), 6), upper=1.0),
    ])


def pen_letter_goals() -> dict:
    """Framework Goal specifications for all 5 acts plus pen-back-in-holder verification."""
    t1, t2 = SHEET_W / 3.0, 2.0 * SHEET_W / 3.0
    l_t1 = [[t1, 0.0, 0.0], [t1, SHEET_H, 0.0]]
    l_t2 = [[t2, 0.0, 0.0], [t2, SHEET_H, 0.0]]
    bx, by, bz = BIN_POS
    pen_holder = pen_in_holder_goal(max_tilt_deg=10.0)

    return dict(
        # Every stroke of the letters must be covered (recall), with little ink beside them (precision). At a
        # tolerance of 4 mm, leaving out any single stroke of "ARS" drops the recall below 0.99.
        write=dict(kind='all', of=[
            dict(kind='surface_canvas', subject='letter_canvas', metric='total_ink', lower=1e-4),
            dict(kind='surface_canvas', subject='letter_canvas', metric='target_recall', lower=0.99),
            dict(kind='surface_canvas', subject='letter_canvas', metric='target_precision', lower=0.75),
        ]),
        pen_in_holder=pen_holder,
        pen_in_holder_rest=dict(kind='hold_for', seconds=0.5, of=[pen_holder]),
        letter_fold=dict(kind='all', of=[
            dict(kind='crease_angle', subject='paper', other='valley', points=l_t1, lower=2.3, upper=3.15),
            dict(kind='crease_angle', subject='paper', other='valley', points=l_t2, lower=2.3, upper=3.15),
            dict(kind='fold_line_error', subject='paper', points=l_t1, frame='rest', other='valley', lower=0.0, upper=0.018),
            dict(kind='fold_line_error', subject='paper', points=l_t2, frame='rest', other='valley', lower=0.0, upper=0.018),
            dict(kind='sheet_layers', subject='paper', stat='median', lower=3, upper=3),
            dict(kind='sheet_flatness', subject='paper', stat='height', lower=0.0, upper=0.024),
        ]),
        wet=dict(kind='all', of=[
            dict(kind='surface_canvas', subject='letter_canvas', metric='wet_fraction', lower=0.10),
            dict(kind='surface_canvas', subject='letter_canvas', metric='absorbed_ml', lower=0.3),
            dict(kind='surface_canvas', subject='letter_canvas', metric='bleed_spread', lower=0.12),
        ]),
        crumple=dict(kind='sheet_outline', subject='paper', stat='diagonal', lower=0.0, upper=0.165),
        in_bin=dict(kind='particles_in_region', subject='paper',
                    region=dict(box=[0.115, 0.095, 0.210]), position=[bx, by, bz + 0.220],
                    stat='fraction', lower=0.80, upper=1.0),
    )


if __name__ == '__main__':
    repo = HERE.parents[2]
    sc = build_scene(repo, relative_paths=True)
    (HERE / 'scene.json').write_text(json.dumps(sc, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {HERE / "scene.json"}')

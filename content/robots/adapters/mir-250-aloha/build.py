"""MiR250 top plate -> ALOHA bimanual pack: a 4040 ladder frame with two posts per side, two crossbars carrying the
arm plates out to the pack's arm spacing (Mobile ALOHA style), knee braces and corner brackets.
Parent port frame: origin on the MiR250 top face, +X forward, +Z up. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import bracket, member, param, plate, rectangle, to_parent, write

FOOT_T, PLATE_T = 0.008, 0.010
PARAMS = dict(
    height_m=param(0.45, 0.35, 0.55, 'm', 'arm plate top above the MiR deck; default puts the arm bases 0.75 m above the floor (table '
                   'height, deck 0.30 m); range = what passes the task reach and post deflection checks'),
    arm_x_m=param(0.26, 0.18, 0.28, 'm', 'arm base line along the deck (default 0.14 m behind the deck front edge at 0.40 m); the posts '
                  'sit at arm_x_m +/- 0.04 and the front feet at arm_x_m + 0.06; max keeps the front feet on the deck'),
    rail_y_m=param(0.20, 0.15, 0.24, 'm', 'half spacing of the two floor rails / post lines across the deck; max keeps the 80 mm feet on '
                   'the 0.58 m wide deck (at 0.25 they reach 0.4 mm past its edge: footprint.feet fails), min keeps the rails clear of the deck centre'),
    arm_spacing_m=param(0.938, 0.938, 0.938, 'm', 'distance between the two arm bases: fixed by the aloha pack (its two arm bases are '
                        '0.938 m apart); a different spacing needs a different child pack'),
    yaw_deg=param(90.0, 90.0, 90.0, 'deg', "fixed: the pack's arm axis (its X) must lie along the crossbars (parent Y)"),
)


def design(height_m, arm_x_m, rail_y_m, arm_spacing_m, yaw_deg):
    arm_y, posts_x, front = arm_spacing_m / 2, (arm_x_m - 0.04, arm_x_m + 0.04), arm_x_m + 0.06
    offset = [arm_x_m, 0.0, height_m]
    parts = []
    for s, side in ((1, 'l'), (-1, 'r')):
        y = s * rail_y_m
        for x, end in ((-0.10, 'rear'), (front, 'front')):
            parts.append(plate(f'foot_{side}_{end}', (x, y), (0.08, 0.08), FOOT_T, top=FOOT_T,
                               holes=[(x - 0.02, y + 0.03, 0.009), (x + 0.02, y - 0.03, 0.009)], side='parent'))
        z = FOOT_T + 0.02
        parts.append(member(f'rail_{side}', (-0.12, y, z), (front + 0.02, y, z)))
        for i, x in enumerate(posts_x):
            parts.append(member(f'post_{side}{i}', (x, y, z + 0.02), (x, y, height_m - PLATE_T - 0.04), role='post'))
            parts.append(bracket(f'post_{side}{i}_foot', (x - 0.02, y, z + 0.02), (-1, 0, 0)))
        parts.append(member(f'brace_{side}', (posts_x[0] - 0.14, y, z + 0.02), (posts_x[0] - 0.02, y, z + 0.02 + 0.12)))
    for x, end in ((-0.08, 'rear'), (front, 'front')):
        parts.append(member(f'cross_{end}', (x, -rail_y_m + 0.02, FOOT_T + 0.02), (x, rail_y_m - 0.02, FOOT_T + 0.02)))
    zc, reach = height_m - PLATE_T - 0.02, arm_y + 0.061  # crossbar ends under the outer edge of the arm plates
    for i, x in enumerate(posts_x):
        for s, side in ((1, 'l'), (-1, 'r')):
            # Each crossbar half carries one arm beyond the post line: cantilever span post -> arm base centre.
            parts.append(member(f'crossbar_{side}{i}', (x, 0, zc), (x, s * reach, zc), role='cantilever', span=arm_y - rail_y_m))
            parts.append(bracket(f'crossbar_{side}{i}_knee', (x, s * (rail_y_m + 0.02), zc - 0.02), (0, s, 0), up=(0, 0, -1)))
    arm_holes = [rectangle(0.10, 0.08, 0.0066, centre=(sx * arm_y, 0)) for sx in (1, -1)]
    for holes, side in zip(arm_holes, ('a', 'b')):
        parent_holes = to_parent(holes, offset, yaw_deg)
        centre = (arm_x_m, parent_holes[0][1] - (parent_holes[0][1] - parent_holes[-1][1]) / 2)
        parts.append(plate(f'arm_plate_{side}', centre, (0.16, 0.14), PLATE_T, top=height_m, holes=parent_holes, side='child'))
    return dict(parts=parts, mount=dict(
        offset_m=offset, yaw_deg=yaw_deg, foot_overhang_m=0.0,
        overhang_reason='the aloha pack fixes its two arm bases 0.938 m apart, wider than the MiR250 (0.58 m); Mobile ALOHA '
                        'likewise carries its arms on extrusion arms reaching past the base sides',
        payload_kg=dict(value=0.75, source='Trossen ViperX 300 S payload 750 g per arm (Trossen ViperX 300 S specifications)'),
        source='designed: arm plates at height_m on the line arm_x_m, posts at +/- rail_y_m (PARAMS)'))


if __name__ == '__main__':
    write(Path(__file__).parent, id='mir-250-aloha', params=PARAMS, design=design,
          parent=dict(pack='content/robots/mobile_bases/mir-250', port='top_plate'), child=dict(pack='content/robots/assemblies/aloha', port='base'),
          references=[dict(url='https://docs.trossenrobotics.com/aloha_docs/1.0/getting_started/mobile/hardware_setup.html',
                           copied='Mobile ALOHA layout: extrusion podium bolted to the base top plate, the two follower arms on horizontal '
                                  'extrusion arms facing forward at table height'),
                      dict(url='https://vention.com/designs/ur5-base-for-mir-75500',
                           copied='MiR integration practice: an extrusion ladder frame on the MiR top with gusset plates at the MiR top holes'),
                      dict(url='https://uk.misumi-ec.com/pdf/fa/2014/P2_0629-0630_F40_EN.pdf', copied='HFS8-4040 section: 1.73 kg/m, I = 10.4e4 mm^4')],
          licence='Pages read only, no files downloaded; layout and dimensions re-drawn here (facts, not copied geometry). Vention and Trossen '
                  'designs (c) their owners; MiSUMi catalogue values used as data.',
          notes='Arm base hole pattern (4 x M6 on 100 x 80 mm) is designed: no published ViperX 300 S base drawing on disk; verify against the '
                'vendor drawing before building. Parent holes: M8 through the MiR top cover at the foot plates (designed).')

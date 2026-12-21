"""Wonik Allegro Hand V4 (right) -> ISO 9409-1-50-4-M6 tool flange: one adapter for every arm with that flange (UR e-Series, Franka,
KUKA iiwa, Flexiv, Kinova Gen3 on its ISO plate, xArm A50/63 ...) whose rated payload carries hand + adapter. A 56 mm
square aluminium flange plate with the ISO 50 mm 4 x M6 pattern, a solid hub and a 50 x 60 mm hand plate with
4 x M4 clearance on 32 x 42 mm on the palm base (designed; Wonik publishes no wrist drawing on a public page).
Parent port frame: origin on the arm flange face, +Z out of the flange. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import ISO9409_1_50_4_M6, ISO9409_1_50_4_M6_SOURCE, bolt_circle, flange_adapter, param, rectangle, write

HAND_CENTRE = (0.0, 0.0)  # hand plate centre in the hand acceptor frame
HAND_HOLES = rectangle(0.032, 0.042, 0.0045)
OVERHANG = 'the palm base is 50 x 60 mm, inside the ISO flange bounding square plus a few mm'

PARAMS = dict(
    hub_height_m=param(0.01, 0.005, 0.040, 'm', 'hub between flange plate and hand plate (clearance for the wrist cabling); '
                       'range = the 5-40 mm adapter blocks sold for ISO 50 tools that pass the assembly checks'),
    x_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    y_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'hand turn about the flange axis; the hand plate is drilled for it'),
)


def design(hub_height_m, x_m, y_m, yaw_deg):
    out = flange_adapter(flange=ISO9409_1_50_4_M6, hand_size=(0.05, 0.06), hand_thickness=0.008, hand_holes=HAND_HOLES,
                         hand_centre=HAND_CENTRE, hub_height=hub_height_m, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg)
    out['mount']['overhang_reason'] = OVERHANG
    return out


if __name__ == '__main__':
    write(Path(__file__).parent, id='wonik-allegro-right-iso9409-50', params=PARAMS, design=design,
          parent=dict(standard='iso9409-1-50-4-M6'), child=dict(pack='content/robots/hands/wonik-allegro-right', port='mount'),
          check_parents=[dict(pack='content/robots/arms/ur5e', port='flange'), dict(pack='content/robots/arms/franka-panda-nohand', port='flange'), dict(pack='content/robots/arms/kuka-iiwa-14', port='flange')],
          references=[dict(url='https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/',
                           copied='UR e-Series tool flange EN ISO 9409-1-50-4-M6 (datasheet Physical table)'),
                      dict(url='https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf',
                           copied='Franka Research 3 mechanical interface to end-effector DIN ISO 9409-1-A50'),
                      dict(url='https://cdn.standards.iteh.ai/samples/20624/26c34755c9c545da848669c8338f504f/ISO-9409-1-1996.pdf',
                           copied=ISO9409_1_50_4_M6_SOURCE),
                      dict(url='https://www.roboticscenter.ai/en/hardware/allegro-hand',
                           copied='Allegro Hand: 4-bolt wrist pattern with a standard UR tool flange adapter (reseller claim; pattern not given)'),
                      dict(url='https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/wonik_allegro',
                           copied='hand geometry: palm base face at the wrist end'),],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Vendor material (c) its owners; catalogue values used as data.',
          notes='Arm side checked against the iso9409-1-50-4-M6 standard row; hand side: 4 x M4 clearance on 32 x 42 mm on the palm base (designed; Wonik publishes no wrist drawing on a public page). Aluminium 6061 plates. '
                'Serves an arm only when its rated flange payload carries hand + adapter (mounts.serving).')

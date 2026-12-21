"""Shadow Dexterous Hand E (right) -> ISO 9409-1-50-4-M6 tool flange: one adapter for every arm with that flange (UR e-Series, Franka,
KUKA iiwa, Flexiv, Kinova Gen3 on its ISO plate, xArm A50/63 ...) whose rated payload carries hand + adapter. A 56 mm
square aluminium flange plate with the ISO 50 mm 4 x M6 pattern, a solid hub and a 135 x 135 mm hand plate with
8 x M6 on a 100 mm pitch circle (Shadow elbow adaptor, standard shadow:elbow-8xM6).
Parent port frame: origin on the arm flange face, +Z out of the flange. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import ISO9409_1_50_4_M6, ISO9409_1_50_4_M6_SOURCE, bolt_circle, flange_adapter, param, rectangle, write

HAND_CENTRE = (0.0, 0.0)  # hand plate centre in the hand acceptor frame
HAND_HOLES = bolt_circle(0.100, 8, 0.0066)
OVERHANG = 'the Shadow elbow adaptor face is 135 mm, wider than the 63 mm ISO flange; the hand plate copies the vendor elbow plate'

PARAMS = dict(
    hub_height_m=param(0.01, 0.005, 0.040, 'm', 'hub between flange plate and hand plate (clearance for the wrist cabling); '
                       'range = the 5-40 mm adapter blocks sold for ISO 50 tools that pass the assembly checks'),
    x_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    y_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'hand turn about the flange axis; the hand plate is drilled for it'),
)


def design(hub_height_m, x_m, y_m, yaw_deg):
    out = flange_adapter(flange=ISO9409_1_50_4_M6, hand_size=(0.135, 0.135), hand_thickness=0.012, hand_holes=HAND_HOLES,
                         hand_centre=HAND_CENTRE, hub_height=hub_height_m, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg)
    out['mount']['overhang_reason'] = OVERHANG
    return out


if __name__ == '__main__':
    write(Path(__file__).parent, id='shadow-hand-e-right-iso9409-50', params=PARAMS, design=design,
          parent=dict(standard='iso9409-1-50-4-M6'), child=dict(pack='content/robots/hands/shadow-hand-e-right', port='mount'),
          check_parents=[dict(pack='content/robots/arms/ur5e', port='flange'), dict(pack='content/robots/arms/ur10e', port='flange'), dict(pack='content/robots/arms/kuka-iiwa-14', port='flange')],
          references=[dict(url='https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/',
                           copied='UR e-Series tool flange EN ISO 9409-1-50-4-M6 (datasheet Physical table)'),
                      dict(url='https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf',
                           copied='Franka Research 3 mechanical interface to end-effector DIN ISO 9409-1-A50'),
                      dict(url='https://cdn.standards.iteh.ai/samples/20624/26c34755c9c545da848669c8338f504f/ISO-9409-1-1996.pdf',
                           copied=ISO9409_1_50_4_M6_SOURCE),
                      dict(url='https://shadow-robot-company-dexterous-hand.readthedocs-hosted.com/en/2.1.4/user_guide/2_mounting_to_arm.html',
                           copied='elbow adaptor plate: 8 x M6, 12 mm deep, on a 100 mm pitch circle, plate 135 mm; the hand is bolted to an arm through a plate carrying the arm flange pattern'),],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Vendor material (c) its owners; catalogue values used as data.',
          notes='Arm side checked against the iso9409-1-50-4-M6 standard row; hand side: 8 x M6 on a 100 mm pitch circle (Shadow elbow adaptor, standard shadow:elbow-8xM6). Aluminium 6061 plates. '
                'Serves an arm only when its rated flange payload carries hand + adapter (mounts.serving).')

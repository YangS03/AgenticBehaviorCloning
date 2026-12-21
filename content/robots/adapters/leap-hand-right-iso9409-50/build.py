"""LEAP Hand v1 (right) -> ISO 9409-1-50-4-M6 tool flange: one adapter for every arm with that flange (UR e-Series, Franka,
KUKA iiwa, Flexiv, Kinova Gen3 on its ISO plate, xArm A50/63 ...) whose rated payload carries hand + adapter. A 56 mm
square aluminium flange plate with the ISO 50 mm 4 x M6 pattern, a solid hub and a 60 x 80 mm hand plate with
4 x M3 clearance on 44 x 64 mm under the palm wrist end (designed).
Parent port frame: origin on the arm flange face, +Z out of the flange. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import ISO9409_1_50_4_M6, ISO9409_1_50_4_M6_SOURCE, bolt_circle, flange_adapter, param, rectangle, write

HAND_CENTRE = (0.0, -0.01)  # hand plate centre in the hand acceptor frame
HAND_HOLES = rectangle(0.044, 0.064, 0.0034, centre=HAND_CENTRE)
OVERHANG = 'the LEAP palm wrist end is 60 x 125 mm; the 60 x 80 mm plate stays clear of the thumb and reaches past the 63 mm ISO flange'

PARAMS = dict(
    hub_height_m=param(0.02, 0.005, 0.040, 'm', 'hub between flange plate and hand plate (clearance for the wrist cabling); '
                       'range = the 5-40 mm adapter blocks sold for ISO 50 tools that pass the assembly checks; default 20 mm keeps the LEAP thumb clear of round wrist housings (Kinova Gen3 bracelet: 1 mm contact at 10 mm)'),
    x_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    y_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'hand turn about the flange axis; the hand plate is drilled for it'),
)


def design(hub_height_m, x_m, y_m, yaw_deg):
    out = flange_adapter(flange=ISO9409_1_50_4_M6, hand_size=(0.06, 0.08), hand_thickness=0.006, hand_holes=HAND_HOLES,
                         hand_centre=HAND_CENTRE, hub_height=hub_height_m, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg)
    out['mount']['overhang_reason'] = OVERHANG
    return out


if __name__ == '__main__':
    write(Path(__file__).parent, id='leap-hand-right-iso9409-50', params=PARAMS, design=design,
          parent=dict(standard='iso9409-1-50-4-M6'), child=dict(pack='content/robots/hands/leap-hand-right', port='mount'),
          check_parents=[dict(pack='content/robots/arms/ur5e', port='flange'), dict(pack='content/robots/arms/franka-panda-nohand', port='flange'), dict(pack='content/robots/arms/kuka-iiwa-14', port='flange')],
          references=[dict(url='https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/',
                           copied='UR e-Series tool flange EN ISO 9409-1-50-4-M6 (datasheet Physical table)'),
                      dict(url='https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf',
                           copied='Franka Research 3 mechanical interface to end-effector DIN ISO 9409-1-A50'),
                      dict(url='https://cdn.standards.iteh.ai/samples/20624/26c34755c9c545da848669c8338f504f/ISO-9409-1-1996.pdf',
                           copied=ISO9409_1_50_4_M6_SOURCE),
                      dict(url='https://v1.leaphand.com/',
                           copied='LEAP Hand v1: palm-back mounting to an arm through a user-made plate; no published bolt pattern (CAD behind a request page, not used)'),
                      dict(url='https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/leap_hand',
                           copied='hand geometry: the palm wrist-end face the plate covers (60 x 80 mm, clear of the thumb links that reach the mount plane)'),],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Vendor material (c) its owners; catalogue values used as data.',
          notes='Arm side checked against the iso9409-1-50-4-M6 standard row; hand side: 4 x M3 clearance on 44 x 64 mm under the palm wrist end (designed). Aluminium 6061 plates. '
                'Serves an arm only when its rated flange payload carries hand + adapter (mounts.serving).')

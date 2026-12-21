"""TetherIA Aero Hand Open (right) -> ISO 9409-1-50-4-M6 tool flange: one adapter for every arm with that flange (UR e-Series, Franka,
KUKA iiwa, Flexiv, Kinova Gen3 on its ISO plate, xArm A50/63 ...) whose rated payload carries hand + adapter. A 56 mm
square aluminium flange plate with the ISO 50 mm 4 x M6 pattern, a solid hub and a 55 x 66 mm hand plate with
4 x M3 clearance on 35 x 46 mm on the mount plate (designed; the vendor adapters are CAD only).
Parent port frame: origin on the arm flange face, +Z out of the flange. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import ISO9409_1_50_4_M6, ISO9409_1_50_4_M6_SOURCE, bolt_circle, flange_adapter, param, rectangle, write

HAND_CENTRE = (0.0, 0.0)  # hand plate centre in the hand acceptor frame
HAND_HOLES = rectangle(0.035, 0.046, 0.0034)
OVERHANG = 'the mount plate face is 55 x 66 mm, inside the ISO flange bounding square plus a few mm'

PARAMS = dict(
    hub_height_m=param(0.01, 0.005, 0.040, 'm', 'hub between flange plate and hand plate (clearance for the wrist cabling); '
                       'range = the 5-40 mm adapter blocks sold for ISO 50 tools that pass the assembly checks'),
    x_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    y_m=param(0.0, -0.005, 0.005, 'm', 'hand offset across the flange (hand plate drilled off-centre); bounded so the hand plate stays over the hub'),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'hand turn about the flange axis; the hand plate is drilled for it'),
)


def design(hub_height_m, x_m, y_m, yaw_deg):
    out = flange_adapter(flange=ISO9409_1_50_4_M6, hand_size=(0.055, 0.066), hand_thickness=0.006, hand_holes=HAND_HOLES,
                         hand_centre=HAND_CENTRE, hub_height=hub_height_m, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg)
    out['mount']['overhang_reason'] = OVERHANG
    return out


if __name__ == '__main__':
    write(Path(__file__).parent, id='tetheria-aero-hand-open-right-iso9409-50', params=PARAMS, design=design,
          parent=dict(standard='iso9409-1-50-4-M6'), child=dict(pack='content/robots/hands/tetheria-aero-hand-open-right', port='mount'),
          check_parents=[dict(pack='content/robots/arms/ur5e', port='flange'), dict(pack='content/robots/arms/franka-panda-nohand', port='flange'), dict(pack='content/robots/arms/kuka-iiwa-14', port='flange')],
          references=[dict(url='https://www.universal-robots.com/manuals/latest/en/datasheets/ur5e/',
                           copied='UR e-Series tool flange EN ISO 9409-1-50-4-M6 (datasheet Physical table)'),
                      dict(url='https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf',
                           copied='Franka Research 3 mechanical interface to end-effector DIN ISO 9409-1-A50'),
                      dict(url='https://cdn.standards.iteh.ai/samples/20624/26c34755c9c545da848669c8338f504f/ISO-9409-1-1996.pdf',
                           copied=ISO9409_1_50_4_M6_SOURCE),
                      dict(url='https://github.com/chestnut-robotics/aero-hand-open/tree/main/hardware/CAD/mount_adapters',
                           copied='vendor mount adapters (AgileX Piper, Unitree G1, tripod, 135 deg Piper): a printed plate between the hand mount plate and the arm flange; no ISO adapter published'),
                      dict(url='https://github.com/chestnut-robotics/aero-hand-open',
                           copied='Aero Hand Open: 389 g hand'),],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Vendor material (c) its owners; catalogue values used as data.',
          notes='Arm side checked against the iso9409-1-50-4-M6 standard row; hand side: 4 x M3 clearance on 35 x 46 mm on the mount plate (designed; the vendor adapters are CAD only). Aluminium 6061 plates. '
                'Serves an arm only when its rated flange payload carries hand + adapter (mounts.serving).')

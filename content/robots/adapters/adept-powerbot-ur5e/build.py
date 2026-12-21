"""Adept PowerBot top plate -> UR5e base: a 4040 pedestal (foot plate, four posts, 15 mm top plate with the UR5e
132 mm B.C. 4 x M8 pattern at 45 deg, inward corner brackets) over the front of the support polygon.
Parent port frame: origin on the PowerBot top face, +X forward, +Z up. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import bolt_circle, param, rectangle, to_parent, tower, write

PARAMS = dict(
    height_m=param(0.30, 0.20, 0.45, 'm', 'top plate top above the deck; default puts the UR5e base 0.78 m above the floor '
                   '(table height, deck 0.48 m); range = the Vention UR pedestal heights that pass the task reach and deflection checks'),
    x_m=param(0.0, -0.10, 0.10, 'm', 'pedestal centre along the deck (0 = front edge of the support polygon, 0.35 m behind the deck '
              'front edge); bounded by the foot plate staying on the deck and the task reach'),
    y_m=param(0.0, -0.10, 0.10, 'm', 'pedestal centre across the deck; bounded by the foot plate staying on the 0.53 m wide deck'),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'UR5e base turn about the pedestal axis; the 4-hole 45 deg pattern re-drills in the top plate'),
)


def design(height_m, x_m, y_m, yaw_deg):
    centre, offset = (x_m, y_m), [x_m, y_m, height_m]
    parts = tower(centre, height_m, foot=(0.32, 0.32), top=(0.25, 0.25), top_thickness=0.015, post_offset=0.10,
                  parent_holes=rectangle(0.28, 0.28, 0.009, centre=centre),
                  child_holes=to_parent(bolt_circle(0.132, 4, 0.0085, start_deg=45), offset, yaw_deg))
    return dict(parts=parts, mount=dict(offset_m=offset, yaw_deg=yaw_deg,
                                        source='designed: pedestal top at height_m over (x_m, y_m), base turned yaw_deg (PARAMS)'))


if __name__ == '__main__':
    write(Path(__file__).parent, id='adept-powerbot-ur5e', params=PARAMS, design=design,
          parent=dict(pack='content/robots/mobile_bases/adept-powerbot', port='top_plate'), child=dict(pack='content/robots/arms/ur5e', port='base'),
          references=[dict(url='https://vention.com/designs/ur5-base-for-mir-75500',
                           copied='UR5 on a mobile base: extrusion pedestal with a 225 x 225 x 22 mm UR plate, gussets to the base top (25.9 kg)'),
                      dict(url='https://vention.io/designs/289095', copied='UR5e pedestal practice: four-post extrusion column with top and foot plates'),
                      dict(url='https://www.universal-robots.com/manuals/EN/HTML/SW5_24/Content/GeneratedImages/PDFs/drillInstruction_eseries_UR5_1.png',
                           copied='UR5e base holes: 4 x 8.4 mm on 132 mm at 45 deg'),
                      dict(url='https://uk.misumi-ec.com/pdf/fa/2014/P2_0629-0630_F40_EN.pdf', copied='HFS8-4040 section: 1.73 kg/m, I = 10.4e4 mm^4')],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Vention / UR material (c) their owners; catalogue values used as data.',
          notes='Parent holes: 4 x M8 on 280 x 280 mm through the PowerBot accessory deck (designed; the pack names the PowerBot manual, pattern unverified).')

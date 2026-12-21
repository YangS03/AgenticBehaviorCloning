"""AgileX Ranger top plate -> Kinova Gen3 base: a 4040 pedestal (foot plate, four posts, 220 mm square 12 mm top plate with the
Gen3 83 mm B.C. 4 x M6 pattern, inward corner brackets) forward on the deck, between the deck's raised strips (y +/-0.205).
Parent port frame: origin on the Ranger top face, +X forward, +Z up. Run: PYTHONPATH=src python <this file>."""
from pathlib import Path
from ars.world.robots.parts.mounts import bolt_circle, param, rectangle, to_parent, tower, write

PARAMS = dict(
    height_m=param(0.20, 0.12, 0.35, 'm', 'top plate top above the deck; default puts the Gen3 base 0.757 m above the floor (table height, '
                   'deck 0.557 m); min: the posts keep room for both 40 mm corner brackets; max: task reach and deflection checks'),
    x_m=param(0.35, 0.20, 0.45, 'm', 'pedestal centre along the deck (default 0.27 m behind the deck front edge at 0.624 m); max keeps '
              'the 0.30 m foot plate on the deck, min keeps the task reach'),
    y_m=param(0.0, -0.05, 0.05, 'm', "pedestal centre across the deck; the 0.30 m foot plate stays between the deck's raised strips (y +/-0.205)"),
    yaw_deg=param(0.0, -180.0, 180.0, 'deg', 'Gen3 base turn about the pedestal axis; the 4-hole pattern re-drills in the top plate'),
)


def design(height_m, x_m, y_m, yaw_deg):
    centre, offset = (x_m, y_m), [x_m, y_m, height_m]
    parts = tower(centre, height_m, foot=(0.30, 0.30), top=(0.22, 0.22), top_thickness=0.012, post_offset=0.08,
                  parent_holes=rectangle(0.26, 0.26, 0.009, centre=centre),
                  child_holes=to_parent(bolt_circle(0.083, 4, 0.0066, start_deg=45), offset, yaw_deg))
    return dict(parts=parts, mount=dict(offset_m=offset, yaw_deg=yaw_deg,
                                        source='designed: pedestal top at height_m over (x_m, y_m), base turned yaw_deg (PARAMS)'))


if __name__ == '__main__':
    write(Path(__file__).parent, id='agilex-ranger-kinova-gen3', params=PARAMS, design=design,
          parent=dict(pack='content/robots/mobile_bases/agilex-ranger', port='top_plate'), child=dict(pack='content/robots/arms/kinova-gen3', port='base'),
          references=[dict(url='https://docs.clearpathrobotics.com/docs/robots/accessories/manipulators/kinova_gen3_lite',
                           copied='Kinova on a UGV: an attachment plate on spacers over the vehicle top plate'),
                      dict(url='https://arxiv.org/abs/2309.10794', copied='Kinova Gen3 on a mobile base on a raised plate using all base holes'),
                      dict(url='https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf', copied='Gen3 base: 83 mm B.C., 4 x M6 (Figure 20)'),
                      dict(url='https://uk.misumi-ec.com/pdf/fa/2014/P2_0629-0630_F40_EN.pdf', copied='HFS8-4040 section: 1.73 kg/m, I = 10.4e4 mm^4')],
          licence='Pages read only, no files downloaded; dimensions re-drawn here. Kinova / Clearpath material (c) their owners; catalogue values used as data.',
          notes='Parent holes: 4 x M8 on 260 x 260 mm through the Ranger top plate (designed; the pack declares no deck pattern).')

"""Regenerate desk_collision.json, the collision-only desk of the physics acceptance tabletop.

The scene is the renderer_tests Franka desk (examples/sensing-render/renderer_tests/franka_tabletop.py: walnut table,
lamp, plant, tray with two balls, cup and saucer, two stacked books) plus the free objects of the demo
tabletop (extra_parts() below: glass tumbler and bowl, stacked red/yellow cubes, blue cylinder, aluminium can, copper ring,
walnut block). Only physics-relevant data is kept: every collision geom with its pose and density, and each convex
mesh piece (CoACD, ars.world.assets.collision.convex.decompose_parts defaults, seed 0) as its vertices in integer units of 1e-5 m.
The test rebuilds each piece's faces as the convex hull of those vertices, which is what MuJoCo collides anyway.
Display-only geoms, textures, normals and appearance are left out; they carry no mass (density 0) and no contacts.

usage: python -I -B tests/fixtures/physics_tabletop/build_fixture.py   (needs trimesh and coacd: the main env)
Rerun only when the desk generator or extra_parts() changes; the acceptance thresholds were measured on this file's output.
Run it on Linux: there the output is byte-stable. CoACD on Windows decomposes the meshes
differently (252 pieces instead of 253, other vertices), so a Windows run rewrites every mesh.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXAMPLE = REPO / 'examples' / 'sensing-render' / 'renderer_tests'
sys.path.insert(0, str(EXAMPLE))
sys.path.insert(0, str(REPO / 'tools' / 'assets'))
sys.path.insert(0, str(REPO / 'src'))
import franka_tabletop as ft  # noqa: E402

QUANTUM = 1e-5  # metres per stored vertex unit
# Declared contact of the two metal balls on the tray (docs/testing/physics-acceptance.md, "Balls"): MJCF condim 6 adds
# torsional and rolling friction; friction is "slide torsion roll" (the last two in metres). Rolling 1 mm is the
# lever arm of a metal ball on a lacquered tray (mild steel on steel ~0.2 mm, steel on wood 1.5-2.5 mm); slide 0.3 is
# metal on lacquer; torsion 0.1 mm is (3 pi / 16) mu a for the ~0.5 mm Hertz contact radius. solimp is the table top's
# hard contact (a metal ball indents a hard tray by microns). priority 1 makes these values govern the ball's contacts:
# at equal priority MuJoCo takes the element-wise max of the friction and averages solimp with the partner geom.
BALL_CONTACT = dict(priority=1, condim=6, friction='0.3 0.0001 0.001', solimp='0.99 0.999 0.001')
METAL_BALLS = ('polished_chrome', 'satin_gold')


def extra_parts():
    """Free objects added by the demo tabletop generator: (body, pos, free, density, geoms), metres, unscaled."""
    import trimesh
    from scene import lathe
    T = ft.TABLE_TOP
    tumbler = lathe([[0, 0], [0.032, 0], [0.035, 0.1], [0.0315, 0.1], [0.029, 0.007], [0, 0.007]])
    bowl = lathe([[0, 0], [0.035, 0], [0.06, 0.012], [0.075, 0.045], [0.072, 0.047], [0.056, 0.016], [0.033, 0.006], [0, 0.006]])
    ring = trimesh.creation.torus(major_radius=0.03, minor_radius=0.009, major_sections=48, minor_sections=16)
    return [
        ('glass_tumbler', [0.22, 0.17, T + 0.003], True, 2500, [('glass_tumbler', 'mesh', tumbler, [0, 0, 0], True)]),
        ('glass_bowl', [-0.12, 0.22, T + 0.003], True, 2500, [('glass_bowl', 'mesh', bowl, [0, 0, 0], True)]),
        ('red_cube', [-0.25, 0.10, T + 0.027], True, 600, [('red_plastic_cube', 'box', [0.025, 0.025, 0.025], [0, 0, 0], True)]),
        ('yellow_cube', [-0.25, 0.10, T + 0.081], True, 600, [('yellow_plastic_cube', 'box', [0.02, 0.02, 0.02], [0, 0, 0], True)]),
        ('blue_cylinder', [0.33, -0.22, T + 0.042], True, 600, [('blue_plastic_cylinder', 'cylinder', [0.022, 0.04], [0, 0, 0], True)]),
        ('alu_can', [-0.30, -0.24, T + 0.058], True, 400, [('brushed_aluminium_can', 'cylinder', [0.03, 0.056], [0, 0, 0], True)]),
        ('copper_ring', [0.12, 0.30, T + 0.012], True, 3000, [('copper_ring', 'mesh', ring, [0, 0, 0], True)]),
        ('wood_block', [0.36, 0.22, T + 0.022], True, 700, [('walnut_block', 'box', [0.06, 0.025, 0.02], [0, 0, 0], True)]),
    ]


def build():
    from convex_decompose import decompose_parts
    r = lambda values: [round(float(v), 7) for v in values]
    bodies, meshes = [], {}
    for body, pos, free, density, geoms in ft.desk_parts() + extra_parts():
        out = []
        for name, kind, data, local, collide in geoms:
            if not collide:
                continue
            geom = dict(pos=r(local))
            if kind == 'mesh':
                pieces = [p for _, group, _ in decompose_parts(data) for p in group]
                for k, piece in enumerate(pieces):
                    stem = f'{name}_collision_{k}'
                    meshes[stem] = [int(round(v / QUANTUM)) for v in piece.vertices.reshape(-1)]
                    out.append(dict(name=stem, type='mesh', mesh=stem, **geom))
            else:
                extra = {}
                if name == 'walnut_tabletop':
                    extra = dict(priority=1, solref=ft.TABLE_SOLREF, solimp=ft.TABLE_SOLIMP)
                elif name in METAL_BALLS:
                    extra = dict(BALL_CONTACT)
                out.append(dict(name=f'{name}_collision', type=kind, size=r(data), **geom, **extra))
        bodies.append(dict(name=body, pos=r(pos), free=bool(free), density=density, geoms=out))
    return dict(schema='ars.test.physics-tabletop-desk.v1',
                source='examples/sensing-render/renderer_tests/franka_tabletop.py desk_parts() + build_fixture.extra_parts(), '
                       'collision geoms only; mesh pieces from ars.world.assets.collision.convex.decompose_parts (defaults, seed 0)',
                vertex_quantum_m=QUANTUM, table_top=ft.TABLE_TOP, bodies=bodies, meshes=meshes)


def write(spec, path):
    # One body per line and one mesh per line keeps the file small and diffable.
    lines = ['{']
    for key in ('schema', 'source', 'vertex_quantum_m', 'table_top'):
        lines.append(f'  {json.dumps(key)}: {json.dumps(spec[key])},')
    lines.append('  "bodies": [')
    lines.append(',\n'.join('    ' + json.dumps(b, separators=(',', ':')) for b in spec['bodies']))
    lines.append('  ],')
    lines.append('  "meshes": {')
    lines.append(',\n'.join(f'    {json.dumps(k)}: {json.dumps(v, separators=(",", ":"))}' for k, v in spec['meshes'].items()))
    lines.append('  }')
    lines.append('}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    target = HERE / 'desk_collision.json'
    write(build(), target)
    print(target, target.stat().st_size)

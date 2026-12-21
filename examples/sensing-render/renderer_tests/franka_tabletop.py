"""Interactive Franka tabletop for the editor: the renderer_tests desk as a MuJoCo object pack plus a Franka.

Writes, outside the checkout, a pinned Git source with the desk MJCF and meshes, its v2 pack, the walnut
texture, an ARS scene (`scene.json`) and a Nyx appearance profile (`appearance.json`), then prints one JSON
line with their paths. Geometry reuses `scene.py`; the tray, both spheres, the cup and both books are free
bodies the arm can push, the table, lamp and plant are fixed. Units are metres, world Z up.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from ars.base.records.example_assets import example_assets

EXAMPLE = Path(__file__).resolve().parent
HDR = EXAMPLE.parents[2] / 'content' / 'environments' / 'lebombo_2k.hdr'  # shared render environments
sys.path.insert(0, str(EXAMPLE))
COLLIDERS = example_assets('franka-tabletop')
HDR_SHA256 = 'd9581004963990b0e740e26f6468b87903bc2b79c1efd54adfbac985fbf7ec1b'
TABLE_TOP = 0.8175           # metres; walnut top surface (0.78 centre + half of 0.075)
DROP = 0.02                  # metres; free objects start this far above their resting height and settle
SCALE = 0.55                 # desk-top objects relative to the original example (its sphere was 42 cm across)
FRANKA = dict(position=[0., 0.42, TABLE_TOP], quaternion=[0., 0., -0.70710678, 0.70710678])  # base faces -Y
# Where each scaled object stands on the table (x, y); the arm reaches roughly 0.75 m from its base.
LAYOUT = dict(lamp=(-0.85, 0.30), tray=(0.05, -0.08), cup=(-0.40, 0.02), book=(0.40, 0.08), plant=(0.88, 0.28))
LAMP_BULB = (0.34, 0., 0.697)  # original bulb offset from the lamp base, metres
# Table-top contact stiffness in MuJoCo's own MJCF terms (MuJoCo defaults: solref 0.02 1, solimp 0.9 0.95 0.001).
# 0.01 s is MuJoCo's stable minimum 2*timestep for this scene (100 Hz x 2 substeps); dampratio 2 and a near-hard
# impedance keep a saturated-arm press on the cup at about 0.7-0.8 mm.
TABLE_SOLREF = '0.01 2'
TABLE_SOLIMP = '0.99 0.999 0.001'


def obj_text(mesh):
    lines = ['v %.7g %.7g %.7g' % tuple(v) for v in mesh.vertices]
    lines += ['f %d %d %d' % tuple(f + 1) for f in mesh.faces]
    return '\n'.join(lines) + '\n'


def desk_parts():
    """(body, pos, free, density, geoms); geom = (name, kind, data, local_pos, collide). Desk-top parts are scaled."""
    import numpy as np
    import trimesh
    from scene import lathe, leaf, smooth_tube, tube

    def at(mesh, offset):
        mesh = mesh.copy()
        mesh.apply_translation(offset)
        return mesh

    stem_path = np.array([[0, 0, 0.032], [0, 0, 0.562], [0.01, 0, 0.712], [0.06, 0, 0.812], [0.15, 0, 0.872], [0.26, 0, 0.882], [0.34, 0, 0.862]])
    shade = lathe([[0.17, 0], [0.171, 0.006], [0.075, 0.2], [0.025, 0.218], [0.024, 0.21], [0.069, 0.19], [0.162, 0.005], [0.17, 0]])
    ridges = trimesh.util.concatenate([tube([[0.105 * np.cos(a), 0.105 * np.sin(a), 0.018], [0.132 * np.cos(a), 0.132 * np.sin(a), 0.242]], 0.0018, 6)
                                       for a in 2 * np.pi * np.arange(48) / 48])
    stems, leaves = [], [[], [], []]
    for k in range(13):
        a = k * 2.39996
        origin = np.array([0.015 * np.sin(k), 0.012 * np.cos(k), 0.3 + k * 0.039])
        tip = origin + np.array([0.055 * np.cos(a), 0.055 * np.sin(a), 0.04])
        stems.append(tube([[0, 0, 0.24], origin, tip], 0.003 if k < 8 else 0.002, 8))
        leaves[k % 3].append(leaf(tip, a, 0.22 if k < 8 else 0.18, 0.11 if k < 8 else 0.095, 0.045))
    handle = trimesh.creation.torus(major_radius=0.045, minor_radius=0.008, major_sections=48, minor_sections=12)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    rim = 0.032  # tray rim height: the convex collision hull is flat at this height
    # Unscaled parts in the original example's units; body z is the height above the table top.
    parts = [
        ('lamp', 'lamp', 0., False, None, [
            ('lamp_base', 'mesh', lathe([[0, 0], [0.13, 0], [0.15, 0.012], [0.15, 0.024], [0.13, 0.035], [0, 0.035]]), [0, 0, 0],
True),
            ('lamp_stem', 'mesh', smooth_tube(stem_path, 0.012, 20), [0, 0, 0], True),
            ('brass_lamp_shade', 'mesh', at(shade, [0.34, 0, 0.652]), [0, 0, 0], True),
            ('warm_bulb', 'sphere', [0.029], list(LAMP_BULB), False)]),
        ('tray', 'tray', 0.002, True, 600, [
            ('charcoal_tray', 'mesh', lathe([[0, 0], [0.38, 0], [0.4, 0.012], [0.4, 0.026], [0.385, rim], [0.378, 0.018], [0, 0.018]]), [0, 0, 0],
True)]),
        ('chrome_ball', 'tray', rim + 0.21 + 0.006, True, 120, [('polished_chrome', 'sphere', [0.21], [0, 0, 0], True)], (-0.2, 0.02)),
        ('gold_ball', 'tray', rim + 0.135 + 0.006, True, 250, [('satin_gold', 'sphere', [0.135], [0, 0, 0], True)], (0.21, -0.08)),
        ('cup', 'cup', 0.002, True, 500, [
            ('cup_saucer', 'mesh', lathe([[0, 0], [0.11, 0], [0.115, 0.009], [0.103, 0.018], [0, 0.018]]), [0, 0, 0],
True),
            ('coffee_cup', 'mesh', lathe([[0, 0.019], [0.064, 0.019], [0.074, 0.04], [0.079, 0.18], [0.075, 0.187], [0.069, 0.18], [0.065, 0.045], [0, 0.033]]), [0, 0, 0],
True),
            ('cup_handle', 'mesh', handle, [-0.086, 0, 0.113], True),
            ('coffee', 'mesh', trimesh.creation.cylinder(radius=0.069, height=0.002, sections=64), [0, 0, 0.159], False)]),
        # Pages with thin covers stacked flush on them are display-only; one enclosing box is the book's collider.
        ('book', 'book', 0.0235 + 0.002, True, 450, [
            ('book_pages', 'box', [0.155, 0.115, 0.0175], [0, 0, 0], False),
            ('forest_book_cover_bottom', 'box', [0.165, 0.125, 0.003], [0, 0, -0.0205], False),
            ('forest_book_cover_top', 'box', [0.165, 0.125, 0.003], [0, 0, 0.0205], False),
            ('book', 'box', [0.165, 0.125, 0.0235], [0, 0, 0], 'only')]),
        ('second_book', 'book', 0.047 + 0.0135 + 0.004, True, 450, [('second_book', 'box', [0.14, 0.1, 0.0135], [0, 0, 0], True)], (-0.03, 0.)),
        ('plant', 'plant', 0., False, None, [
            ('fluted_terracotta', 'mesh', lathe([[0, 0], [0.105, 0], [0.135, 0.24], [0.137, 0.255], [0.125, 0.261], [0.119, 0.245], [0.091, 0.025], [0, 0.025]]), [0, 0, 0],
True),
            ('pot_ridge', 'mesh', ridges, [0, 0, 0], False),
            ('soil', 'mesh', trimesh.creation.cylinder(radius=0.119, height=0.008, sections=48), [0, 0, 0.237], False),
            ('ficus_stems', 'mesh', trimesh.util.concatenate(stems), [0, 0, 0], False),
            *[(f'ficus_leaves_{k}', 'mesh', trimesh.util.concatenate(g), [0, 0, 0], False) for k, g in enumerate(leaves)]]),
    ]
    legs = [(f'graphite_table_leg_{i}', 'box', [0.0275, 0.0275, 0.36], [x, y, 0.38], True)
            for i, (x, y) in enumerate([(-0.97, -0.43), (-0.97, 0.43), (0.97, -0.43), (0.97, 0.43)])]
    result = [('table', [0, 0, 0], False, None, [('walnut_tabletop', 'box', [1.175, 0.59, 0.0375], [0, 0, 0.78], True), *legs])]
    for body, anchor, height, free, density, geoms, *offset in parts:
        dx, dy = (offset[0] if offset else (0., 0.))
        x, y = LAYOUT[anchor]
        scaled = []
        for name, kind, data, local, collide in geoms:
            if kind == 'mesh':
                data = data.copy()
                data.apply_scale(SCALE)
            else:
                data = [v * SCALE for v in data]
            scaled.append((name, kind, data, [v * SCALE for v in local], collide))
        lift = DROP * (2 if body == 'second_book' else 1) if free else 0.  # stacked items keep their spacing
        result.append((body, [x + dx * SCALE, y + dy * SCALE, TABLE_TOP + height * SCALE + lift], free, density, scaled))
    return result


def write_desk(source, table_solref=None, table_solimp=None):
    """Newton shows only non-colliding geoms, so every collider gets a hidden collision twin (group 3).

    Colliders use the same geometry as the display, except where one solid part is built from stacked display
    pieces (the book's pages and thin covers): those are display-only and the part gets one enclosing collision box (`collide='only'`
    entries emit just the collider). Stacked or overlapping thin colliders trap whatever is pressed past half their thickness;
    `ars.world.robots.colliders.thin_overlaps` reports them when the object pack is prepared. MuJoCo collides a mesh as
    its convex hull, so every
    colliding mesh goes through tools/assets/convex_decompose.py: convex parts stay one hull, concave
    ones (tray, cup body and handle, pot, lamp stem and shade) become CoACD convex pieces
    `<name>_collision_<k>`. Flat meshes resting on the table rely on MuJoCo multi-contact collision
    (ARS `solver_options.multiccd`, on by default). The table top takes contact priority so its
    MJCF-native solref/solimp (if given) set the stiffness of every contact with it.
    """
    model = source / 'desk'
    (model / 'meshes').mkdir(parents=True)
    assets, bodies = [], []
    for body, pos, free, density, geoms in desk_parts():
        lines = [f'    <body name="{body}" pos="{" ".join("%.6g" % v for v in pos)}">']
        if free:
            lines.append(f'      <freejoint name="{body}_root"/>')
        for name, kind, data, local, collide in geoms:
            place = 'pos="%s"' % ' '.join('%.6g' % v for v in local)
            mass = f' density="{density}"' if free else ''
            if kind == 'mesh':
                (model / 'meshes' / f'{name}.obj').write_text(obj_text(data), encoding='ascii')
                assets.append(f'    <mesh name="{name}" file="meshes/{name}.obj"/>')
                shape = f'type="mesh" mesh="{name}"'
                if collide:
                    for piece in sorted(COLLIDERS.glob(f'{name}_collision_*.obj'), key=lambda p: int(p.stem.rsplit('_', 1)[1])):
                        stem = piece.stem
                        shutil.copyfile(piece, model / 'meshes' / piece.name)
                        assets.append(f'    <mesh name="{stem}" file="meshes/{stem}.obj"/>')
                        lines.append(f'      <geom name="{stem}" type="mesh" mesh="{stem}" {place} group="3"{mass}/>')
            else:
                shape = f'type="{kind}" size="{" ".join("%.6g" % v for v in data)}"'
                if collide:
                    contact = ''
                    if name == 'walnut_tabletop':
                        contact = ' priority="1"' + (f' solref="{table_solref}"' if table_solref else '') + (
                            f' solimp="{table_solimp}"' if table_solimp else '')
                    lines.append(f'      <geom name="{name}_collision" {shape} {place} group="3"{mass}{contact}/>')
            if collide != 'only':
                lines.append(f'      <geom name="{name}" {shape} {place} contype="0" conaffinity="0" density="0"/>')
        lines.append('    </body>')
        bodies += lines
    xml = '\n'.join(['<mujoco model="renderer_desk">', '  <compiler angle="radian" meshdir="."/>', '  <asset>', *assets,
                     '  </asset>', '  <worldbody>', *bodies, '  </worldbody>', '</mujoco>', ''])
    (model / 'desk.xml').write_text(xml, encoding='utf-8')
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    subprocess.run([*git, 'init', '-q'], check=True)
    subprocess.run([*git, 'config', 'core.autocrlf', 'false'], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, '-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m',
                    'renderer_tests desk'], check=True)


def write_pack(folder):
    folder.mkdir(parents=True)
    (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
    manifest = dict(schema_version=2, id='renderer-desk', source='renderer-tests-example', entry='desk/desk.xml',
                    semantics='semantics.json', semantics_sha256=hashlib.sha256((folder / 'semantics.json').read_bytes()).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return folder / 'manifest.json'


def appearance(texture, hdr, lamp_power):
    brass, black, cream = [0.83, 0.54, 0.2], [0.016, 0.021, 0.025], [0.68, 0.59, 0.45]
    desk = 'desk/renderer_desk/worldbody/'
    material = lambda shapes, **kw: dict(shapes=desk + shapes, **kw)
    return {
        'schema': 'ars.render-appearance.v2',
        'environment': {'hdr': str(hdr), 'multiplier': 1.1, 'rotation_deg': 135.},
        'view': {'tone_mapper': 'ACES_1_3'},
        'key_light': False,
        # The spot sits just below the scaled bulb; intensity scales with distance squared to keep the pool's illuminance.
        'lights': [{'type': 'spot', 'position': [LAYOUT['lamp'][0] + LAMP_BULB[0] * SCALE, LAYOUT['lamp'][1],
                                                TABLE_TOP + LAMP_BULB[2] * SCALE - 0.02], 'direction': [0, 0, -1],
                    'inner_deg': 30., 'outer_deg': 67., 'range': 4. * SCALE, 'color': [1., 0.68, 0.34],
                    'intensity_cd': lamp_power * SCALE ** 2}],
        'materials': [
            dict(shapes='ground', base_color=[0.37, 0.32, 0.26], roughness=0.85),
            material('table/walnut_tabletop', base_color=[1., 1., 1.], roughness=0.32,
                     base_color_texture={'path': str(texture), 'projection': 'planar_xy', 'size': [2.4, 1.2]}),
            material('table/graphite_table_leg_*', base_color=black, roughness=0.32, metallic=0.65),
            material('lamp/warm_bulb', base_color=[1., 0.77, 0.41], roughness=0.3, emission_color=[1., 0.44, 0.128],
                     emission_strength=lamp_power / 683.),
            material('lamp/*', base_color=brass, roughness=0.21, metallic=1.),
            material('tray/*', base_color=black, roughness=0.34),
            material('chrome_ball/*', base_color=[0.86, 0.89, 0.92], roughness=0.055, metallic=1.),
            material('gold_ball/*', base_color=brass, roughness=0.18, metallic=1.),
            material('cup/coffee', base_color=[0.035, 0.012, 0.004], roughness=0.13),
            material('cup/*', base_color=cream, roughness=0.22),
            material('book/book_pages', base_color=[0.72, 0.68, 0.56], roughness=0.8),
            material('book/*', base_color=[0.055, 0.105, 0.09], roughness=0.8),
            material('second_book/*', base_color=[0.45, 0.22, 0.13], roughness=0.8),
            material('plant/fluted_terracotta', base_color=[0.34, 0.135, 0.072], roughness=0.8),
            material('plant/pot_ridge', base_color=[0.4, 0.17, 0.09], roughness=0.8),
            material('plant/soil', base_color=[0.025, 0.016, 0.009], roughness=1.),
            material('plant/ficus_stems', base_color=[0.075, 0.115, 0.025], roughness=0.6),
            *[material(f'plant/ficus_leaves_{k}', base_color=c, roughness=0.32, double_sided=True)
              for k, c in enumerate([[0.035, 0.16, 0.045], [0.065, 0.23, 0.064], [0.09, 0.27, 0.075]])],
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    external = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.cache')) / 'AgenticReal2Sim' / 'renderer-tests'
    parser.add_argument('--output-root', type=Path, default=external)
    parser.add_argument('--repo-root', type=Path, default=EXAMPLE.parents[2])
    parser.add_argument('--hdri', type=Path, default=HDR)
    parser.add_argument('--lamp-power', type=float, default=90., help='Nyx spot intensity in candela')
    parser.add_argument('--table-solref', default=TABLE_SOLREF, help='MJCF solref of the table top (priority contact)')
    parser.add_argument('--table-solimp', default=TABLE_SOLIMP, help='MJCF solimp of the table top (priority contact)')
    args = parser.parse_args()
    repo, root = args.repo_root.resolve(), args.output_root.resolve()
    if root.is_relative_to(repo):
        parser.error('--output-root must be outside the checkout')
    if args.hdri.resolve() == (HDR).resolve() and hashlib.sha256(args.hdri.read_bytes()).hexdigest() != HDR_SHA256:
        parser.error('bundled HDR hash mismatch')
    from scene import wood_texture
    out = root / 'franka-tabletop' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    write_desk(out / 'source', args.table_solref, args.table_solimp)
    pack = write_pack(out / 'packs' / 'renderer-desk')
    texture = out / 'walnut.png'
    wood_texture(texture)
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                 ground_height=0., contact_gap=0,
                 robots=[dict(name='arm', pack=(repo / 'content/robots/arms/franka-panda/manifest.json').as_posix(),
                              source_root=(repo / 'third_party/mujoco_menagerie').as_posix(), **FRANKA)],
                 objects=[dict(name='desk', pack=pack.as_posix(), pack_sha256=hashlib.sha256(pack.read_bytes()).hexdigest(),
                               source_root=(out / 'source').as_posix(), position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])])
    (out / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    (out / 'appearance.json').write_text(json.dumps(appearance(texture, args.hdri.resolve(), args.lamp_power), indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(schema='ars.franka-tabletop.v1', scene=str(out / 'scene.json'), appearance=str(out / 'appearance.json'), folder=str(out))))


if __name__ == '__main__':
    main()

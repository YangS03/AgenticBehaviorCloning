"""Product photo next to a Nyx render of the screwdriver model from the same viewpoint.

    python cad/compare.py <photo ba799de8-....jpg> --out <dir> [--device cuda:0] [--renderer nyx_reference]

The photo (800 x 800, a retailer's product picture, not in the repository) shows one driver from the button side with
a bit in the socket and the rear end of a second one. Its scale is 7.79 px/mm (tube 16.4 mm = 127.7 px), the nose tip
of the first driver is at pixel (285, 656.5), the rear end of the second at (582, 97). The scene puts two drivers in
those places in front of a white backdrop; the camera is 0.8 m away (the curvature of the
knob seam and the sleeve ends in the photo). Writes <out>/driver-compare.png (photo left, render right) and <out>/driver-sim.png.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import params as P  # noqa: E402
import scene  # noqa: E402

SIZE = 800
PX_PER_M = 7790.0
NOSE_PX, REAR_PX = (285.0, 656.5), (582.0, 97.0)
NOSE_Z = 0.12            # height of the first driver's nose tip in the scene
DISTANCE = 0.8
# Bead-blasted anodised aluminium, darker knurled sleeve, black nose, plastic pad in a glossy rim, printed marks, steel
# bit; linear RGB read off the product photos.
DRIVER_MATERIALS = [
    dict(shapes='*/drv_v_shell*', base_color=[.085, .085, .09], metallic=.85, roughness=.55),
    dict(shapes='*/drv_v_sleeve*', base_color=[.06, .06, .063], metallic=.85, roughness=.5),
    dict(shapes='*/spin_v_nose*', base_color=[.035, .035, .037], metallic=.85, roughness=.5),
    dict(shapes='*/drv_v_bezel*', base_color=[.012, .012, .013], metallic=0., roughness=.45),
    dict(shapes='*/*_v_pad*', base_color=[.03, .03, .032], metallic=0., roughness=.7),
    dict(shapes='*/*_v_mark*', base_color=[.3, .3, .3], metallic=0., roughness=.6),
    dict(shapes='*/drv_v_cap*', base_color=[.015, .015, .016], metallic=0., roughness=.45),
    dict(shapes='*/bit_v*', base_color=[.27, .27, .28], metallic=1., roughness=.4)]
LOOK = dict(schema='ars.render-appearance.v2', key_light=False, view=dict(tone_mapper='ACES_1_3', exposure_ev=0.),
            lights=[dict(type='directional', direction=[-1., .6, -.45], color=[1., 1., 1.], intensity_lux=8.),
                    dict(type='directional', direction=[-1., -.9, -.1], color=[1., 1., 1.], intensity_lux=1.)],
            materials=[*DRIVER_MATERIALS,
                       dict(shapes='*backdrop*', base_color=[1., 1., 1.], roughness=1., emission_color=[1., 1., 1.], emission_strength=.006),
                       dict(shapes='*table*', base_color=[1., 1., 1.], roughness=1.)])


def model_xml():
    """Two drivers standing nose down (frames: z up, button towards the camera on +x), the bit in the first socket."""
    p = P.nominal()
    sr = 2 * p.dt
    first = scene._driver(p, sr, 0.998)
    second = re.sub(r' name="([^"]+)"', r' name="\1_b"', first)   # a second copy: unique names, the same meshes
    return f'''<mujoco model="driver-compare">
 <asset>{scene._assets()}</asset>
 <default><default class="drv"><geom/></default><default class="bit"><geom density="7850"/></default>
  <default class="screw"><geom/></default><default class="board"><geom/><default class="base"><geom/></default></default></default>
 <worldbody>
  <geom name="table" type="plane" size="1 1 0.1"/>
  <geom name="backdrop" type="box" pos="-0.4 0 0.5" size="0.005 1.5 0.6"/>
  {first}{second}{scene._bit(p)}
 </worldbody>
 <actuator><general name="motor" joint="spin"/><general name="motor_b" joint="spin_b"/></actuator>
</mujoco>'''


def pack(work):
    spec = mujoco.MjSpec.from_string(model_xml())
    y_b = (REAR_PX[0] - NOSE_PX[0]) / PX_PER_M
    z_b = NOSE_Z + (NOSE_PX[1] - REAR_PX[1]) / PX_PER_M - P.DRV_L
    for name, pos, quat in (('driver', (0, 0, NOSE_Z), (1, 0, 0, 0)), ('driver_b', (0, y_b, z_b), (1, 0, 0, 0)),
                            ('bit', (0, 0, NOSE_Z + P.SOCKET_D), (0, 1, 0, 0))):
        body = spec.body(name)
        body.pos, body.quat = pos, quat
    root = work / 'pack'
    shutil.rmtree(root, ignore_errors=True)
    (root / 'scene').mkdir(parents=True)
    for mesh in spec.meshes:
        if mesh.file:
            shutil.copy(mesh.file, root / 'scene')
            mesh.file = Path(mesh.file).name
    spec.meshdir = str(root / 'scene')
    m = spec.compile()
    home = f'<keyframe><key name="home" qpos="{" ".join(f"{v:.9g}" for v in m.qpos0)}"/></keyframe>'
    xml = spec.to_xml().replace(f' meshdir="{spec.meshdir}"', '').replace('</mujoco>', home + '</mujoco>')
    (root / 'scene/model.xml').write_text(xml)
    (root / 'semantics.json').write_text(json.dumps(dict(home='home')))
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(
        schema_version=2, id='driver-compare', source='agent', entry='scene/model.xml', semantics='semantics.json',
        semantics_sha256=hashlib.sha256((root / 'semantics.json').read_bytes()).hexdigest(), overrides=[])))
    return manifest


def camera():
    """Looks along -x; picture right is +y. The picture centre is the photo's centre pixel."""
    from scipy.spatial.transform import Rotation
    centre = np.array([0., (SIZE / 2 - NOSE_PX[0]) / PX_PER_M, NOSE_Z + (NOSE_PX[1] - SIZE / 2) / PX_PER_M])
    forward, right = np.array([-1., 0., 0.]), np.array([0., 1., 0.])
    f = PX_PER_M * DISTANCE
    return dict(id='front', model='pinhole', width=SIZE, height=SIZE,
                intrinsics=dict(fx=f, fy=f, cx=(SIZE - 1) / 2, cy=(SIZE - 1) / 2),
                mount=dict(kind='world', position=(centre - DISTANCE * forward).tolist(),
                           quaternion=Rotation.from_matrix(np.column_stack([right, np.cross(forward, right), forward])).as_quat().tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('photo')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--renderer', default='nyx_reference')
    args = parser.parse_args()
    from PIL import Image, ImageDraw, ImageFont
    from ars.app.runtime.media.recording import render_recording
    out = Path(args.out).resolve()
    work = out / 'driver-compare-render'
    work.mkdir(parents=True, exist_ok=True)
    manifest = pack(work)
    document = dict(schema_version=1, solver='mujoco', control_hz=50, substeps=2, contact_gap=0, bodies=[],
                    robots=[dict(name='rig', pack=str(manifest), source_root=str(manifest.parent),
                                 position=[0, 0, 0], quaternion=[0, 0, 0, 1])],
                    camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera()]))
    (work / 'scene.json').write_text(json.dumps(document, indent=1))
    (work / 'appearance.json').write_text(json.dumps(LOOK, indent=1))
    summary = render_recording(None, {'front': work / 'still.mp4'}, scene=work / 'scene.json', renderer=args.renderer,
                               size=(SIZE, SIZE), device=args.device, cache=work / 'cache', appearance=work / 'appearance.json',
                               overlay=False)
    still = Path(summary['front']['stills'][0]['path'])
    sim = Image.open(still).convert('RGB')
    sim.save(out / 'driver-sim.png')
    photo = Image.open(args.photo).convert('RGB').resize((SIZE, SIZE))
    sheet = Image.new('RGB', (2 * SIZE + 20, SIZE + 36), 'white')
    sheet.paste(photo, (0, 36))
    sheet.paste(sim, (SIZE + 20, 36))
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=18)
    draw.text((8, 8), 'product photo (retailer picture, Xiaomi MJDDLSD003QW)', fill='black', font=font)
    draw.text((SIZE + 28, 8), f'simulation model, {args.renderer}, same scale and viewpoint', fill='black', font=font)
    sheet.save(out / 'driver-compare.png')
    print(json.dumps(dict(compare=str(out / 'driver-compare.png'), still=str(still), status=summary['front'].get('status'))))


if __name__ == '__main__':
    main()

"""Run from the checkout with PYTHONPATH=src. Outputs a scene and an MP4 under the supplied directory."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import bag
from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers


def kitchen(root, mode):
    import xml.etree.ElementTree as et
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kitchen-pour'))
    import build_scene as assets
    def pack(name, xml, pos, active=False, pin=True):
        path, sha = assets._write_pack(root/name, name, xml, active=active)
        return dict(name=name, pack=str(path), **({'pack_sha256': sha} if pin else {}), source_root=str(path.parent), position=pos)
    raw = bag.scene(root, bag.carriage(root/'arm', .045 if mode == 'pour' else 0.), 300)
    raw['lighting'] = dict(key_light=False, lights=[
        dict(type='point', position=[.14,-.39,.60], range=2., color=[1.,.87,.74], intensity_cd=2.6),
        dict(type='point', position=[.74,.06,.49], range=2., color=[.77,.92,1.], intensity_cd=1.2)])
    # The bag and the pour stand rest on the prep board. Its top is 16 mm above the counter, where the ground plane is.
    raw['ground_height'] = .095
    raw['objects'] = [pack('kitchen_room', assets.build_room_xml(), [.33,-.28,-.785])]
    if mode == 'pour':
        rig = et.fromstring(assets.build_pour_rig_xml(False))
        world = rig.find('worldbody')
        world.remove(world.find("body[@name='receiver']"))
        # Raise the pivot so the upright cup clears the open bag.
        for side in ('f','b'):
            post = world.find(f".//geom[@name='stand_post_{side}']")
            post.set('pos', post.get('pos').replace('0.095', '0.135'))
            post.set('size', '0.006 0.130')
        world.find(".//geom[@name='stand_axle']").set('pos', '-0.044 0 0.260')
        world.find("body[@name='cup']").set('pos', '-0.086 0 0.170')
        stand = world.find("body[@name='stand']")
        cup = world.find("body[@name='cup']")
        world.remove(cup)
        stand.append(cup)
        et.SubElement(stand, 'joint', name='rail', type='slide', axis='1 0 0', range='-.12 .12')
        et.SubElement(rig.find('actuator'), 'position', name='aim', joint='rail',
                      kp='5000', kv='160', ctrlrange='-.12 .12')
        raw['robots'].append(pack('pour_rig', et.tostring(rig, encoding='unicode'), [.373,-.04,.111], True, pin=False))
        raw['particles'][0].update(spacing_m=.007, fill=dict(container='pour_rig/cup', volume_ml=130))
        raw['cloth_uipc']['cloths'] = [bag.pouch(root, True)]
    return raw


def inset(rgb, shell, points, volume):
    """Front projection in a frame that follows the rim, including the actual particle centres."""
    from PIL import Image, ImageDraw, ImageFilter
    image = Image.fromarray(rgb)
    panel = Image.new('RGB',(184,208),'#0d2131')
    rim = shell.positions.mean(0)
    rim[2] = shell.positions[:,2].max()
    def project(q):
        return np.rint([92,49]+(q-rim)[:,[0,2]]*[1020,-1020]).astype(int)
    mask = Image.new('L',panel.size)
    draw = ImageDraw.Draw(mask)
    for tri in project(shell.positions)[shell.fabrics[0].faces]:
        draw.polygon(tri.ravel().tolist(), fill=255)
    panel.paste('#234252', mask=mask)
    draw = ImageDraw.Draw(panel)
    for x,y in project(points):
        draw.ellipse((x-3,y-3,x+3,y+3),fill='#55ccef')
    panel.paste('#d2e9ed',mask=mask.filter(ImageFilter.FIND_EDGES))
    draw.rectangle((0,0,184,26),fill='#0d2131')
    draw.text((11,7), f'WATER IN BAG    {volume:.0f} mL', fill='white')
    image.paste(panel,(568,288))
    return np.asarray(image)


def run(root, mode, backend, steps):
    import av
    raw = kitchen(root, mode)
    path = root/'scene.json'
    path.write_text(json.dumps(raw, indent=2))
    e = compile_scene(load_project(path)[0], device='cuda:0', use_cuda_graph=True,
                      cache=Path(os.environ['ARS_CACHE_ROOT']))
    u = effect(e, 'cloth_uipc')
    spec = renderers({**os.environ, 'ARS_RENDER_OVRTX':'1'})[backend]
    renderer = spec.create(e, root/backend)
    w,h = 768,512
    centre = (.46 if mode == 'carry' else .395, -.04, .235 if mode != 'squeeze' else .195)
    if mode == 'pour':
        centre = (.385,-.04,.278)
    focal = 590. if mode == 'pour' else 790.
    eye = (.62,-.56,.385)
    if mode == 'grasp':
        eye, centre = (.66,-.131,.300), (.41,-.04,.286)
        focal = 1180.
    view = dict(width=w, height=h, intrinsics=dict(fx=focal, fy=focal, cx=(w-1)/2, cy=(h-1)/2),
                world_from_optical=look_at_matrix(eye, centre).tolist(),
                options=dict(spp=16, denoise=True))
    with av.open(str(root/f'water-bag-{mode}-{backend}.mp4'), 'w') as movie:
        stream = movie.add_stream('libx264', rate=24)
        stream.width,stream.height,stream.pix_fmt = w,h,'yuv420p'
        for i in range(steps):
            bag.control(e, i, mode)
            if i%3:
                continue
            with e.read_state() as state:
                image = renderer.capture(state, view)[0]['color']
            rgb = np.asarray(image.cpu() if hasattr(image,'cpu') else image)[...,:3]
            if rgb.dtype != np.uint8:
                rgb = (np.clip(rgb,0,1)*255).astype(np.uint8)
            volumes = e.snapshot()['particle_regions']['water']['volumes_ml']
            if mode != 'grasp':
                rgb = inset(rgb, u, e.state_0.particle_q.numpy(), volumes['bag'])
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')):
                movie.mux(packet)
            if i%15 == 0:
                print(i, volumes, u.positions[:,2].min(),
                      e.state_0.particle_q.numpy().mean(0), flush=True)
        for packet in stream.encode():
            movie.mux(packet)
    renderer.close()
    e.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('mode', choices=['carry','squeeze','pour','grasp'])
    parser.add_argument('--renderer', default='nyx_fast')
    parser.add_argument('--steps', type=int, default=330)
    args = parser.parse_args()
    run(args.directory.resolve(), args.mode, args.renderer, args.steps)

"""Render the measured trajectory with visual-only meshes from props.py."""
import json
from ars.base.records.example_assets import example_assets

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ars.world.robots.grasp.thin_motion import PinchRun, PinchWorld


def load_props(path=None):
    path = path or example_assets("thin-pinch") / "props.json"
    return json.loads(path.read_text())


def record(model, world, plan, args):
    meshes = load_props(args.props)

    class Display(PinchWorld):
        def _add_support(self, spec, sup_z):
            super()._add_support(spec, sup_z)
            spec.visual.global_.offwidth = 960
            spec.visual.global_.offheight = 540
            spec.visual.map.znear = .001
            spec.visual.rgba.haze = [.09, .13, .18, 1]
            spec.visual.headlight.ambient = [.48]*3
            spec.visual.headlight.diffuse = [.65]*3
            obj = spec.body('_grasp_obj')
            for g in obj.geoms:
                g.rgba[3] = 0

            def mesh(name, rgb, parent=obj, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
                vertices, faces = meshes[name]
                spec.add_mesh(name=name, uservert=vertices, userface=faces)
                parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=pos, quat=quat,
                                rgba=[*rgb, 1], contype=0, conaffinity=0, mass=0)

            for name, items in [('_grasp_support', [('top', [.35, .23, .16]), ('trim', [.75, .53, .28])]),
                                ('_stop', [('stop', [.22, .3, .35])])]:
                if name == '_stop' and self.support.wall_m is None:
                    continue
                g = spec.geom(name)
                g.rgba[3] = 0
                for part, color in items:
                    mesh(part, color, spec.worldbody, g.pos, g.quat)
            mm = int(args.mm)
            gold = [.97, .66, .23]
            mesh(f'{args.shape}{mm}', dict(card=[.05, .55, .62], washer=[.7, .8, .85], coin=gold)[args.shape])
            if args.shape == 'coin':
                mesh(f'rim{mm}', [1., .85, .53])
                for i in range(3):
                    mesh(f'mark{mm}_{i}', [.62, .3, .06])
            if args.shape == 'card':
                mesh(f'chip{mm}', gold)
                mesh(f'stripe{mm}', [.06, .18, .25])

    view = Display(world.hand, world.obj, world.support)
    m = view.mj_model
    data = mujoco.MjData(m)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = args.azimuth, -22, .17
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 20)
    run = PinchRun(model, world, plan)
    with av.open(str(args.clip), 'w') as video, mujoco.Renderer(m, 540, 960) as renderer:
        stream = video.add_stream('libx264', rate=25)
        stream.width, stream.height, stream.pix_fmt = 960, 540, 'yuv420p'
        stream.options = {'crf': '17', 'threads': '2'}

        def draw(_, d):
            if round(d.time*1000) % 20:
                return
            data.qpos[:] = d.qpos
            mujoco.mj_forward(m, data)
            xyz = data.xpos[view.obj_bid]
            camera.lookat[:] = xyz+[.005, 0, .011]
            renderer.update_scene(data, camera)
            image = Image.fromarray(renderer.render())
            label = 'LEAP' if args.pack.startswith('leap') else 'Allegro'
            lift = (xyz[2]-world.obj.world_pos[2])*1000
            pen = ImageDraw.Draw(image)
            pen.rectangle((0, 0, 960, 44), fill='#142432')
            pen.text((18, 10), f'{label}    /    {args.mm:g} mm {args.shape}    /    {plan.strategy}', font=font)
            pen.text((766, 10), f'Lift   {lift:5.1f} mm', fill='#83e6df', font=font)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                video.mux(packet)

        print(run.execute(draw))
        for packet in stream.encode():
            video.mux(packet)

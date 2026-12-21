"""Use --demo fluff for a press and three pats or --demo stack for a two-pillow drop.
Default scripted Panda: carry a 1 kg box onto the cotton cushion and let go (it sinks and dents the fill), then pick the
neck-roll pillow by squeezing it and lift it. Prints the readouts and, with --video, renders the run with Nyx.

python run.py [--device cuda:0] [--video out.mp4] [--menagerie <checkout>]
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.asarray(v, float)
    return v + 2. * np.cross(u, np.cross(u, v) + w * v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', choices=('carry', 'fluff', 'stack'), default='carry')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--menagerie', type=Path)
    args = parser.parse_args()
    if args.video:
        os.environ.setdefault('ARS_RENDER_APPEARANCE', str(HERE / 'appearance.json'))
    import sys
    sys.path.insert(0, str(HERE))
    from scene import BOX, TABLE_TOP, CUSHION, PILLOW, scene
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.world.robots.tcp import TcpSolver, descriptors, pose
    from ars.world.scene.compiler import compile_scene

    ctx = RunContext.create(task_id='example-cushions', candidate_commit='0' * 40, repository=HERE.parents[2])
    path = ctx.temporary / 'cushions.json'  # robot packs resolve through the project loader
    path.write_text(json.dumps(scene(args.menagerie, args.demo)))
    e = compile_scene(load_project(path)[0], device=args.device, use_cuda_graph=False, cache=ctx.cache)
    d = {x['instance']: x for x in descriptors(e)}['arm']
    ik, grip = TcpSolver(e, 'arm'), d['channels']['gripper']['actuators'][0]
    q0 = pose(e, d)[3:]
    # Fingers close along the hand's y axis: turn the hand so they close across world y (the pillow lies along x).
    if abs(rotate(q0, (0., 1., 0.))[1]) < .7:
        q0 = quat_mul([0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)], q0)
    spans = {name: (start, end) for name, start, end in e.particle_spans}

    render, frames = None, []
    if args.video:
        from ars.world.render import registry
        backend = registry.renderers()['nyx_fast'].create(e, ctx.temporary / 'nyx')
        width, height = 960, 540
        f = height / 2. / math.tan(math.radians(24.))
        eye, target = np.array([1.35, -.55, .85]), np.array([.45, .08, .28])
        if args.demo == 'fluff':
            eye, target = np.array([.82, -.12, .46]), np.array([.48, 0., .30])
        elif args.demo == 'stack':
            eye, target = np.array([.93, -.08, .405]), np.array([.48, 0., .35])
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, (0., 0., 1.))
        right /= np.linalg.norm(right)
        pose_matrix = np.eye(4)
        pose_matrix[:3, 0], pose_matrix[:3, 1], pose_matrix[:3, 2], pose_matrix[:3, 3] = right, np.cross(forward, right), forward, eye
        view = dict(width=width, height=height, intrinsics=dict(fx=f, fy=f, cx=(width - 1) / 2., cy=(height - 1) / 2.),
                    world_from_optical=pose_matrix.tolist(),
                    options={o.name: o.default for o in registry.renderers()['nyx_fast'].options})

        def render():
            with e.read_state() as state:
                frames.append(np.asarray(backend.capture(state, view)[0]['color'], dtype=np.uint8)[..., :3].copy())

    state = dict(step=0, opening=255.)

    def move(target, steps, opening=None):
        start, begin = np.asarray(pose(e, d)[:3]), state['opening']
        for i in range(steps):
            f = (i + 1) / steps
            inputs = {}
            if target is not None and (i % 2 == 0 or i == steps - 1):
                inputs.update(ik.solve(list(start + (np.asarray(target) - start) * min(1., f * 1.25)) + list(q0))['inputs'])
            if opening is not None:
                state['opening'] = inputs[grip] = begin + (opening - begin) * f
            if inputs:
                e.robots.set_actuator_controls('arm', inputs)
            e.step()
            state['step'] += 1
            if render and state['step'] % 2 == 0:
                render()

    def particles(name):
        start, end = spans[name]
        return e.state_0.particle_q.numpy()[start:end]

    if args.demo == 'fluff':
        def loft():
            return round(float(np.ptp(particles('cushion')[:, 2])), 5)

        def press(height, steps):
            move((.48, 0., TABLE_TOP + height), steps)

        move(None, 20, 0.)
        press(.22, 45)
        rest = loft()
        press(.05, 30)
        move(None, 24)
        press(.20, 24)
        move(None, 60)
        dented = loft()
        pats = []
        for _ in range(3):
            press(.065, 16)
            press(.20, 16)
            move(None, 10)
            pats.append(loft())
        move(None, 60)
        readout = dict(rest_m=rest, dented_m=dented, pats_m=pats, final_m=loft(), loft_fraction=loft() / rest)
    elif args.demo == 'stack':
        initial = particles('pillow').copy()
        centre = (np.abs(initial[:, :2] - [.48, 0.]) < .01).all(axis=1)
        ends = np.abs(initial[:, 1]) > np.max(initial[:, 1]) - .001

        def crown(q):
            return float(q[centre, 2].mean() - q[ends, 2].mean())

        move(None, 90)
        readout = dict(lower_thickness_m=float(np.ptp(particles('cushion')[centre, 2])),
                       upper_bend_m=crown(particles('pillow')) - crown(initial))
    else:
        labels = list(e.model.body_label)
        box = next(i for i, label in enumerate(labels) if label.split('/')[-1] == 'box')
        move(None, 30, 255.)  # settle
        top = float(particles('cushion')[:, 2].max())
        rest_pillow = particles('pillow')
        bx, by, bz = e.state_0.body_q.numpy()[box, :3]
        move((bx, by, bz + .15), 60)
        move((bx, by, bz + .005), 45)
        move(None, 40, 0.)  # close on the box
        carry = top + BOX + .10
        move((bx, by, carry), 45)
        move((CUSHION['position'][0], CUSHION['position'][1], carry), 60)
        move((CUSHION['position'][0], CUSHION['position'][1], top + BOX - .01), 40)
        move(None, 30, 255.)  # let go: the box sinks into the cushion
        move((CUSHION['position'][0], CUSHION['position'][1], top + .20), 40)
        move(None, 60)
        sink = top - (float(e.state_0.body_q.numpy()[box, 2]) - BOX)
        px, py, pz = PILLOW['position']
        move((px, py, pz + .20), 60)
        move((px, py, pz + PILLOW['size'][2] / 2 + .005), 45)
        move(None, 50, 0.)  # squeeze the pillow
        move((px, py, pz + .20), 45)
        move(None, 60)
        held = particles('pillow')
        middle = np.abs(rest_pillow[:, 0] - px) < .03
        readout = dict(box_sink_m=round(sink, 4), cushion_loft_m=round(top - CUSHION['position'][2], 4),
                       pillow_lift_m=round(float(held[:, 2].min() - rest_pillow[:, 2].min()), 4),
                       pillow_waist_squeeze=round(1. - float(np.ptp(held[middle, 1]) / np.ptp(rest_pillow[middle, 1])), 3),
                       diagnostics=e.diagnostics()['fba'].get('plasticity'), steps=state['step'])
    print(json.dumps(readout))
    if args.video and frames:
        import av
        args.video.parent.mkdir(parents=True, exist_ok=True)
        container = av.open(str(args.video), mode='w')
        stream = container.add_stream('h264', rate=30)
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], 'yuv420p'
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')))
        container.mux(stream.encode())
        container.close()
    e.close()


if __name__ == '__main__':
    main()

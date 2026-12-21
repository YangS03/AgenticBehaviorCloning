"""Videos of a trained SGS RL policy: deterministic rollouts from chosen expert time bins, rendered pose-only (nyx_fast).

    python policy_video.py scene <training scene root> <render scene root>
    python policy_video.py rollout <run_dir> <task.json> <reset_set.json> <cache> --model M.pt
        --bins 6,15,0 [--per 8] [--spec RL_SPEC] [--device cuda:0] --out DIR
    python policy_video.py render DIR --scene <render root>/scene.json [--camera ov] [--wrist wrist] [--size 1280 720]
        [--speed 1] [--only bin8] [--label TEXT] [--device cuda:0]

scene: a render scene root next to the training one (symlinked files; scene.json keeps the bodies and gets only the
cameras wrist (YAM D405 on tcp_site), ov and ovw (look-at overviews of the SGS board)).

rollout: the env and PPO config are the run's own (rl_task.json), like the evaluator; --spec swaps in that rl-spec's
task.randomization (none = nominal). For each listed bin, --per reset rows spread over the bin run one episode each with
the actor mean. Writes DIR/episodes.json (all outcomes) and, per bin, one ars.samples.v1 file of body_q per policy step:
a success when the bin has one (the median-length one), else the first episode. A bin written as 0:any takes the first
episode whatever its outcome.

render: per samples file, the overview camera and (if given) a robot-mounted camera rendered in one pass, poses
interpolated to 30 fps, composed into one mp4 (wrist inset bottom right) with a caption: task, bin, step, outcome.
--speed is recorded seconds per video second (0.5 = slow motion); --only bin8,bin0 renders those picks only.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np


def rollout(args):
    import torch
    from ars.base.contracts.validate import read_json
    from ars.base.records.samples import write_samples
    from ars.app.learning.ppo import runner as _ppo
    from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
    from ars.base.tasks.definition import load_task

    dev = args.device
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    task = load_task(args.task)
    rs = ResetSet(args.reset_set, dev)
    rl = read_json(args.run / 'rl_task.json')
    if rl['init_state']['reset_set'] != rs.sha256:
        raise SystemExit('reset set differs from the run')
    if args.spec is not None:  # as the evaluator's --spec
        from ars.app.learning.ppo.evaluate import with_spec
        rl = with_spec(rl, read_json(args.spec))
    cfg = _ppo._merge(_ppo.DEFAULT_PPO, rl['method']['config'])
    cfg['seed'] = 0
    labels = [f"bin{r['provenance']['time_bin']}" if f == 'trajectory' else f for f, r in zip(rs.families, rs.manifest['index'])]
    wanted = [(b.split(':')[0], b.endswith(':any')) for b in args.bins.split(',')]
    states, strata = [], []
    for b, _ in wanted:
        ids = [i for i, label in enumerate(labels) if label == f'bin{b}']
        if not ids:
            raise SystemExit(f'bin {b} has no rows')
        rows = [ids[int(round(k))] for k in np.linspace(0, len(ids) - 1, min(args.per, len(ids)))]
        states += rows
        strata += [f'bin{b}'] * len(rows)
    W = len(states)
    torch.manual_seed(0)
    env = RLEnv(task, rl, rs, worlds=W, device=dev, cache=str(args.cache), gamma=cfg['algorithm']['gamma'], seed=0)
    chosen = torch.tensor(states, device=dev)
    env.sampler.sample = lambda n: chosen[:n]
    env.sampler.sample_where = lambda mask: env.state_of
    last = {}
    record_where = env.sampler.record_where

    def _record(mask, ids, successes):
        last['success'] = successes.to(torch.bool).clone()
        return record_where(mask, ids, successes)

    env.sampler.record_where = _record
    reset_where = env._reset_where

    def _capture(mask):
        last['body_q'] = env.execution.observe_tensors()['body_q'].clone()
        return reset_where(mask)

    env._reset_where = _capture
    runner = _ppo._runner_class()(env, copy.deepcopy(cfg), log_dir=None, device=dev)
    names = env.execution.snapshots()[0]['body_names']
    runner.load(str(args.model))
    policy = runner.get_inference_policy(device=dev)
    torch.manual_seed(0)
    obs, _ = env.reset()
    active = torch.ones(W, dtype=torch.bool, device=dev)
    success = torch.zeros(W, dtype=torch.bool, device=dev)
    timeout = torch.zeros(W, dtype=torch.bool, device=dev)
    dropped = torch.zeros(W, dtype=torch.bool, device=dev)
    length = torch.zeros(W, dtype=torch.long, device=dev)
    frames = [env.execution.observe_tensors()['body_q'].clone().cpu()]
    started = time.time()
    with torch.no_grad():
        for _ in range(env.max_episode_length + 1):
            obs, reward, done, extras = env.step(policy(obs))
            length += active.long()
            ended = done & active
            success |= last['success'] & ended
            timeout |= ended & extras['time_outs'].bool() & ~success
            dropped |= ended & ~success & extras['dropped']
            frames.append(torch.where(active.cpu()[:, None, None], last['body_q'].cpu(), frames[-1]))
            active &= ~done
            if not active.any():
                break
    stack = torch.stack(frames).numpy()
    dt = env.decimation / env.control_hz
    episodes = []
    for w in range(W):
        o = ('success' if success[w] else 'timeout' if timeout[w] else 'drop' if dropped[w] else 'fault')
        episodes.append(dict(world=w, stratum=strata[w], state=states[w], outcome=o, length=int(length[w])))
    picks = []
    for b, anyway in wanted:
        E = [e for e in episodes if e['stratum'] == f'bin{b}']
        won = sorted((e for e in E if e['outcome'] == 'success'), key=lambda e: e['length'])
        e = E[0] if anyway or not won else won[len(won) // 2]
        samples = [dict(time_s=k * dt, step=k * env.decimation, generation=0, body_names=names,
                        body_q=stack[k, e['world']].astype(np.float64).tolist()) for k in range(e['length'] + 1)]
        path = out / f"bin{b}-w{e['world']}-{e['outcome']}-samples.npz"
        write_samples(path, samples)
        picks.append(dict(e, samples=path.name, bin_success=float(np.mean([x['outcome'] == 'success' for x in E])), n=len(E)))
    doc = dict(run=str(args.run), model=str(args.model), iteration=int(args.model.stem.split('_')[-1]),
               spec=str(args.spec) if args.spec else None, mode='det', policy_dt_s=dt, decimation=env.decimation,
               max_episode_length=env.max_episode_length, wall_s=time.time() - started, episodes=episodes, picks=picks)
    (out / 'episodes.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(dict(picks=picks, wall_s=doc['wall_s'])), flush=True)
    env.close()


def upsample(samples, factor):
    """Poses between policy steps: positions linear, quaternions normalised linear (shortest arc)."""
    out = []
    for a, b in zip(samples, samples[1:]):
        qa, qb = np.asarray(a['body_q']), np.asarray(b['body_q'])
        rot_b = np.where((np.sum(qa[:, 3:] * qb[:, 3:], 1) < 0)[:, None], -qb[:, 3:], qb[:, 3:])
        for k in range(factor):
            s = k / factor
            q = qa * (1 - s) + np.concatenate((qb[:, :3], rot_b), 1) * s
            q[:, 3:] /= np.linalg.norm(q[:, 3:], axis=1, keepdims=True)
            out.append(dict(a, time_s=a['time_s'] + s * (b['time_s'] - a['time_s']), body_q=q.tolist(), policy_step=a['step']))
    out.append(dict(samples[-1], policy_step=samples[-1]['step']))
    return out


def render(args):
    import av
    from PIL import Image, ImageDraw, ImageFont
    from ars.app.runtime.media.recording import render_recording
    from ars.base.records.samples import read_samples, write_samples
    from ars.base.project.media import Video
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / 'sgs-gear'))
    from render import APPEARANCE  # noqa: E402  (sgs-gear/render.py look)

    folder = args.dir.resolve()
    doc = json.loads((folder / 'episodes.json').read_text())
    dt, decimation = doc['policy_dt_s'], doc['decimation']
    appearance = folder / 'appearance.json'
    appearance.write_text(json.dumps(APPEARANCE, indent=1) + '\n', encoding='utf-8')
    font = ImageFont.truetype('DejaVuSans.ttf', 26) if args.font is None else ImageFont.truetype(str(args.font), 26)
    small = ImageFont.truetype('DejaVuSans.ttf', 20) if args.font is None else ImageFont.truetype(str(args.font), 20)
    factor = max(1, round(args.fps * dt / args.speed))
    report = []
    for pick in doc['picks']:
        if args.only and pick['stratum'] not in args.only.split(','):
            continue
        source = read_samples(folder / pick['samples'])
        dense = upsample(source, factor)
        for i, s in enumerate(dense):
            s['step'] = i
        stem = folder / pick['samples'].replace('-samples.npz', '')
        dense_path = Path(f'{stem}-dense-samples.npz')
        write_samples(dense_path, [{k: v for k, v in s.items() if k != 'policy_step'} for s in dense])
        views = {args.camera: Path(f'{stem}-{args.camera}.mp4')}
        if args.wrist:
            views[args.wrist] = Path(f'{stem}-{args.wrist}.mp4')
        width, height = args.size
        inset_h = height * 3 // 8
        rendered = render_recording(dense_path, views, scene=args.scene, renderer='nyx_fast', fps=args.fps,
                                    speed=args.speed,
                                    size=(width, height), heights={args.wrist: inset_h} if args.wrist else None,
                                    device=args.device, cache=args.cache, appearance=appearance, overlay=False,
                                    encoder=dict(crf=18, preset='medium'))
        streams = {}
        for name, path in views.items():
            with av.open(str(path)) as container:
                streams[name] = [f.to_image() for f in container.decode(container.streams.video[0])]
        from ars.app.runtime.media.recording import frame_indices, timeline
        index = frame_indices(timeline(dense), args.fps, args.speed)
        final = Path(f'{stem}.mp4' if args.name is None else folder / f"{args.name}-{pick['stratum']}.mp4")
        video = Video(final, (width, height), args.fps, crf=args.crf, preset='medium')
        total = pick['length']
        outcome = pick['outcome']
        for n, base in enumerate(streams[args.camera]):
            frame = base.convert('RGB').resize((width, height)) if base.size != (width, height) else base.convert('RGB')
            if args.wrist and n < len(streams[args.wrist]):
                inset = streams[args.wrist][n].convert('RGB')
                x, y = width - inset.width - 16, height - inset.height - 16
                ImageDraw.Draw(frame).rectangle((x - 3, y - 3, x + inset.width + 2, y + inset.height + 2), fill=(230, 230, 230))
                frame.paste(inset, (x, y))
                ImageDraw.Draw(frame).text((x + 6, y + 4), 'wrist camera', font=small, fill=(255, 255, 255))
            step = dense[int(index[min(n, len(index) - 1)])]['policy_step'] // decimation
            ended = step >= total
            lines = [f"{args.label}   |   start bin {pick['stratum'][3:]} (bin SR {pick['bin_success']:.2f}, n={pick['n']})",
                     f"policy step {step}/{total}  ({step * dt:5.1f} s)   deterministic, nominal (no DR)"
                     + (f'   x{args.speed:g}' if args.speed != 1 else ''),
                     f"episode outcome: {outcome.upper()} at step {total}" + ('   (reached)' if ended else '')]
            draw = ImageDraw.Draw(frame, 'RGBA')
            draw.rectangle((0, 0, width, 112), fill=(0, 0, 0, 150))
            colour = (120, 230, 120) if outcome == 'success' else (255, 120, 110)
            for k, line in enumerate(lines):
                draw.text((16, 8 + 34 * k), line, font=font, fill=colour if k == 2 else (255, 255, 255))
            for _ in range(int(args.fps * args.lead) + 1 if n == 0 else 1):  # the first frame held --lead seconds
                video.write(np.asarray(frame))
        for _ in range(int(args.fps * args.hold)):  # hold the last frame
            video.write(np.asarray(frame))
        video.close()
        report.append(dict(video=str(final), bytes=final.stat().st_size, frames=len(streams[args.camera]),
                           outcome=outcome, length=total, stratum=pick['stratum'],
                           status={k: v['status'] for k, v in rendered.items()},
                           problems={k: v['problems'][:3] for k, v in rendered.items()}))
        print(json.dumps(report[-1]), flush=True)
    (folder / 'render-report.json').write_text(json.dumps(report, indent=1))


def _rotation(wxyz):
    w, x, y, z = np.asarray(wxyz, float) / np.linalg.norm(wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def scene(args):
    """Render scene root: symlinks to the training scene root's files, scene.json with only the render cameras."""
    import os
    from scipy.spatial.transform import Rotation
    from ars.world.render.cameras import look_at_matrix
    site = np.eye(4)
    site[:3, :3] = _rotation(WRIST['site_wxyz'])
    optical = np.eye(4)
    optical[:3, :3] = _rotation(WRIST['optical_wxyz'])
    optical[:3, 3] = WRIST['optical_pos']
    local = np.linalg.inv(site) @ optical
    cameras = [dict(id='wrist', model='pinhole', width=640, height=360, intrinsics=WRIST['intrinsics'],
                    mount=dict(kind='robot_site', instance=args.robot, site=WRIST['site'], position=local[:3, 3].tolist(),
                               quaternion=Rotation.from_matrix(local[:3, :3]).as_quat().tolist()))]
    for name, (eye, target, f) in OVERVIEWS.items():
        m = look_at_matrix(eye, target)
        cameras.append(dict(id=name, model='pinhole', width=1280, height=720, intrinsics=dict(fx=f, fy=f, cx=639.5, cy=359.5),
                            mount=dict(kind='world', position=list(eye), quaternion=Rotation.from_matrix(m[:3, :3]).as_quat().tolist())))
    src, dst = args.source.resolve(), args.dest
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name not in ('scene.json', 'cache') and not (dst / p.name).exists():
            os.symlink(p, dst / p.name)
    doc = json.loads((src / 'scene.json').read_text())
    doc['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=cameras)
    (dst / 'scene.json').write_text(json.dumps(doc, indent=1))
    print(dst / 'scene.json')


# YAM (i2rt_yam/yam_linear_4310.xml): wrist D405 optical frame (body wrist_camera in link_6, +z optical axis, +y down)
# expressed on tcp_site (link_6 origin, quat 1 0 0 -1); intrinsics from its MJCF camera (1.93 mm focal, 3.896 x 2.140 mm
# sensor) at 640 x 360.
WRIST = dict(site='tcp_site', site_wxyz=[1, 0, 0, -1], optical_wxyz=[0, 0, 0.216440, -0.976296],
             optical_pos=[0, 0.070435, 0.077006], intrinsics=dict(fx=317.1, fy=324.7, cx=319.5, cy=179.5))
# Overview cameras for the SGS board scenes (board at the origin, YAM base at y 0.27): ov close, ovw wide.
OVERVIEWS = dict(ov=([0.72, -0.50, 0.58], [-0.03, 0.07, 0.13], 1050.), ovw=([1.0, -0.62, 0.95], [-0.02, 0.12, 0.2], 950.))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('scene')
    s.add_argument('source', type=Path)
    s.add_argument('dest', type=Path)
    s.add_argument('--robot', default='robot')
    r = sub.add_parser('rollout')
    r.add_argument('run', type=Path)
    r.add_argument('task', type=Path)
    r.add_argument('reset_set', type=Path)
    r.add_argument('cache', type=Path)
    r.add_argument('--model', type=Path, required=True)
    r.add_argument('--bins', required=True)
    r.add_argument('--per', type=int, default=8)
    r.add_argument('--spec', type=Path, default=None)
    r.add_argument('--device', default='cuda:0')
    r.add_argument('--out', type=Path, required=True)
    v = sub.add_parser('render')
    v.add_argument('dir', type=Path)
    v.add_argument('--scene', type=Path, required=True)
    v.add_argument('--camera', default='ov')
    v.add_argument('--wrist', default=None)
    v.add_argument('--size', nargs=2, type=int, default=[1280, 720])
    v.add_argument('--fps', type=int, default=30)
    v.add_argument('--speed', type=float, default=1.)
    v.add_argument('--hold', type=float, default=1.5)
    v.add_argument('--lead', type=float, default=1.)
    v.add_argument('--crf', type=int, default=24)
    v.add_argument('--label', default='')
    v.add_argument('--name', default=None)
    v.add_argument('--only', default='')
    v.add_argument('--font', type=Path, default=None)
    v.add_argument('--cache', type=Path, default=None)
    v.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    dict(scene=scene, rollout=rollout, render=render)[args.cmd](args)


if __name__ == '__main__':
    main()

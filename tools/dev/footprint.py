"""Measure what ARS needs on this machine: start time, CPU cores, RAM, GPU memory, step and image rate, disk.

    python tools/dev/footprint.py run --work DIR [--case NAME ...] [--cold 1] [--warm 3] [--prewarmed 1] [--port 18471]
    python tools/dev/footprint.py disk --work DIR
    python tools/dev/footprint.py table DIR/results.jsonl

Run it with the Python of the checkout's dev-venv on Linux, on an otherwise idle machine. DIR must lie outside the
repository. Each repeat is a new process. A cold repeat starts with empty caches (Warp kernels, CUDA driver, Vulkan
and OVRTX shaders) under DIR; the warm repeats that follow use the caches the last cold one filled. The page cache of
the operating system is not dropped, so files may already be in memory. A prewarmed repeat is the first start of the
scene after `ars dev prewarm` (and `--ovrtx`), whose own time and memory are recorded as cases of their own.

What is recorded:
  first_step_s   from starting the command until the first simulated control step has returned
  first_image_s  the same until the first camera picture is there (editor: the first picture sent to the browser page)
  python_s       the start as a Python script sees it: from just before `import ars` until reset() has returned and the
                 environment can be stepped, and until the first picture; the interpreter is already running
  ram_mib        peak and steady PSS of the whole process tree (shared pages are counted once); peak RSS as well
  gpu_mib        peak and steady GPU memory of these processes (nvidia-smi pmon)
  cores          CPU time / wall time while stepping, and the highest value over one second at any time
  step_hz        control steps per second; realtime = simulated seconds / wall seconds
  modules        compiled Warp modules found in the caches before the start, and the ones this start had to add
  stages         when each stage of the start began, seconds after the command (the first one ends process start and imports)
  kernels        Warp modules compiled and read from the cache by that start, their time, the ten slowest compiled
  image_ms       time for one picture from every camera of the scene, through the Python API, PNG encoding included
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[2]
SCHEMA = 'ars.footprint.v1'
MARK = '@footprint '
POUR = REPO/'examples/benchmark/kitchen/pour/task.json'
# name: (what, options of the probe)
CASES = {
    'physics-cpu': dict(kind='env', device='cpu'),
    'physics-cuda': dict(kind='env', device='cuda:0'),
    'camera-newton_warp-cpu': dict(kind='env', device='cpu', renderer='newton_warp'),
    'camera-newton_warp': dict(kind='env', device='cuda:0', renderer='newton_warp'),
    'camera-nyx_fast': dict(kind='env', device='cuda:0', renderer='nyx_fast'),
    'camera-ovrtx_fast': dict(kind='env', device='cuda:0', renderer='ovrtx_fast'),
    'box-cpu': dict(kind='env', device='cpu', box=True),
    'box-newton_warp': dict(kind='env', device='cuda:0', renderer='newton_warp', box=True),
    'box-nyx_fast': dict(kind='env', device='cuda:0', renderer='nyx_fast', box=True),
    'box-ovrtx_fast': dict(kind='env', device='cuda:0', renderer='ovrtx_fast', box=True),
    'editor-nyx_fast': dict(kind='editor', device='cuda:0', renderer='nyx_fast'),
    'editor-cpu': dict(kind='editor', device='cpu', renderer='newton_warp'),
    'editor-box-cpu': dict(kind='editor', device='cpu', renderer='newton_warp', box=True),
    'editor-box-nyx_fast': dict(kind='editor', device='cuda:0', renderer='nyx_fast', box=True),
    'pour': dict(kind='env', device='cuda:0', renderer='nyx_reference', task=str(POUR)),
    'worlds-1024': dict(kind='worlds', device='cuda:0', worlds=1024),
}
CAMERA = dict(width=1280, height=720)


def panda_scene(directory, box=False):
    """A Panda at a table with four boxes and one 1280x720 camera; returns (scene file, task file).

    box: only the ground and one box, the smallest scene ARS accepts."""
    import hashlib
    boxes = [dict(name=f'box{i}', position=[.45+.1*(i % 2), -.12+.24*(i//2), .23], half_extents=[.025]*3, density=400.,
                  friction=.6) for i in range(4)]
    f = 900.
    scene = dict(
        schema_version=1, solver='mujoco', control_hz=60, substeps=8, solver_iterations=100, contact_gap=0,
        bodies=boxes,
        statics=[dict(name='table', kind='box', position=[.5, 0., .1], half_extents=[.25, .4, .1], friction=.6)],
        robots=[dict(name='arm', pack=str(REPO/'content/robots/arms/franka-panda/manifest.json'),
                     source_root=str(REPO/'third_party/mujoco_menagerie'), position=[0., 0., 0.])],
        camera_rig=dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', **CAMERA, intrinsics=dict(fx=f, fy=f, cx=640., cy=360.),
            mount=dict(kind='world', **look_at((1.7, -1.2, 1.2), (.4, 0., .35))))]))
    if box:
        scene.update(bodies=boxes[:1], statics=[], robots=[])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'scene.json'
    path.write_text(json.dumps(scene, indent=1), encoding='utf-8')
    task = dict(schema='ars.task.v1', name='footprint', scene='scene.json',
                scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                goal=dict(kind='body_axis', subject='box0', index=2, lower=5., upper=6.),  # never reached
                max_steps=1000000, seed=0, instructions=['Hold still.'], terminate_on_success=True)
    (directory/'task.json').write_text(json.dumps(task, indent=1), encoding='utf-8')
    return path, directory/'task.json'


def look_at(eye, target):
    """World pose of a camera with optical axes (+X right, +Y down, +Z forward), quaternion xyzw."""
    sub = lambda a, b: [x-y for x, y in zip(a, b)]
    unit = lambda a: [x/sum(y*y for y in a)**.5 for x in a]
    cross = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    z = unit(sub(target, eye))
    x = unit(cross(z, (0., 0., 1.)))
    y = cross(z, x)
    m = [[x[i], y[i], z[i]] for i in range(3)]
    # The larger of the four squared components is far from zero for one of these branches.
    q = [1+m[0][0]-m[1][1]-m[2][2], 1-m[0][0]+m[1][1]-m[2][2], 1-m[0][0]-m[1][1]+m[2][2], 1+m[0][0]+m[1][1]+m[2][2]]
    k = max(range(4), key=q.__getitem__)
    s = 2*q[k]**.5
    if k == 3:
        quat = [(m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s, s/4]
    else:
        i, j, l = k, (k+1) % 3, (k+2) % 3
        quat = [0.]*4
        quat[i], quat[j], quat[l] = s/4, (m[i][j]+m[j][i])/s, (m[i][l]+m[l][i])/s
        quat[3] = (m[l][j]-m[j][l])/s
    return dict(position=list(eye), quaternion=quat)


# --- the measured process -------------------------------------------------------------------------------------------

def mark(event, **fields):
    print(MARK+json.dumps(dict(event=event, t=time.time(), **fields)), flush=True)


def loop(seconds, call):
    """Repeat call() for `seconds`; returns (calls, wall seconds)."""
    count, start = 0, time.perf_counter()
    while time.perf_counter()-start < seconds:
        call()
        count += 1
    return count, time.perf_counter()-start


def probe_env(case, work, seconds):
    if case.get('task'):
        task = Path(case['task'])
        scene = task.parent/json.loads(task.read_text(encoding='utf-8'))['scene']
    else:
        scene, task = panda_scene(work/'scene', case.get('box', False))
    assert not any(name.split('.')[0] == 'ars' for name in sys.modules)  # the interval includes importing ARS
    mark('python')
    from ars.env import EnvConfig, open_env
    config = EnvConfig(device=case['device'], checkpoints=False, camera_renderer=case.get('renderer'))
    with open_env((scene, task), config) as env:
        env.reset()
        mark('reset')
        hz = env.task.scene.control_hz
        env.step(dict(name='step', payload=dict(count=1)))
        mark('first_step')
        cameras = env.spec()['cameras'] if case.get('renderer') else []
        if cameras:
            env.render(cameras)
            use = env.camera_use()
            mark('first_image', use=use)
            if use['renderer'] != case['renderer']:  # ARS may fall back to another one; that is a different case
                raise RuntimeError(f"{case['renderer']} was asked for, {use['renderer']} drew: {use.get('note')}")
        chunk = 10
        for _ in range(3):
            env.step(dict(name='step', payload=dict(count=chunk)))
        mark('steady_begin')
        n, wall = loop(seconds, lambda: env.step(dict(name='step', payload=dict(count=chunk))))
        mark('steps', count=n*chunk, wall_s=wall, control_hz=hz)
        if cameras:
            env.render(cameras)
            n, wall = loop(seconds, lambda: env.render(cameras))
            mark('images', count=n, cameras=len(cameras), wall_s=wall)
        mark('steady_end')


def probe_worlds(case, work, seconds):
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    scene, _ = panda_scene(work/'scene')
    execution = compile_scene(load_project(scene)[0], device=case['device'], use_cuda_graph=True,
                              cache=Path(os.environ['ARS_CACHE_ROOT']), num_worlds=case['worlds'])
    try:
        execution.step(1)
        wp.synchronize()
        mark('first_step')
        execution.step(20)
        wp.synchronize()
        mark('steady_begin')

        def call():
            execution.step(10)
            wp.synchronize()
        n, wall = loop(seconds, call)
        mark('steps', count=n*10, wall_s=wall, control_hz=60, worlds=case['worlds'])
        mark('steady_end')
    finally:
        execution.close()


async def browse(port, case, seconds):
    """What the page does: wait for READY, open the socket, ask for one 1280x720 view, take the pictures."""
    import aiohttp
    from ars.base.contracts.render.stream import decode_frame
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f'http://127.0.0.1:{port}/startup') as reply:
                    state = (await reply.json())['status']
            except aiohttp.ClientError:
                state = None
            if state == 'READY':
                break
            if state in ('FAILED', 'CANCELLED'):
                raise RuntimeError(f'editor {state}')
            await asyncio.sleep(.05)
        mark('ready')
        async with session.ws_connect(f'http://127.0.0.1:{port}/ws', max_msg_size=0) as ws:
            await ws.send_json(dict(schema='ars.editor-hello.v2'))
            async for message in ws:
                if message.type == aiohttp.WSMsgType.TEXT:
                    value = json.loads(message.data)
                    if value.get('type') == 'hello':
                        import numpy as np
                        from ars.world.render.cameras import look_at_matrix
                        view = dict(schema='ars.render-view.v1', enabled=True, seq=1, renderer=case['renderer'], **CAMERA,
                                    intrinsics=dict(fx=900., fy=900., cx=639.5, cy=359.5), quality=85, fps_cap=60,
                                    world_from_optical=np.asarray(look_at_matrix((1.7, -1.2, 1.2), (.4, 0., .35))).tolist())
                        await ws.send_json(dict(schema='ars.editor-request.v1', id='v1',
                                                session_id=value['session_id'], kind='view', view=view))
                    elif value.get('type') == 'result' and value['result'].get('status') not in ('ACCEPTED',):
                        raise RuntimeError(str(value)[:400])
                    elif value.get('type') == 'render_stream' and value.get('status') not in ('PREPARING',):
                        raise RuntimeError(str(value)[:400])
                elif message.type == aiohttp.WSMsgType.BINARY:
                    decode_frame(message.data)
                    mark('first_image')
                    mark('steady_begin')
                    await asyncio.sleep(seconds)
                    mark('steady_end')
                    return
            raise RuntimeError('the editor closed the connection before the first picture')


def probe_editor(case, work, seconds, port):
    scene, _ = panda_scene(work/'scene', case.get('box', False))
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    editor = subprocess.Popen([sys.executable, '-m', 'ars', 'editor', str(scene), '--worker-python', sys.executable,
                               '--device', case['device'], '--port', str(port), '--candidate', commit], stdout=sys.stderr)
    try:
        asyncio.run(browse(port, case, seconds))
    finally:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(editor.pid)], capture_output=True)
        else:
            editor.send_signal(signal.SIGINT)
        try:
            editor.wait(30)
        except subprocess.TimeoutExpired:
            editor.kill()


# --- sampling -------------------------------------------------------------------------------------------------------

def parse_stat(text):
    """(parent pid, CPU ticks) of a /proc/<pid>/stat line; the command name may hold spaces and brackets."""
    fields = text[text.rindex(')')+2:].split()
    return int(fields[1]), int(fields[11])+int(fields[12])


def parse_rollup(text):
    """(PSS, RSS) in KiB of a /proc/<pid>/smaps_rollup."""
    rows = {line.split(':')[0]: line.split()[1] for line in text.splitlines() if line.endswith('kB')}
    return int(rows.get('Pss', 0)), int(rows.get('Rss', 0))


def parse_pmon(text):
    """{pid: MiB} of `nvidia-smi pmon -c 1 -s m`."""
    lines = text.splitlines()
    names = lines[0].lstrip('#').split()
    result = {}
    for line in lines:
        if line.startswith('#') or not line.strip():
            continue
        row = dict(zip(names, line.split()))
        if row['pid'] != '-' and row['fb'] != '-':
            result[int(row['pid'])] = result.get(int(row['pid']), 0)+int(row['fb'])
    return result


class Sampler:
    """Samples the process tree under `pid`, twice a second, in this (the measuring) process."""

    def __init__(self, pid, gpu, interval=.5):
        self.root, self.gpu, self.interval = pid, gpu, interval
        self.ticks, self.rows, self.gpu_rows, self.known = {}, [], [], {pid}
        self.stop = threading.Event()
        self.threads = [threading.Thread(target=self._loop, args=(self._host,))]
        if gpu:
            self.threads.append(threading.Thread(target=self._loop, args=(self._gpu,)))

    def _loop(self, sample):
        while not self.stop.is_set():
            sample()
            self.stop.wait(self.interval)

    def _host(self):
        t = time.time()
        parents, ticks = {}, {}
        for entry in os.listdir('/proc'):
            if entry.isdigit():
                try:
                    parents[int(entry)], ticks[int(entry)] = parse_stat(Path('/proc', entry, 'stat').read_text())
                except (OSError, ValueError):
                    pass
        tree = {p for p in self.known if p in parents}  # keeps a child whose parent ended
        grew = True
        while grew:
            new = {p for p, parent in parents.items() if parent in tree}-tree
            tree |= new
            grew = bool(new)
        self.known |= tree
        pss = rss = 0
        for p in tree:
            self.ticks[p] = ticks[p]
            try:
                a, b = parse_rollup(Path('/proc', str(p), 'smaps_rollup').read_text())
            except OSError:
                continue
            pss, rss = pss+a, rss+b
        self.rows.append((t, sum(self.ticks.values())/os.sysconf('SC_CLK_TCK'), pss/1024, rss/1024, len(tree)))

    def _gpu(self):
        t = time.time()
        out = subprocess.run(['nvidia-smi', 'pmon', '-c', '1', '-s', 'm'], capture_output=True, text=True).stdout
        used = parse_pmon(out) if out.strip() else {}
        self.gpu_rows.append((t, sum(m for p, m in used.items() if p in self.known)))

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        for thread in self.threads:
            thread.join()


def summarise(start, events, rows, gpu_rows):
    """One result from the marks of the probe and the samples (rows: time, CPU seconds, PSS, RSS, processes)."""
    at = {e['event']: e for e in events}
    result = {}
    for name in ('ready', 'first_step', 'first_image'):
        if name in at:
            result[name+'_s'] = round(at[name]['t']-start, 2)
    for name in ('reset', 'first_image'):
        if 'python' in at and name in at:
            result.setdefault('python_s', {})[name] = round(at[name]['t']-at['python']['t'], 2)
    inside = lambda table, a, b: [r for r in table if a <= r[0] <= b]
    if rows:
        result['ram_mib'] = dict(peak=round(max(r[2] for r in rows)), peak_rss=round(max(r[3] for r in rows)))
        result['processes'] = max(r[4] for r in rows)
        peak = 0.
        for i, row in enumerate(rows):
            later = next((r for r in rows[i+1:] if r[0]-row[0] >= 1.), None)
            if later:
                peak = max(peak, (later[1]-row[1])/(later[0]-row[0]))
        result['cores'] = dict(peak=round(peak, 1))
    if gpu_rows:
        result['gpu_mib'] = dict(peak=max(r[1] for r in gpu_rows))
    if 'steady_begin' in at and 'steady_end' in at:
        a, b = at['steady_begin']['t'], at['steady_end']['t']
        steady = inside(rows, a, b)
        if steady:
            result['ram_mib']['steady'] = round(statistics.median(r[2] for r in steady))
        if inside(gpu_rows, a, b):
            result['gpu_mib']['steady'] = statistics.median(r[1] for r in inside(gpu_rows, a, b))
        stepping = inside(rows, a, at['steps']['t'] if 'steps' in at else b)
        if len(stepping) > 1:
            x, y = stepping[0], stepping[-1]
            result['cores']['steady'] = round((y[1]-x[1])/(y[0]-x[0]), 2)
    if 'steps' in at:
        e = at['steps']
        result['step_hz'] = round(e['count']/e['wall_s'], 1)
        result['realtime'] = round(e['count']/e['wall_s']/e['control_hz'], 2)
        if 'worlds' in e:
            result['world_steps_per_s'] = round(e['count']*e['worlds']/e['wall_s'])
    if 'images' in at:
        e = at['images']
        result['image_ms'] = round(1000*e['wall_s']/e['count'], 1)
        result['cameras'] = e['cameras']
    if 'first_image' in at and at['first_image'].get('use'):
        result['renderer'] = at['first_image']['use']['renderer']
    return result


LOAD = re.compile(r"Module (\S+) \S+ load on device '[^']+' took ([\d.]+) ms +\((compiled|cached)\)")


def kernels(text):
    """Warp's own report of the modules one process loaded: how many were compiled or read from a cache, and the time."""
    loads = [(name, float(ms)/1000, how) for name, ms, how in LOAD.findall(text)]
    built = sorted(((s, name) for name, s, how in loads if how == 'compiled'), reverse=True)
    return dict(compiled=len(built), compile_s=round(sum(s for s, _ in built), 1), cached=len(loads)-len(built),
                load_s=round(sum(s for _, s, how in loads if how == 'cached'), 2),
                slowest=[[name, round(s, 1)] for s, name in built[:10]])


def stages(run, began):
    """[[stage, seconds after the command]] of the first simulation worker: ARS writes one file as each stage begins."""
    files = sorted(run.glob('data/runs/worker/*/startup-*.json'), key=lambda p: p.stat().st_mtime)
    files = [p for p in files if p.parent == files[0].parent]
    if not files:
        return []
    events = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    offset = files[0].stat().st_mtime-began-events[0]['elapsed_s']
    return [[e['stage'], round(offset+e['elapsed_s'], 2)] for e in events]


def cache_environment(root):
    """Every cache a start fills, below one directory, so that deleting it makes the next start a cold one."""
    return {'ARS_CACHE_ROOT': root/'ars', 'ARS_KERNEL_CACHE_ROOT': root/'kernel-cache', 'WARP_CACHE_PATH': root/'warp',
            'ARS_OVRTX_CACHE_ROOT': root/'ovrtx-cache', 'CUDA_CACHE_PATH': root/'nv-compute', 'XDG_CACHE_HOME': root/'xdg',
            '__GL_SHADER_DISK_CACHE_PATH': root/'gl'}


def size_mib(path):
    """Disk use of a directory as `du` counts it (hard links once)."""
    return round(int(subprocess.run(['du', '-sk', str(path)], capture_output=True, text=True).stdout.split()[0])/1024)


def modules(caches):
    """Names of the compiled Warp modules below a cache directory."""
    return {p.name for p in caches.rglob('wp_*') if p.is_dir()}


def measure(command, name, start, run, caches, env, gpu, timeout):
    """Run one command in new caches or existing ones, sample its process tree, return its result."""
    run.mkdir(parents=True)
    env = dict(os.environ, **{k: str(v) for k, v in cache_environment(caches).items()}, ARS_DATA_ROOT=str(run/'data'),
               **env)
    env.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    for directory in cache_environment(caches).values():
        directory.mkdir(parents=True, exist_ok=True)  # NVIDIA's driver keeps no shaders when XDG_CACHE_HOME is missing
    before = modules(caches)
    load = os.getloadavg()[0]
    began = time.time()
    with (run/'log.txt').open('w') as log:
        process = subprocess.Popen(command, cwd=run, env=env, stdout=subprocess.PIPE, stderr=log, text=True,
                                   start_new_session=True)
        events = []
        timer = threading.Timer(timeout, os.killpg, (process.pid, signal.SIGKILL))
        timer.start()
        try:
            with Sampler(process.pid, gpu) as sampler:
                for line in process.stdout:
                    if line.startswith(MARK):
                        events.append(json.loads(line[len(MARK):]))
                    else:
                        log.write(line)
                process.wait()
            total = time.time()-began
        finally:
            timer.cancel()
            process.stdout.close()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    after = modules(caches)
    logs = [run/'log.txt', *run.glob('data/runs/**/*stderr*.log')]
    return dict(schema=SCHEMA, case=name, start=start, exit=process.returncode,
                created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), load_before=round(load, 1), total_s=round(total, 1),
                **summarise(began, events, sampler.rows, sampler.gpu_rows), caches_mib=size_mib(caches),
                modules=dict(before=len(before), compiled=len(after-before)), stages=stages(run, began),
                kernels=kernels('\n'.join(p.read_text(encoding='utf-8', errors='replace') for p in logs)), run=str(run))


def fresh(directory):
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def run_directory(work, name):
    return work/'runs'/f'{name}-{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()//1000000 % 1000:03d}'


def prewarm(work, ovrtx, args):
    """`ars dev prewarm` into empty caches, once per work directory; the caches are the start of every prewarmed repeat."""
    name = 'prewarm-ovrtx' if ovrtx else 'prewarm-kernels'
    caches = work/'caches'/name
    if (caches/'done').exists():
        return None
    command = [sys.executable, '-I', '-B', '-m', 'ars', 'dev', 'prewarm', '--repo', str(REPO)]+['--ovrtx']*ovrtx
    result = measure(command, name, 'cold', run_directory(work, name), fresh(caches), {}, True, args.timeout)
    if result['exit'] == 0:
        (caches/'done').touch()
    return result


def measure_case(name, work, start, args):
    caches = work/'caches'/name
    env = {'ARS_SHARED_KERNEL_CACHE': '0'}
    if start == 'cold':
        fresh(caches)
    elif start == 'prewarmed':
        caches = fresh(work/'caches'/f'{name}-prewarmed')
        for source in ('prewarm-kernels', *['prewarm-ovrtx']*('ovrtx' in name)):
            shutil.copytree(work/'caches'/source, caches, dirs_exist_ok=True, symlinks=True)
        env['ARS_SHARED_KERNEL_CACHE'] = '1'
    else:
        caches.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), 'probe', name, str(run := run_directory(work, name)),
               '--seconds', str(args.seconds), '--port', str(args.port)]
    return measure(command, name, start, run, caches, env, not CASES[name]['device'].startswith('cpu'), args.timeout)


def machine():
    cpu = next((line.split(':')[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), platform.processor())
    ram = int(Path('/proc/meminfo').read_text().split()[1])/1048576
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = ''
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return dict(schema=SCHEMA, machine=dict(cpu=cpu, logical_cpus=os.cpu_count(), ram_gib=round(ram, 1), gpu=gpu,
                                            system=platform.platform(), commit=commit))


def command_run(args):
    work = args.work.resolve()
    if work.is_relative_to(REPO):
        raise SystemExit('--work must lie outside the repository')
    work.mkdir(parents=True, exist_ok=True)
    failed = 0
    with (work/'results.jsonl').open('a', encoding='utf-8') as out:
        def record(value):
            print(json.dumps(value), flush=True)
            print(json.dumps(value), file=out, flush=True)
        record(machine())
        names = args.case or list(CASES)
        if args.prewarmed:
            for ovrtx in (False, True)[:1+any('ovrtx' in name for name in names)]:
                result = prewarm(work, ovrtx, args)
                if result:
                    record(result)
                    if result['exit']:
                        return 1
        for name in names:
            for start in ['cold']*args.cold+['warm']*args.warm+['prewarmed']*args.prewarmed:
                result = measure_case(name, work, start, args)
                record(result)
                failed += result['exit'] != 0
    return 1 if failed else 0


def command_disk(args):
    main = Path(sys.prefix).resolve()
    marker = main/'ars-dev-venv.json'
    if marker.is_file():
        main = Path(json.loads(marker.read_text(encoding='utf-8'))['env'])
    menagerie = REPO/'third_party/mujoco_menagerie'
    git = Path(subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                              capture_output=True, text=True).stdout.strip())
    result = dict(repository_mib=size_mib(REPO)-(0 if menagerie.is_symlink() else size_mib(menagerie)), git_mib=size_mib(git),
                  menagerie_mib=size_mib(menagerie.resolve()), environment_mib=size_mib(main))
    sidecar = Path(os.environ.get('ARS_OVRTX_SIDECAR') or main.parent/'ovrtx-exp')
    if sidecar.exists():
        result['ovrtx_mib'] = size_mib(sidecar.resolve())
    caches = args.work/'caches'
    if caches.exists():
        result['caches_mib'] = {p.name: size_mib(p) for p in sorted(caches.iterdir())}
    print(json.dumps(result, indent=1))
    return 0


def medians(rows):
    """{(case, start): result with the median of every number} over the successful repeats."""
    groups = {}
    for row in rows:
        if 'case' in row and row['exit'] == 0:
            groups.setdefault((row['case'], row['start']), []).append(row)

    def merge(values):
        if isinstance(values[0], dict):
            return {k: merge([v[k] for v in values if k in v]) for k in values[0]}
        numbers = all(isinstance(v, (int, float)) for v in values)
        if isinstance(values[0], list) and len({len(v) for v in values}) == 1:
            return [merge([v[i] for v in values]) for i in range(len(values[0]))]
        return statistics.median(values) if numbers else values[0]
    return {key: dict(merge(group), repeats=len(group)) for key, group in groups.items()}


def markdown(rows):
    found = medians(rows)
    starts = ('cold', 'prewarmed', 'warm')
    head = ['Case', 'First step (s): first / prewarmed / later', 'First image (s): first / prewarmed / later',
            'From Python until ready (s): first / prewarmed / later',
            'From Python until the first image (s): first / prewarmed / later',
            'RAM peak (GiB): first / prewarmed / later', 'GPU memory peak (GiB)', 'CPU cores stepping / peak',
            'Steps per second', 'ms per image', 'Modules compiled: first / prewarmed / later', 'Repeats']
    lines = ['| '+' | '.join(head)+' |', '|'+'---|'*len(head)]
    for case in dict.fromkeys(k[0] for k in found):
        rows = [found.get((case, start), {}) for start in starts]
        each = lambda get: ' / '.join(get(r) if r else '-' for r in rows)
        seconds = lambda key: each(lambda r: f'{r[key]:.1f}' if key in r else '-')
        python = lambda key: each(lambda r: f"{r['python_s'][key]:.1f}" if key in r.get('python_s', {}) else '-')
        best = next(r for r in reversed(rows) if r)
        cores = best.get('cores', {})
        first = f"whole run {best['total_s']}" if case.startswith('prewarm') else seconds('first_step_s')
        lines.append('| '+' | '.join([
            case, first, seconds('first_image_s'), python('reset'), python('first_image'),
            each(lambda r: f"{r['ram_mib']['peak']/1024:.1f}"),
            f"{best['gpu_mib']['peak']/1024:.1f}" if 'gpu_mib' in best else '-',
            f"{cores.get('steady', '-')} / {cores.get('peak', '-')}", str(best.get('step_hz', '-')), str(best.get('image_ms', '-')),
            each(lambda r: f"{r['modules']['compiled']:.0f}" if 'modules' in r else '-'),
            ' / '.join(str(r.get('repeats', 0)) for r in rows)])+' |')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--work', type=Path, required=True)
    run.add_argument('--case', action='append', choices=list(CASES))
    run.add_argument('--cold', type=int, default=1, help='repeats with empty caches')
    run.add_argument('--warm', type=int, default=3, help='repeats with the caches of the last cold one')
    run.add_argument('--prewarmed', type=int, default=0,
                     help='repeats that start from the caches of `ars dev prewarm`, which is run and measured first')
    run.add_argument('--timeout', type=float, default=7200.)
    probe = commands.add_parser('probe', help='internal: the measured process')
    probe.add_argument('case', choices=list(CASES))
    probe.add_argument('work', type=Path)
    for p in (run, probe):
        p.add_argument('--seconds', type=float, default=10., help='length of the step and the image window')
        p.add_argument('--port', type=int, default=18471)
    disk = commands.add_parser('disk')
    disk.add_argument('--work', type=Path, required=True)
    table = commands.add_parser('table')
    table.add_argument('results', type=Path, nargs='+')
    args = parser.parse_args(argv)
    if args.command == 'run':
        return command_run(args)
    if args.command == 'disk':
        return command_disk(args)
    if args.command == 'table':
        rows = [json.loads(line) for path in args.results for line in path.read_text(encoding='utf-8').splitlines()]
        print(markdown(rows))
        return 0
    case = CASES[args.case]
    if case['kind'] == 'env':
        probe_env(case, args.work, args.seconds)
    elif case['kind'] == 'worlds':
        probe_worlds(case, args.work, args.seconds)
    else:
        probe_editor(case, args.work, args.seconds, args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

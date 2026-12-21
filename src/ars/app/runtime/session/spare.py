"""Spare editor worker: a process that has done a worker's scene-independent start-up work and waits to become one.

A worker start spends seconds before it reads its scene: the interpreter, the ARS/Newton/Warp/MuJoCo imports, Warp's
initialisation and (CUDA, ARS_RENDER_WARMUP on) the Nyx renderer imports. The spare
(``python -I -B -m ars.app.runtime.session.spare --device <device>``, started by
process.SparePool) does the imports (not Warp's initialisation: see preload) and nothing scene-specific: it reads no
scene, builds no model and loads no kernel, so no process state of an earlier scene can reach the worker it becomes (MuJoCo-Warp specialises some kernels
on the geometry pairs a process has seen; a spare has seen none). Then it writes one line
``{"schema": "ars.worker-spare.v1", "pid", "package_sha256", "preload_s"}`` to its stdout and waits on stdin.

The owner (process.WorkerProcess with ``spare=``) sends one JSON line ``{"argv", "stdout", "stderr"}``: the spare
points its stdout and stderr at the worker's log files and runs ``ars <argv>`` (``argv`` starts with ``worker``) in
this process, exactly as ``python -I -B -m ars <argv>`` would after its imports, and exits with its exit code. Its stdin
stays the owner pipe the worker's --owner-stdin watch reads. EOF before an assignment (the owner closed the spare or
died) ends the spare with exit code 0. Output written before the assignment stays in the spare's own log
(worker-spare-NNNN-*.log)."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def read_line(fd=0, poll_s=.02):
    """One line from the owner pipe on `fd`, b'' at EOF. Reads byte by byte so nothing after the line is consumed.
    Windows peeks before reading, as worker.wait_owner_eof does (a blocked ReadFile on stdin can stall DLL loads)."""
    line = b''
    if os.name == 'nt':
        import msvcrt
        import _winapi
        handle = msvcrt.get_osfhandle(fd)
    while not line.endswith(b'\n'):
        if os.name == 'nt':
            try:
                if not _winapi.PeekNamedPipe(handle)[0]:
                    time.sleep(poll_s)
                    continue
            except OSError:  # the owner closed the pipe
                return b''
        chunk = os.read(fd, 1)
        if not chunk:
            return b''
        line += chunk
    return line


def preload(device):
    """The worker's scene-independent start-up work: the modules the worker and compile_scene import for any scene
    (app.runtime and lower layers; `-m ars` itself loads at assignment) and, on CUDA,
    the Nyx imports the worker's render warm-up would run (registry.nyx_warm), when that switch is on."""
    import numpy, mujoco, warp, newton, mujoco_warp  # noqa: F401,E401
    import ars.app.runtime.session.worker  # noqa: F401
    import ars.base.project.loading, ars.world.scene.compiler, ars.world.physics.core.assembly  # noqa: F401,E401
    import ars.world.physics.core.execution.execution, ars.world.physics.core.builders.rigid, ars.world.robots.build  # noqa: F401,E401
    import ars.world.robots.adapters.newton, ars.world.robots.tcp, ars.world.robots.ik.records  # noqa: F401,E401
    import ars.world.render.stream, ars.app.runtime.session.scene_carry, ars.app.runtime.session.visual_resources  # noqa: F401,E401
    import ars.app.runtime.control.articulation, ars.world.physics.backends.mujoco.health  # noqa: F401,E401
    # Warp stays uninitialised: compile_scene's warp_initialized must be the first wp.init() of the process, which
    # adds the Warp version directory to <cache>/warp; a second one would compile into the unversioned directory.
    from ars.world.render.stream import WARMUP_ENV, switch_enabled
    if str(device).startswith('cuda') and switch_enabled(WARMUP_ENV):
        import importlib.util
        if importlib.util.find_spec('gs_nyx') is not None:
            from ars.world.render.registry import nyx_warm
            try:
                nyx_warm()
            except Exception:  # the worker's own warm-up reports it, as without a spare
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ars-worker-spare')
    parser.add_argument('--device', required=True)
    parser.add_argument('--startup-file', type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    preload(args.device)
    from ars.app.runtime.session.process import package_digest, write_startup
    hello = {'schema': 'ars.worker-spare.v1', 'pid': os.getpid(), 'package_sha256': package_digest(),
                      'preload_s': round(time.monotonic() - started, 3)}
    print(json.dumps(hello), flush=True)
    if args.startup_file is not None:
        write_startup(args.startup_file, hello)
    line = read_line()
    if not line:
        return 0
    request = json.loads(line)
    sys.stdout.flush()
    sys.stderr.flush()
    for fd, path in ((1, request['stdout']), (2, request['stderr'])):
        out = os.open(path, os.O_WRONLY | os.O_APPEND | getattr(os, 'O_BINARY', 0))
        os.dup2(out, fd)
        os.close(out)
    import runpy
    sys.argv = ['ars', *request['argv']]
    runpy.run_module('ars', run_name='__main__', alter_sys=True)  # the same entry as the cold start's `-m ars`
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

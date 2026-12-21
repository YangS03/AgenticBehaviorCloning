"""Process worlds: K worlds of one scene as K single-world executions, one worker process each (compile_scene
worlds_mode='process'). For scenes the batched WorldExecution refuses (deformables, FBA); the registry admits a scene
only when every active solver row claims 'process_worlds' (world.physics.core.registry.PROCESS_COMBINATIONS).

Not batching: each world steps its own model in its own process, so worlds are independent (reset and step any subset)
and the cost grows with K. Commands go to the workers first and the replies are collected after, so the K steps run at
the same time. Each world's random generators (random, numpy, torch) are seeded per world: seed + world at start,
the given seed at reset (FleetEnv passes the episode seed). Checkpoints and batched device controls are not offered.
Workers start with the 'spawn' method: a script that builds process worlds needs an `if __name__ == '__main__':` guard.
Workers inherit the BLAS/OpenMP thread settings: run with OMP_NUM_THREADS=1 (4 FBA cloth workers on CPU:
3.0x one world's steps/s with 1 thread each, 1.3x with 4).
"""
import multiprocessing
import traceback
from types import SimpleNamespace

STATE_FIELDS = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'particle_q', 'particle_qd')


def _seed(value):
    import random
    import sys
    import numpy as np
    random.seed(value)
    np.random.seed(value % 2 ** 32)
    if 'torch' in sys.modules:
        sys.modules['torch'].manual_seed(value)


def _rng():
    import random
    import numpy as np
    return random.getstate(), np.random.get_state()[1].tolist()


def _state(execution):
    """The state fields this world's snapshot has (STATE_FIELDS), as float32 arrays."""
    import numpy as np
    snapshot = execution.snapshot()
    return {name: np.asarray(snapshot[name], dtype=np.float32) for name in STATE_FIELDS if name in snapshot}


def _call(execution, path, args, kwargs):
    target = execution
    for name in path.split('.'):
        target = getattr(target, name)
    return target(*args, **kwargs) if callable(target) else target


def _reset(execution, seed):
    if seed is not None:
        _seed(seed)
    execution.reset()


def _serve(conn, config, device, use_cuda_graph, cache, seed):
    """Worker main loop: builds the single-world execution, then answers (op, args, kwargs) until 'close'."""
    execution = None
    try:
        from ars.world.scene.compiler import compile_scene
        execution = compile_scene(config, device=device, use_cuda_graph=use_cuda_graph, cache=cache)
        _seed(seed)  # after the build, so torch counts once the scene imported it
        conn.send(('ok', execution.bindings))
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        conn.send(('error', f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}'))
        return
    ops = {
        'step': lambda count=1: execution.step(count),
        'reset': lambda seed=None: _reset(execution, seed),
        'snapshot': lambda: execution.snapshot(),
        'state': lambda: _state(execution),
        'fault': lambda: execution.fault,
        'rng': _rng,
        'diagnostics': lambda: execution.diagnostics(),
        'call': lambda path, *args, **kwargs: _call(execution, path, args, kwargs),
    }
    try:
        while True:
            op, args, kwargs = conn.recv()
            if op == 'close':
                break
            try:
                conn.send(('ok', ops[op](*args, **kwargs)))
            except Exception as exc:  # noqa: BLE001 - re-raised in the parent
                try:
                    conn.send(('raise', exc))
                except Exception:  # noqa: BLE001 - unpicklable exception
                    conn.send(('error', f'{type(exc).__name__}: {exc}'))
    finally:
        execution.close()
        conn.send(('ok', None))


class ProcessLayout:
    def __init__(self, count):
        self.count = count

    def check_world(self, world):
        if type(world) is not int or not 0 <= world < self.count:
            raise ValueError('invalid world_id')


class _Robots:
    """execution.robots of one world, addressed by world_id (FleetEnv apply_targets)."""
    def __init__(self, worlds):
        self._worlds = worlds

    def set_joint_targets(self, key, values, *, world_id=0, **kwargs):
        return self._worlds.call(world_id, 'robots.set_joint_targets', key, values, **kwargs)


class ProcessWorlds:
    """K single-world executions of one SceneConfig in worker processes. device: one device for every worker or one
    per world. The FleetEnv surface: layout, bindings, control, robots, reset, step, snapshots, world_faults,
    observe_tensors, diagnostics, close; call(world, 'attr.path', ...) reaches any single-world method."""
    worlds_mode = 'process'

    def __init__(self, config, num_worlds, *, device, use_cuda_graph, cache, seed=0):
        devices = [device] * num_worlds if isinstance(device, str) else list(device)
        if len(devices) != num_worlds:
            raise ValueError('one device, or one device per world, required')
        self.config, self.layout, self.robots = config, ProcessLayout(num_worlds), _Robots(self)
        self.world_steps, self.world_generations = [0] * num_worlds, [0] * num_worlds
        self._closed, self._conns, self._procs = False, [], []
        ctx = multiprocessing.get_context('spawn')
        try:
            for world, dev in enumerate(devices):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_serve, args=(child, config, dev, use_cuda_graph, str(cache), seed + world),
                                   daemon=True, name=f'ars-world-{world}')
                proc.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(proc)
            ready = [self._receive(world) for world in range(num_worlds)]
        except BaseException:
            self.close()
            raise
        self.bindings = ready[0]
        # FleetEnv reads only the dtype of the joint targets (validation rounding); the buffers live in the workers.
        # Newton types Model.joint_target_q as wp.array[wp.float32].
        import warp as wp
        self.control = SimpleNamespace(joint_target_q=SimpleNamespace(dtype=wp.float32))

    def _receive(self, world):
        try:
            status, value = self._conns[world].recv()
        except EOFError:
            self._procs[world].join(5)
            raise RuntimeError(f'process world {world} exited (exit code {self._procs[world].exitcode})') from None
        if status == 'raise':
            raise value
        if status == 'error':
            raise RuntimeError(f'process world {world}: {value}')
        return value

    def _each(self, worlds, op, *args, per_world=None, **kwargs):
        """Sends op to every world first, then collects the replies in world order (the workers run concurrently)."""
        if self._closed:
            raise RuntimeError('process worlds are closed')
        for world in worlds:
            extra = per_world(world) if per_world else {}
            self._conns[world].send((op, args, {**kwargs, **extra}))
        return [self._receive(world) for world in worlds]

    def _worlds(self, world_ids):
        if world_ids is None:
            return list(range(self.layout.count))
        worlds = list(world_ids)
        for world in worlds:
            self.layout.check_world(world)
        if len(set(worlds)) != len(worlds):
            raise ValueError('duplicate world_id')
        return worlds

    def call(self, world, path, *args, **kwargs):
        """One world's single-world Execution attribute path (called with args when callable)."""
        self.layout.check_world(world)
        return self._each([world], 'call', path, *args, **kwargs)[0]

    def step(self, count=1, *, world_ids=None):
        worlds = self._worlds(world_ids)
        self._each(worlds, 'step', count)
        for world in worlds:
            self.world_steps[world] += count

    def reset(self, world_ids=None, initial=None, *, seeds=None):
        """Resets worlds to the scene's initial state; seeds: world -> seed of its random generators from now on."""
        if initial is not None:
            raise ValueError('process worlds reset to the scene initial state only')
        worlds = self._worlds(world_ids)
        seeds = dict(seeds or {})
        if set(seeds) - set(worlds):
            raise ValueError('seeds name worlds that are not reset')
        self._each(worlds, 'reset', per_world=lambda world: {'seed': seeds.get(world)})
        for world in worlds:
            self.world_steps[world] = 0
            self.world_generations[world] += 1

    def rng_states(self, world_ids=None):
        """Each world's (random, numpy) generator states, for checks of the per-world seeding."""
        return self._each(self._worlds(world_ids), 'rng')

    def snapshots(self):
        count = self.layout.count
        return [{**snapshot, 'world_id': world, 'world_count': count}
                for world, snapshot in enumerate(self._each(range(count), 'snapshot'))]

    def snapshot(self, world_id=0):
        self.layout.check_world(world_id)
        return {**self._each([world_id], 'snapshot')[0], 'world_id': world_id, 'world_count': self.layout.count}

    def states(self, world_ids=None):
        """Host copies of each world's state fields (STATE_FIELDS it has), one dict per world."""
        return self._each(self._worlds(world_ids), 'state')

    def observe_tensors(self):
        """Stacked CPU torch tensors (W, ...) of the state fields, copies (the worlds live in other processes)."""
        import numpy as np
        import torch
        states = self.states()
        return {name: torch.from_numpy(np.stack([s[name] for s in states])) for name in states[0]}

    def set_controls(self, values, *, world_ids=None):
        raise ValueError('process worlds take per-world commands (robots.set_joint_targets or call); '
                         'batched device controls need the batched WorldExecution')

    @property
    def world_faults(self):
        return self._each(range(self.layout.count), 'fault')

    def diagnostics(self):
        return {'worlds_mode': 'process', 'worlds': self.layout.count,
                'per_world': self._each(range(self.layout.count), 'diagnostics')}

    def close(self):
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(('close', (), {}))
                if conn.poll(60):
                    conn.recv()
            except (OSError, EOFError):
                pass
        for proc in self._procs:
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join()
        for conn in self._conns:
            conn.close()

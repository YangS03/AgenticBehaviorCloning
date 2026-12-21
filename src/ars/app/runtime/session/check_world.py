"""The check world: a second single-world Execution of the worker's loaded scene, for the checks' device lanes.

The editor worker owns it on its owner thread (app/runtime/session/worker.py, kind `check_world`). It is compiled the way `ars run`
compiles a check lane (a CUDA graph where cuda_graph_supported allows it, no checkpoints) and never shares state with
the agent's world: a job never steps, resets or publishes the agent's Execution. A job runs in owner-loop slices
(`advance`, at most CHUNK_STEPS control steps each), so the worker keeps serving the page while it runs.

Job files (in `out`): initial.json after the reset; cameras.json and the camera PNGs (camera_probe.measure) and
labels.json at the initial state when asked; state-<n>.json at every snapshot step, the last one also as state.json;
reset.json after the rollout's reset (as `ars run`); then manifest.json, or failure.json when the job raised.
"""
import dataclasses
import importlib.metadata
from contextlib import redirect_stdout
from pathlib import Path
import sys
import time

from ars.app.runtime.media.rollout import cache_evidence, kernel_loads
from ars.base.records.artifacts import atomic_json

CHUNK_STEPS = 10


class CheckWorld:
    def __init__(self, config, device, context):
        """`config`: the loaded scene config; `context`: the worker's RunContext (its cache; job files under it)."""
        self.config, self.device, self.context = config, device, context
        self.bake = False
        self.execution = None
        self.job = self.result = None

    @property
    def running(self):
        return self.job is not None

    def start(self, payload, out):
        """Start a job: {steps, snapshots, cameras: {near_m, no_rig} | None, labels, commit, tree}; files go to `out`."""
        snapshots = sorted(set(payload['snapshots']))
        if not snapshots or snapshots[0] < 0 or snapshots[-1] != payload['steps']:
            raise ValueError('check world snapshots must be steps of the rollout and end at its last step')
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        self.job = dict(payload, snapshots=snapshots, out=out, done=None, next=0, writer=dataclasses.replace(self.context, path=out))
        self.job.update(execution_reused=self.execution is not None and self.bake == payload.get('bake_start', False),
                        started=time.monotonic(), stepping_s=0., loads=dict(cached=0, compiled=0))
        self.result = None

    def advance(self):
        """One slice of the running job; True while it still runs."""
        job = self.job
        try:
            if job['done'] is None:
                self._begin()
            else:
                self._steps()
        except Exception as exc:
            self._fail(exc)
        return self.job is not None

    def _begin(self):
        """The first slice builds the world when there is none; the next resets it and writes the initial files."""
        from ars.base.records.state import save_state
        from ars.world.physics.probes.rest_support import rest_snapshot
        from ars.world.scene.compiler import compile_scene, cuda_graph_supported
        job = self.job
        bake = job.get('bake_start', False)
        if job.get('reuse_only') and not job['steps'] and not job['labels'] and not job['cameras']:
            self._finish(job['writer'].write('manifest.json', dict(self._record(), status='COMPLETE')), 'COMPLETE')
            return
        if self.execution is not None and self.bake != bake:
            self.execution.close()
            self.execution = None
        if self.execution is None:
            self.bake = bake
            with redirect_stdout(sys.stderr), kernel_loads() as job['loads']:
                self.execution = compile_scene(self.config, device=self.device, cache=self.context.cache,
                                               use_cuda_graph=not bake and cuda_graph_supported(self.config, self.device),
                                               checkpoints="boundaries" if bake else False)
            return
        ex = self.execution
        ex.reset()
        save_state(job['writer'], 'initial.json', rest_snapshot(ex))
        if job.get('labels'):
            from ars.world.physics.probes.inspection import joint_rows
            job['writer'].write('labels.json', {'bodies': [str(v) for v in ex.model.body_label],
                                        'joints': [str(v) for v in ex.model.joint_label],
                                        'joint_types': [row['type'] for row in joint_rows(ex)]})
        if job.get('cameras'):
            from ars.app.runtime.media.camera_probe import measure
            try:
                measured = measure(ex, self.config, job['out'] / 'cameras', job['cameras']['near_m'], job['cameras']['no_rig'])
            except Exception as exc:  # a render failure is camera evidence missing, not a failed rollout
                measured = {'error': f'{type(exc).__name__}: {exc}'}
            job['writer'].write('cameras.json', measured)
        job['done'] = 0
        job['startup_s'] = time.monotonic() - job['started']

    def _timing(self):
        job = self.job
        return dict(execution_reused=job['execution_reused'], startup_s=job.get('startup_s', time.monotonic() - job['started']),
                    steps_completed=job['done'] or 0, stepping_s=job['stepping_s'], **cache_evidence(job['loads']))

    def _budget_progress(self, deadline):
        atomic_json(self.job['out'] / 'step-progress.json', dict(deadline=deadline, **self._timing()), durable=False)

    def _steps(self):
        from ars.base.records.state import save_state
        from ars.world.physics.probes.rest_support import rest_snapshot
        job, ex = self.job, self.execution
        target = job['snapshots'][job['next']]
        count = min(CHUNK_STEPS, target - job['done'])
        if count:
            budget = job.get('step_budget_s')
            if budget:
                self._budget_progress(time.monotonic() + budget - job['stepping_s'])
            started = time.monotonic()
            ex.step(count)
            job['stepping_s'] += time.monotonic() - started
            job['done'] += count
            if budget:
                self._budget_progress(None)
                if job['stepping_s'] > budget:
                    error = f"partial: {budget:g}s stepping budget reached after {job['done']} steps"
                    path = job['writer'].write('failure.json', dict(self._record(), status='PARTIAL', error=error))
                    self._finish(path, 'PARTIAL', error=error)
                    return
        if job['done'] != target:
            return
        snapshot = rest_snapshot(ex) if target == job['steps'] else ex.snapshot()
        save_state(job['writer'], f'state-{target}.json', snapshot)
        job['next'] += 1
        if target != job['steps']:
            return
        save_state(job['writer'], 'state.json', snapshot)
        checkpoint = {}
        if self.bake:
            from ars.base.records.checkpoint.store import write_checkpoint
            checkpoint['checkpoint'] = write_checkpoint(job['writer'], ex.capture_checkpoint(fault=False),
                transaction_id='settled', branch='main', parent=None, kind='boundary', label='Settled scene')
        ex.reset()
        save_state(job['writer'], 'reset.json', ex.snapshot())
        self._finish(job['writer'].write('manifest.json', {**self._record(), **checkpoint, 'status': 'COMPLETE', 'diagnostics': ex.diagnostics(),
            'dependencies': {p: importlib.metadata.version(p) for p in ('newton', 'warp-lang', 'numpy')}}), 'COMPLETE')

    def _record(self):
        from ars.world.scene.compiler import cuda_graph_supported
        job = self.job
        return {**self.context.identity(), 'commit': job['commit'], 'tree': job['tree'], 'config_sha256': self.config.sha256,
                'device': self.device, **self._timing(), 'bake_start': self.bake, 'use_cuda_graph': not self.bake and cuda_graph_supported(self.config, self.device),
                'steps': job['steps'], 'snapshots': job['snapshots']}

    def _fail(self, exc):
        job = self.job
        error = f'{type(exc).__name__}: {exc}'
        path = job['writer'].write('failure.json', {**self._record(), 'status': 'INCOMPLETE', 'error': error})
        try:
            if self.execution is not None:
                self.execution.reset()
        except Exception:  # a world that cannot reset is dropped; the next job builds it again
            execution, self.execution = self.execution, None
            execution.close()
        self._finish(path, 'INCOMPLETE', error=error)

    def _finish(self, record, status, **extra):
        self.result = {'status': status, 'out': str(self.job['out']), 'record': str(record), **extra}
        self.job = None

    def close(self):
        """Release the check world's Execution (a running job ends unfinished); the next job builds it again."""
        if self.execution is not None:
            execution, self.execution = self.execution, None
            execution.close()
        if self.job is not None:
            self._fail(RuntimeError('check world closed'))

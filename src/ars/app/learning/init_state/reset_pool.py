"""Process pool of reset-set builds (``reset_sets.build`` with workers > 1): worker processes, each with its own
Builder (one scene compile), evaluate attempts by number, or make the candidates of a batched build
(batched_rows.candidate, ``map``)."""
import os


def _worker(index, task, spec, device, cache, jobs, results):
    import traceback
    from ars.app.learning.init_state.family_sources import family_sources
    from ars.app.learning.init_state.reset_sets import Builder, _evaluate
    builder = None
    try:
        builder = Builder(task, spec, device=device, cache=cache)
        current = None
        for job in iter(jobs.get, None):
            if job[0] == 'family':
                family, params, count, attempts, report, spec_dir, held_states, source_held = job[1:]
                builder.held_states, builder.source_held = held_states, source_held
                current = (family, params, family_sources(builder, family, params, count, attempts, report, spec_dir)[0])
            elif job[0] == 'call':
                from ars.app.learning.init_state import batched_rows
                _, epoch, i, name, args = job
                results.put(('outcome', index, epoch, (i, getattr(batched_rows, name)(builder, current, *args))))
            else:
                _, epoch, key, attempt = job
                results.put(('outcome', index, epoch, _evaluate(builder, *current, key, attempt)))
    except BaseException:
        results.put(('error', index, None, traceback.format_exc()))
    finally:
        if builder is not None:
            builder.close()


class Pool:
    """Worker processes, each with its own Builder (one scene compile). Attempts go to idle workers by number, at most
    one per worker, and come back in number order; outcomes past a quota's fill point are discarded."""
    def __init__(self, workers, task, spec, device, cache):
        import multiprocessing
        context = multiprocessing.get_context('spawn')
        self.queue = context.Queue()
        self.jobs = [context.Queue() for _ in range(workers)]
        # One thread per worker process: the workers are the parallelism.
        threads = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
        saved = {name: os.environ.get(name) for name in threads}
        os.environ.update(threads)
        try:
            self.processes = [context.Process(target=_worker, args=(i, task, spec, device, cache, self.jobs[i], self.queue),
                                              daemon=True) for i in range(workers)]
            for process in self.processes:
                process.start()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name)
                else:
                    os.environ[name] = value
        self.idle, self.epoch = list(range(workers)), 0

    def family(self, family, params, sources, setup):
        for jobs in self.jobs:
            jobs.put(('family', family, params, *setup))

    def results(self, key, start, limit):
        self.epoch += 1
        pending, dispatched, end = {}, start, start + limit
        for attempt in range(start, end):
            while attempt not in pending:
                while self.idle and dispatched < end:
                    self.jobs[self.idle.pop()].put(('attempt', self.epoch, key, dispatched))
                    dispatched += 1
                worker, payload = self._next()
                self.idle.append(worker)
                pending[payload['attempt']] = payload
            yield pending.pop(attempt)

    def map(self, name, calls):
        """batched_rows.<name>(builder, family, *call) for every call on the workers, results in call order."""
        self.epoch += 1
        done, dispatched = {}, 0
        while len(done) < len(calls):
            while self.idle and dispatched < len(calls):
                self.jobs[self.idle.pop()].put(('call', self.epoch, dispatched, name, calls[dispatched]))
                dispatched += 1
            worker, (i, result) = self._next()
            self.idle.append(worker)
            done[i] = result
        return [done[i] for i in range(len(calls))]

    def _next(self):
        """(worker, payload) of the next result of the current epoch."""
        import queue
        while True:
            try:
                kind, worker, epoch, payload = self.queue.get(timeout=5)
            except queue.Empty:
                dead = [i for i, p in enumerate(self.processes) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f'reset workers {dead} exited without a result') from None
                continue
            if kind == 'error':
                raise RuntimeError(f'reset worker {worker} failed:\n{payload}')
            if epoch == self.epoch:
                return worker, payload
            self.idle.append(worker)

    def close(self):
        for jobs in self.jobs:
            jobs.put(None)
        for process in self.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()

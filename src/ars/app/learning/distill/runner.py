"""Online distillation loop: collect with the data source, learn from the frame ring, evaluate the student.

The environment is anything with the ``DistillEnv`` surface below (the playground adapts ars RLEnv; the tests use a
tiny analytic env). Per iteration: ``steps`` environment steps in all worlds (the data source picks who drives; every
frame is labelled with the teacher's mean and std, the auxiliary targets and, when there are cameras, the images), and
at least ``updates`` gradient steps on batches of ``batch`` histories of ``history`` frames. Every ``eval_every``
iterations the student alone runs one episode per world from fresh resets (deterministic: its mean), and again with a
perturbation (``perturb``: from step ``at``, ``steps`` steps of uniform random actions in [-scale, scale]) to measure
recovery. Each iteration appends a line to ``<out>/curve.jsonl``: env steps, updates, wall time, beta, losses, eval
success and throughput (frames/s collected, updates/s).

Throughput. The learner runs under bf16 autocast (``amp``) with channels-last images and a fused Adam; ``compile``
wraps the image trunks in torch.compile. With ``graph`` (CUDA learners) the whole update (forward, backward, gradient
clipping, Adam step) is captured once per loss weighting as a CUDA graph and replayed on a static batch that each
update's sampled histories are copied into, so a learner sharing the host with the simulator is not bound by kernel
launches. With ``overlap`` (default) learning runs in a second thread on its own CUDA
stream (on ``learner_device``, default the collection device) while the next iteration is collected: iteration i learns
from the frames committed up to iteration i - 1 while acting with the student weights of the end of iteration i - 1
(one iteration of lag; on-policy distillation then learns from the previous iteration's student-only frames). The
collector acts with an eval-mode copy of the student (``actor``), refreshed after every iteration. With ``fill`` the
learner keeps updating until the collection finishes (at least ``updates``), so neither side idles. Collected frames
are copied to the learner device as they are made (device to device) and staged there; they enter the ring after both
sides finish, so the learner never samples a ring that is being written.
"""
import copy
import json
import threading
import time
from pathlib import Path

import torch

from ars.app.learning.distill.buffer import FrameRing
from ars.app.learning.distill.losses import action_loss, aux_loss

DEFAULTS = dict(iterations=20, steps=64, updates=64, batch=256, lr=3e-4, aux_weight=.1, capacity=1_000_000,
                eval_every=2, perturb=dict(at=10, steps=10, scale=1.), grad_clip=1., amp='bf16', compile=False,
                overlap=True, fill=False, learner_device=None, graph=True)


class DistillEnv:
    """Interface the runner needs (documentation; any object with these members works).

    num_envs, max_episode_steps, aux_layout [(name, width, 'value' | 'binary')]
    reset()                      all worlds start a new episode
    teacher_obs() -> (W, T)      the teacher's observation of the current state
    proprio() -> (W, P)          the student's proprioception of the current state
    aux() -> (W, sum widths)     auxiliary targets of the current state
    step(actions) -> (done (W,) bool, success (W,) bool): done worlds are reset by the env; the current state is then
                                 their new episode's first state
    evaluation(on) (optional)    switch to / from the evaluation starts (e.g. fixed real-start states)
    """


def _push(history, frame, new):
    """Roll a (W, H, ...) history by one frame; worlds starting an episode get H copies of the frame."""
    rolled = torch.cat((history[:, 1:], frame[:, None]), 1)
    return torch.where(new.view(-1, *[1] * (history.dim() - 1)), frame[:, None].expand_as(history), rolled)


class Distiller:
    def __init__(self, env, teacher, student, source, config, *, images=None, out=None, device, log=None):
        """``teacher``: obs -> (mean, std); ``student``: distill.student.Student; ``source``: sources.DataSource;
        ``images``: None or an image source (``cameras``, ``__call__() -> uint8 (W, cameras, 3, h, w)``,
        ``reset(mask)``); ``log``: called with every curve line."""
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'distill runner: unknown keys {sorted(unknown)}')
        self.config = c = {**DEFAULTS, **config}
        if c['amp'] not in (None, 'bf16'):
            raise ValueError("distill runner amp: 'bf16' or null")
        self.env, self.teacher, self.source, self.images = env, teacher, source, images
        self.log = log
        self.device, self.out = torch.device(device), None if out is None else Path(out)
        self.learner_device = torch.device(c['learner_device'] or device)
        self.cuda = self.learner_device.type == 'cuda'
        self.student = student.to(self.learner_device)
        if c['amp'] and self.cuda:
            self.student.to(memory_format=torch.channels_last)
        self.actor = copy.deepcopy(self.student).to(self.device).eval()
        if c['compile'] and getattr(student, 'cameras', 0):
            for k, trunk in enumerate(student.trunks):
                student.trunks[k] = torch.compile(trunk)
        self.H, W = student.history, env.num_envs
        self.env.reset()
        sample = self._frame()
        fields = {name: (tuple(v.shape[1:]), v.dtype) for name, v in sample.items()}
        self.ring = FrameRing(c['capacity'], W, fields, self.learner_device)
        self.graphed = bool(c['graph']) and self.cuda
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=c['lr'], fused=self.cuda, capturable=self.graphed)
        self.graphs, self.static = {}, None
        self.stream = torch.cuda.Stream(self.learner_device) if self.cuda else None
        self.env_steps = self.updates = 0
        self.reverse_weight = 0.
        self.wall = 0.
        self.curve = []
        self.frame, self.hist = sample, None

    # ------------------------------------------------------------------ frames
    def _frame(self):
        with torch.no_grad():
            mean, std = self.teacher(self.env.teacher_obs())
        frame = dict(proprio=self.env.proprio().float(), aux=self.env.aux().float(), t_mean=mean.float(), t_std=std.float())
        if self.images is not None:
            frame['images'] = self.images()
        return frame

    def _autocast(self, device):
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(self.config['amp']) and device.type == 'cuda')

    def _features(self, frame):
        """The actor's image features of one frame (W, cameras * feature): each frame is encoded once."""
        with torch.no_grad(), self._autocast(self.device):
            return self.actor.encode(frame['images'][:, None])[:, 0]

    def _start_histories(self, frame):
        self.frame = frame
        current = dict(proprio=frame['proprio'])
        if self.images is not None:
            current['features'] = self._features(frame)
        self.hist = {k: v[:, None].expand(-1, self.H, *v.shape[1:]).clone() for k, v in current.items()}

    def _advance(self, frame, done):
        """Push a new frame into the actor's histories (proprio, image features)."""
        self.hist['proprio'] = _push(self.hist['proprio'], frame['proprio'], done)
        if 'features' in self.hist:
            self.hist['features'] = _push(self.hist['features'], self._features(frame), done)

    def _student_act(self):
        with torch.no_grad(), self._autocast(self.device):
            mean, std, _ = self.actor(self.hist['proprio'], features=self.hist.get('features'))
        return mean.float(), std.float()

    def _sync_actor(self):
        state = {k.replace('._orig_mod', ''): v for k, v in self.student.state_dict().items()}
        self.actor.load_state_dict(state)

    # ------------------------------------------------------------------ loop
    def collect(self):
        """``steps`` environment steps; returns the staged [(frame, done, keep)], already on the learner device."""
        c, source, staged = self.config, self.source, []
        frame = self.frame
        if source.beta() < 1 and self.hist is None:
            self._start_histories(frame)
        for _ in range(c['steps']):
            teacher = frame['t_mean'], frame['t_std']
            student = self._student_act() if source.beta() < 1 else teacher
            action, _ = source.act(teacher, student)
            done, success = self.env.step(action)
            move = lambda v: v.to(self.learner_device, non_blocking=True)
            staged.append(({k: move(v) for k, v in frame.items()}, move(done), move(source.keep(done, success))))
            if self.images is not None:
                self.images.reset(done)
            frame = self._frame()
            if source.beta() < 1:
                self._advance(frame, done)
            else:
                self.hist = None                  # teacher-only iteration: no actor histories needed
            self.env_steps += self.env.num_envs
        self.frame = frame
        return staged

    def _commit(self, staged):
        for frame, done, keep in staged:
            self.ring.add(frame)
            self.ring.end(done, keep)

    def _step(self, batch, zero=True):
        """One gradient step on ``batch``; returns the detached (loss, action, aux) losses."""
        c = self.config
        with torch.autocast(self.learner_device.type, dtype=torch.bfloat16, enabled=bool(c['amp']) and self.cuda,
                            cache_enabled=not self.graphed):
            mean, std, aux = self.student(batch['proprio'], batch.get('images'))
        a = action_loss((mean.float(), std.float()), (batch['t_mean'][:, -1], batch['t_std'][:, -1]), self.reverse_weight)
        layout = self.env.aux_layout
        x = aux_loss({k: v.float() for k, v in aux.items()}, batch['aux'][:, -1], layout)[0] if layout else a.new_zeros(())
        loss = a + c['aux_weight'] * x
        if zero:
            self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), c['grad_clip'], foreach=True)
        self.optimizer.step()
        return torch.stack((loss.detach(), a.detach(), x.detach()))

    def _prepare_graph(self):
        """Capture the graphed update for the current loss weighting, in the calling thread while nothing else runs.

        Capture must not overlap work from other threads on the learner device (the collector stages frames there),
        so ``run`` calls this between iterations; the learner thread then only refills the static batch and replays."""
        key = float(self.reverse_weight)
        if not self.graphed or key in self.graphs or not len(self.ring):
            return
        with torch.cuda.device(self.learner_device):
            batch = self.ring.sample(self.config['batch'], self.H)
            if self.static is None:
                self.static = {k: v.clone() for k, v in batch.items()}
            else:
                for k, v in batch.items():
                    self.static[k].copy_(v)
            side = torch.cuda.Stream(self.learner_device)
            side.wait_stream(torch.cuda.current_stream(self.learner_device))
            with torch.cuda.stream(side):
                for _ in range(3):                          # warm-up steps (real updates) before capture
                    self._step(self.static)
            torch.cuda.current_stream(self.learner_device).wait_stream(side)
            self.updates += 3
            self.optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side, capture_error_mode='thread_local'):   # capture stream on the learner device
                out = self._step(self.static, zero=False)
            torch.cuda.synchronize(self.learner_device)
            self.graphs[key] = graph, out

    def _update(self):
        batch = self.ring.sample(self.config['batch'], self.H)
        if not self.graphed:
            return self._step(batch)
        self._prepare_graph()                              # no-op unless called without overlap
        for k, v in batch.items():
            self.static[k].copy_(v)
        graph, out = self.graphs[float(self.reverse_weight)]
        graph.replay()
        return out.clone()

    def learn(self, until=None):
        """At least ``updates`` gradient steps (with ``fill``, more until ``until`` is set); mean losses."""
        c = self.config
        if not len(self.ring):
            return dict(loss=None, learned=0)
        self.student.train()
        total, n = 0., 0
        while n < c['updates'] or (c['fill'] and until is not None and not until.is_set()):
            total = total + self._update()
            n += 1
        self.updates += n
        loss, a, x = (total / n).tolist()
        return dict(loss=loss, action=a, aux=x, learned=n)

    def _learn_thread(self, result, until, ready):
        try:
            if self.stream is None:
                result.update(self.learn(until))
                return
            with torch.cuda.device(self.learner_device), torch.cuda.stream(self.stream):
                self.stream.wait_event(ready)
                result.update(self.learn(until))
            self.stream.synchronize()
        except BaseException as exc:   # re-raised in the main thread
            result['error'] = exc

    def evaluate(self, perturb=None, actor='student'):
        """Success rate of the first episode in every world (fresh resets; deterministic): the student's, or the
        teacher's (``actor='teacher'``, its mean) as the reference."""
        env, W = self.env, self.env.num_envs
        switch = getattr(env, 'evaluation', None)
        if switch is not None:
            switch(True)
        env.reset()
        self.ring.restart()
        if self.images is not None:
            self.images.reset(torch.ones(W, dtype=torch.bool, device=self.device))
        frame = self._frame()
        self._start_histories(frame)
        active = torch.ones(W, dtype=torch.bool, device=self.device)
        won = torch.zeros(W, dtype=torch.bool, device=self.device)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(0)
        for t in range(env.max_episode_steps + 1):
            action = self._student_act()[0] if actor == 'student' else frame['t_mean']
            if perturb is not None and perturb['at'] <= t < perturb['at'] + perturb['steps']:
                action = perturb['scale'] * (2 * torch.rand(action.shape, generator=generator, device=self.device) - 1)
            done, success = env.step(action)
            won |= active & done & success
            active &= ~done
            if self.images is not None:
                self.images.reset(done)
            frame = self._frame()
            if actor == 'student':
                self._advance(frame, done)
            if t % 16 == 15 and not bool(active.any()):
                break
        if switch is not None:
            switch(False)
        env.reset()
        self.ring.restart()
        self.frame, self.hist = self._frame(), None
        return float(won.float().mean())

    def run(self):
        c = self.config
        if self.out is not None and (self.out / 'curve.jsonl').exists():
            (self.out / 'curve.jsonl').unlink()          # a rerun into the same directory starts a new curve
        for iteration in range(c['iterations']):
            started = time.perf_counter()
            self.source.begin(iteration)
            # the ring holds frames up to the previous iteration while learning overlaps this collection
            self.reverse_weight = self.source.reverse_weight(max(iteration - 1, 0) if c['overlap'] else iteration)
            result, until = {}, threading.Event()
            if c['overlap']:
                self._prepare_graph()
                ready = None
                if self.stream is not None:
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(self.learner_device))
                learner = threading.Thread(target=self._learn_thread, args=(result, until, ready), daemon=True)
                learner.start()
                staged = self.collect()
                collected = time.perf_counter()
                until.set()
                learner.join()
                if 'error' in result:
                    raise result['error']
                learned = time.perf_counter()
            else:
                staged = self.collect()
                collected = time.perf_counter()
            if self.source.fresh():
                self.ring.clear()
            self._commit(staged)
            if not c['overlap']:
                result = self.learn()
                learned = time.perf_counter()
            self._sync_actor()
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            ended = time.perf_counter()
            seconds = ended - started
            self.wall += seconds
            line = dict(iteration=iteration, mode=self.source.mode, beta=self.source.beta(), env_steps=self.env_steps,
                        updates=self.updates, wall_s=round(self.wall, 3), iter_s=round(seconds, 3),
                        collect_s=round(collected - started, 3),
                        learn_s=round(learned - (started if c['overlap'] else collected), 3),
                        frames_per_s=round(c['steps'] * self.env.num_envs / seconds, 1),
                        updates_per_s=round(result.get('learned', 0) / seconds, 2), ring=len(self.ring), **result)
            if (iteration + 1) % c['eval_every'] == 0 or iteration + 1 == c['iterations']:
                line['success'] = self.evaluate()
                if c['perturb']:
                    line['success_perturbed'] = self.evaluate(c['perturb'])
            self.curve.append(line)
            if self.log is not None:
                self.log(line)
            if self.out is not None:
                self.out.mkdir(parents=True, exist_ok=True)
                with (self.out / 'curve.jsonl').open('a') as f:
                    f.write(json.dumps(line) + '\n')
        if self.out is not None:
            state = {k.replace('._orig_mod', ''): v for k, v in self.student.state_dict().items()}
            torch.save(dict(student=state, config=self.student.config), self.out / 'student.pt')
        return self.curve

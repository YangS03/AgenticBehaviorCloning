# Copyright 2026 The SuperMimic Authors
# Modifications copyright 2026 the ARS authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# build_optimizers, optimize_step, graph_state and CapturedUpdate are ported from hybridrobotics/supermimic@5fb9229
# src/supermimic/learners/learner_utils.py. Muon is not ported: it is written to match torch.optim.Muon (torch 2.9+,
# absent from torch 2.7.1) with adjust_lr_fn='match_rms_adamw', the setting SuperMimic uses. See ../NOTICE.
"""Optimizers and CUDA-graph captured updates for the MBRL learners."""
import functools

import torch
from torch import nn

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(grad, steps=5, eps=1e-7):
    """Quintic Newton-Schulz approximation of the orthogonal factor of a 2-D matrix, in bfloat16."""
    a, b, c = NS_COEFFICIENTS
    x = grad.to(dtype=torch.bfloat16, copy=True)
    tall = grad.size(0) > grad.size(1)
    if tall:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    for _ in range(steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Muon (momentum, Nesterov, Newton-Schulz orthogonalised update, decoupled weight decay) for 2-D weights; the
    update is scaled by 0.2 sqrt(max(fan_out, fan_in)) to match AdamW's update RMS."""

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, eps=1e-7):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, eps=eps))
        for group in self.param_groups:
            if any(p.ndim != 2 for p in group['params']):
                raise ValueError('Muon takes 2-D parameters only')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, decay, momentum = group['lr'], group['weight_decay'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p.grad)
                buf = state['momentum_buffer']
                buf.lerp_(p.grad, 1 - momentum)
                update = p.grad.lerp(buf, momentum) if group['nesterov'] else buf
                update = orthogonalize(update, group['ns_steps'], group['eps'])
                p.mul_(1 - lr * decay)
                p.add_(update, alpha=-lr * 0.2 * max(p.shape[0], p.shape[1]) ** 0.5)
        return loss


def build_optimizers(modules, lr, betas=(0.9, 0.999), device='cpu'):
    """Muon on the Linear weights between the first and the last Linear of each nn.Sequential in ``modules``, fused
    capturable Adam on the rest, both at ``lr`` (Muon's a float, fixed once an update is captured)."""
    hidden = [linear.weight for module in modules for seq in module.modules() if isinstance(seq, nn.Sequential)
              for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
    cuda = torch.device(device).type == 'cuda'
    adam = torch.optim.Adam(rest, lr=torch.tensor(lr, device=device) if cuda else lr, betas=betas, fused=cuda,
                            capturable=cuda)
    return [adam, Muon(hidden, lr=lr)] if hidden else [adam]


def optimize_step(optimizers, loss, params=None, max_norm=None, clip_value=0.):
    """zero_grad -> backward -> optional clipping -> step; returns the gradient norm when clipped by norm."""
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = None
    if params is not None and max_norm is not None:
        params = list(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)  # no error_if_nonfinite: host sync
        if clip_value > 0:
            torch.nn.utils.clip_grad_value_(params, clip_value)
    for optimizer in optimizers:
        optimizer.step()
    return grad_norm


def graph_state(modules, optimizers):
    """What a captured update reads that Python can rebind: parameters, buffers, optimizer state, lr tensors."""
    state = []
    for module in modules:
        state += [*module.parameters(), *module.buffers()]
    for optimizer in optimizers:
        state += [t for s in optimizer.state.values() for t in s.values() if torch.is_tensor(t)]
        state += [g['lr'] for g in optimizer.param_groups if torch.is_tensor(g['lr'])]
    return state


@functools.cache
def _capture_stream_and_pool(device):
    return torch.cuda.Stream(device), torch.cuda.graph_pool_handle()


class CapturedUpdate:
    """Runs ``fn(inputs)`` eagerly for its first ``warmup`` calls, then records it once as a CUDA graph and replays
    it. ``fn`` must be capture-safe (no host syncs, fixed shapes, every tensor it reads besides its inputs updated in
    place); ``inputs`` is a dict of tensors copied into static buffers. All captured updates on a device share one
    stream and memory pool and must replay in recording order. A replay raises if a tensor in ``state()`` moved."""

    def __init__(self, fn, state, warmup=3):
        self._fn, self._state, self._warmup = fn, state, warmup
        self._inputs = self._graph = None
        self._identity, self._outputs = [], {}

    def __call__(self, inputs):
        state = self._state()
        if not state[0].is_cuda:
            return self._fn(inputs)
        with torch.cuda.device(state[0].device):
            stream, pool = _capture_stream_and_pool(state[0].device)
            if self._inputs is None:
                self._inputs = {k: v.clone() for k, v in inputs.items()}
            else:
                for k, v in inputs.items():
                    self._inputs[k].copy_(v)
            if self._warmup > 0:
                self._warmup -= 1
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outputs = self._fn(self._inputs)
                torch.cuda.current_stream().wait_stream(stream)
                return outputs
            if self._graph is None:
                graph = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._outputs = self._fn(self._inputs)
                self._graph, self._identity = graph, [x.data_ptr() for x in self._state()]
            elif [x.data_ptr() for x in state] != self._identity:
                raise RuntimeError('a captured tensor moved')
            self._graph.replay()
            torch.cuda.current_stream().synchronize()
            return self._outputs

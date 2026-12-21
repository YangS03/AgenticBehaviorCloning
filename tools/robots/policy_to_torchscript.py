"""ONNX locomotion policy -> TorchScript, the file a legged pack's drive loads (`ars.world.robots.drives.legged`).

The runtime needs only torch, which the main environment already has; onnx2torch is needed here only:

    python tools/robots/policy_to_torchscript.py <policy.onnx> <policy.pt>

The script traces the converted module on one zero observation and checks the TorchScript output against the ONNX
graph (onnx.reference) on 64 random observations; it refuses above 1e-5 of the largest ONNX output (at least 1e-5):
float32 rounding grows with the output size on wide observations.
"""
import sys

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from onnx2torch import convert


def main(source, target):
    graph = onnx.load(source)
    (name, width), = [(i.name, i.type.tensor_type.shape.dim[-1].dim_value) for i in graph.graph.input]
    module = convert(graph).eval()
    traced = torch.jit.trace(module, torch.zeros(1, width))
    observations = np.random.default_rng(0).normal(size=(64, width)).astype(np.float32)
    reference = ReferenceEvaluator(graph)
    with np.errstate(over='ignore', invalid='ignore'):  # the reference Sigmoid's exp overflows on large inputs
        expected = np.concatenate([reference.run(None, {name: row[None]})[0] for row in observations])
    with torch.no_grad():
        error = float(np.abs(traced(torch.from_numpy(observations)).numpy() - expected).max())
    limit = 1e-5 * max(1., float(np.abs(expected).max()))
    if not error <= limit:
        raise SystemExit(f'TorchScript differs from ONNX by {error:g} (limit {limit:g})')
    traced.save(target)
    print(f'{target}: input {width}, max |TorchScript - ONNX| = {error:.2e} (limit {limit:.2e})')


if __name__ == '__main__':
    main(*sys.argv[1:])

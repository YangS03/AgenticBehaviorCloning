"""Select one smaller CUDA block for underfilled, matrix-heavy launches."""
import ast
from functools import wraps
from weakref import WeakKeyDictionary

import warp as wp
from warp._src import codegen, context, types

_UNSET = object()
_ELIGIBLE = WeakKeyDictionary()


def _math_kernel(kernel):
    """Qualify matrix decompositions whose transitive calls use scalar or vector math."""
    if kernel.is_generic or kernel.options.get("cluster_dim"):
        return False
    pending = [kernel]
    seen = set()
    factorization = False
    while pending:
        func = pending.pop()
        if func in seen:
            continue
        seen.add(func)
        if getattr(func, "native_snippet", None):
            return False
        nodes = [node for stmt in func.adj.tree.body[0].body for node in ast.walk(stmt)]
        discarded = {n.value for n in nodes if isinstance(n, ast.Expr)}
        for node in nodes:
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
                return False
            if not isinstance(node, ast.Call):
                continue
            callee = codegen.resolve_reference_call_func(func.adj, node)
            if isinstance(callee, context.Function):
                if not callee.is_builtin():
                    pending.append(callee)
                    pending.extend(callee.user_overloads.values())
                    pending.extend(callee.user_templates.values())
                elif callee.group in ("Scalar Math", "Vector Math"):
                    factorization |= callee.key in ("svd2", "svd3", "qr3", "eig3", "inverse", "determinant")
                # A discarded maximum reduction does not expose which thread won.
                elif callee.key == "atomic_max" and node in discarded:
                    continue
                elif callee.key not in ("tid", "printf"):
                    return False
            elif not (callee in (int, float, bool, range, wp.matrix_from_cols)
                      or isinstance(callee, codegen.Struct) or types.type_is_value(callee)):
                return False
    return factorization


def install_adaptive_launch():
    if getattr(wp.launch, "_ars_adaptive", False) or not wp.get_cuda_device_count():
        return
    launch = wp.launch

    @wraps(launch)
    def adaptive(kernel, dim, inputs=(), outputs=(), adj_inputs=(), adj_outputs=(), device=None,
                 stream=None, adjoint=False, record_tape=True, record_cmd=False, max_blocks=0,
                 block_dim=_UNSET):
        if block_dim is _UNSET:
            block_dim = None
            if type(dim) is int and 64 < dim and not (max_blocks or adjoint or record_cmd):
                dev = stream.device if stream is not None else context.runtime.get_device(device)
                if (dev.is_cuda and dim <= 64 * dev.sm_count and isinstance(kernel, context.Kernel)
                        and context.runtime.tape is None):
                    eligible = _ELIGIBLE.get(kernel)
                    if eligible is None:
                        eligible = _ELIGIBLE[kernel] = _math_kernel(kernel)
                    if eligible:
                        block_dim = 64
                        adaptive.selected = True
        return launch(kernel, dim, inputs, outputs, adj_inputs, adj_outputs, device, stream,
                      adjoint, record_tape, record_cmd, max_blocks, block_dim)

    adaptive._ars_adaptive = True
    adaptive.selected = False
    wp.launch = adaptive
    return adaptive

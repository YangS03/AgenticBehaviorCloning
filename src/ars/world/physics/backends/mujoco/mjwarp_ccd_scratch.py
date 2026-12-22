"""MuJoCo-Warp's convex collision keeps its scratch buffers between substeps.

``prepare_convex_context`` (MuJoCo-Warp 4.1.0) allocates about 20 work arrays in every collision pass, each with one row
per contact the buffers have room for, and frees them after the pass: 64 MB per substep in a kitchen world with room for
3712 contacts. Warp's memory pool hands free memory back to the driver at every synchronisation, so a step without a CUDA
graph paid for mapping it again (2-3 ms of a 36 ms step), more with every contact the pool can hold.

Up to ``KEEP_BYTES`` the arrays now live as long as the contact buffer they belong to. Larger ones (training batches,
where mapping is a small part of a step) go back to the pool, which other parts of the step use. Arrays made while a CUDA
graph is captured belong to that graph and are never kept; a graph captured after an eager step uses the kept ones.

They carry nothing from one pass to the next: they come uninitialised from the pool, and ``nccd``, the only counter, is
zeroed by ``convex_narrowphase``. Results stay bit-identical. The upstream function is fingerprinted: another MuJoCo-Warp
fails here loudly.
"""
import dataclasses
import functools
import hashlib
import inspect
import weakref

KEEP_BYTES = 256 * 2**20
PATCH_ID = 'ars.mjwarp-ccd-scratch.v1'
SOURCE_SHA256 = 'd6cf0767d41188bc8ef61d3761685aae1437ed2f905a1777c914d66481f168be'  # mujoco_warp 4.1.0

_KEPT = weakref.WeakKeyDictionary()  # contact buffer (its dist array) -> {shapes that size the scratch: its arrays}


def _keep(upstream, dims):
    @functools.wraps(upstream)
    def prepare_convex_context(m, d, ctx, collision_table):
        kept = _KEPT.setdefault(d.contact.dist, {})
        key = (d.naccdmax, *dims(m, collision_table))
        arrays = kept.get(key)
        if arrays is None:
            before = {f.name: getattr(ctx, f.name) for f in dataclasses.fields(ctx)}
            upstream(m, d, ctx, collision_table)
            arrays = {name: getattr(ctx, name) for name, value in before.items() if getattr(ctx, name) is not value}
            if not d.contact.dist.device.is_capturing and sum(a.capacity for a in arrays.values()) <= KEEP_BYTES:
                kept[key] = arrays
        else:
            for name, value in arrays.items():
                setattr(ctx, name, value)
    prepare_convex_context.ars_patch = PATCH_ID
    return prepare_convex_context


def install():
    """Keep the convex scratch of MuJoCo-Warp 4.1.0 with its contact buffer (process-wide)."""
    from mujoco_warp._src import collision_convex, collision_driver
    upstream = collision_convex.prepare_convex_context
    if getattr(upstream, 'ars_patch', None) == PATCH_ID:
        return
    if (hashlib.sha256(inspect.getsource(upstream).encode()).hexdigest() != SOURCE_SHA256
            or collision_driver.prepare_convex_context is not upstream):
        raise RuntimeError(f'mujoco_warp prepare_convex_context fingerprint mismatch: re-check {PATCH_ID}')
    kept = _keep(upstream, collision_convex._convex_scratch_dims)
    collision_convex.prepare_convex_context = collision_driver.prepare_convex_context = kept

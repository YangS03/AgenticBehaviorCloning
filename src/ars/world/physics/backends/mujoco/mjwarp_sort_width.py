"""Fewer launches in MuJoCo-Warp's deterministic sorts of few worlds with large buffers.

``sort.permutation`` (MuJoCo-Warp 4.1.0) orders blocks of 64 elements with one counting launch, then doubles the sorted
width with one merge launch at a time up to the buffer's capacity. Two such sorts of the contact buffer and one of the
constraint rows run every substep, so a large buffer costs launches (about 35 us each without a CUDA graph) however few
contacts it holds: a kitchen world with room for 3712 contacts took 50 % more merge launches than one with room for 832.

A counting launch only visits the elements in use and compares each with the used part of its block, so wide blocks are
cheap where the buffer is small in total. ``rank_width`` widens the block to 1024 as long as the comparisons of completely
full buffers stay below ``_COMPARISONS``; larger batches keep the upstream width. Contacts and rows have one stable
order, whichever width reaches it, so results stay bit-identical.

The upstream functions are fingerprinted: another MuJoCo-Warp fails here loudly.
"""
import hashlib
import inspect

PATCH_ID = 'ars.mjwarp-sort-width.v1'
SOURCE_SHA256 = {  # mujoco_warp 4.1.0
    '_rank_width': '34e759899435a8261ff499a168a4575a1edbf2d95a45831da2d91cf6915a6fa2',
    'permutation': 'ac9d3221cb997ae22e98dc05c240ae2d0f8169ed30a6136e6732c54fc49ed674',
}
_WIDTH = 1024
_COMPARISONS = 2**23  # 8192 elements in blocks of 1024: at most 0.2 ms on an RTX PRO 5000, when all are in use


def rank_width(nworld, capacity):
    """Power of two that one counting launch orders in ``nworld`` buffers of ``capacity`` elements."""
    from mujoco_warp._src import sort
    batch, limit = nworld * capacity, sort._RANK_WIDTH_LARGE
    if batch <= sort._RANK_LARGE:
        limit = sort._RANK_WIDTH
        while limit < _WIDTH and 2 * limit * batch <= _COMPARISONS:
            limit *= 2
    width = 1
    while width < capacity and width < limit:
        width *= 2
    return width


def install():
    """Give MuJoCo-Warp 4.1.0's sorts ``rank_width`` (process-wide)."""
    from mujoco_warp._src import sort
    if sort._rank_width is rank_width:
        return
    for name, digest in SOURCE_SHA256.items():
        if hashlib.sha256(inspect.getsource(getattr(sort, name)).encode()).hexdigest() != digest:
            raise RuntimeError(f'mujoco_warp sort.{name} fingerprint mismatch: re-check {PATCH_ID}')
    sort._rank_width = rank_width

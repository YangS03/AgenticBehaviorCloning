"""Fingerprinted runtime fix for Newton SolverMuJoCo's >32-shape collision-filter fallback.

In Newton 1.9.0rc1 / 1.9.0 (and upstream revision 4dc0e35276), ``SolverMuJoCo._compile_newton_collision_masks``
feeds every filtered shape pair—including same-body pairs and whole-body ``body_filters`` already exported
via ``spec.add_exclude``—into ``compile_newton_collision_graph``, whose candidate pool contains only
whole-group cliques and single-vertex stars (and skips entirely above 256 shapes or 1024 excluded pairs).
A single partial-body shape-pair filter (such as ``CuttingExecution`` filtering ``radish/middle`` against
``knife/blade_col``) invalidates the whole-group clique, causing >32 star bits and ``exact=False``.
``_compile_group_collision_masks`` then rejects group-only masks because ``body_filters`` does not cover
the partial-body pair, and Newton falls back to ``_color_collision_shapes`` + ``_collision_color_masks``
which returns ``(1, 1)`` for ``color >= 32``, silently dropping the shape-pair filter.

``install()`` wraps ``SolverMuJoCo._compile_group_collision_masks`` in memory when Newton's fingerprinted
source matches and ``_collision_color_masks(32) == (1, 1)``, self-disabling cleanly if Newton changes.
When group-only masks do not cover all filters, it compiles the residual partial-body filters (treating
same-body and ``body_filters`` pairs as MuJoCo-excluded don't-cares) via lossless twin-class compression
and exact maximal-biclique / binary-code cover into <= 32 MuJoCo ``(contype, conaffinity)`` bits.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib
import inspect
import threading

import numpy as np

PATCH_ID = "ars.newton-collision-masks.v1"
COMPILE_GROUP_SHA256 = "5e656cfa59d670c09ab6b9a8b9cdb452d661106ca11d2c0884eaa37cc8887d5b"  # newton 1.9.0rc1 / 1.9.0 / main
COLOR_MASKS_SHA256 = "367118b91937cf90b8b3f5aa17d279e8c39a64a8a82730ad58b1aa4f61c13a91"  # newton 1.9.0rc1 / 1.9.0 / main
_lock = threading.Lock()


def _group_pair_allowed(group_a: int, group_b: int) -> bool:
    if group_a == 0 or group_b == 0:
        return False
    if group_a > 0:
        return group_a == group_b or group_b < 0
    return group_a != group_b


def _extract_residual_neighbors(
    model,
    selected_shapes: np.ndarray,
    groups: np.ndarray,
    bodies: np.ndarray,
    body_filter_set: set[tuple[int, int]],
) -> dict[int, set[int]]:
    """Return local-index adjacency of shape-pair filters not already covered by groups, same-body, or body_filters."""
    n = int(selected_shapes.shape[0])
    if n < 2:
        return {}
    if n * (n - 1) // 2 < len(model.shape_collision_filter_pairs):
        sa, sb = np.triu_indices(n, k=1)
        cand = np.column_stack((selected_shapes[sa], selected_shapes[sb]))
        mask = model.shape_collision_filter_mask(cand)
        local_a, local_b = sa[mask], sb[mask]
    else:
        pairs = model.shape_collision_filter_pairs_array()
        if pairs.shape[0] == 0:
            return {}
        g2l = np.full(model.shape_count, -1, dtype=np.int32)
        g2l[selected_shapes] = np.arange(n, dtype=np.int32)
        la = g2l[pairs[:, 0]]
        lb = g2l[pairs[:, 1]]
        keep = (la >= 0) & (lb >= 0) & (la != lb)
        local_a, local_b = la[keep], lb[keep]

    neighbors: dict[int, set[int]] = defaultdict(set)
    for a_raw, b_raw in zip(local_a.tolist(), local_b.tolist(), strict=True):
        ba, bb = int(bodies[a_raw]), int(bodies[b_raw])
        if ba == bb:
            continue
        bpair = (ba, bb) if ba < bb else (bb, ba)
        if bpair in body_filter_set:
            continue
        if not _group_pair_allowed(int(groups[a_raw]), int(groups[b_raw])):
            continue
        neighbors[a_raw].add(b_raw)
        neighbors[b_raw].add(a_raw)
    return neighbors


def _has_real_pair(
    b1: np.ndarray,
    b2: np.ndarray,
    same_class: bool,
    body_filter_set: set[tuple[int, int]],
) -> bool:
    """Whether two twin classes contain at least one shape pair not excluded by same-body or body_filters."""
    if same_class:
        m = int(b1.shape[0])
        if m <= 1:
            return False
        vals = b1.tolist()
        for i in range(m):
            bi = vals[i]
            for j in range(i + 1, m):
                bj = vals[j]
                if (bi, bj) not in body_filter_set:
                    return True
        return False
    v1 = b1.tolist()
    v2 = b2.tolist()
    for bi in v1:
        for bj in v2:
            if bi == bj:
                continue
            pair = (bi, bj) if bi < bj else (bj, bi)
            if pair not in body_filter_set:
                return True
    return False


def _connected_components(adj: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of a symmetric boolean adjacency matrix (ignoring diagonal self-loops)."""
    k = int(adj.shape[0])
    comp = np.full(k, -1, dtype=np.int32)
    cid = 0
    for start in range(k):
        if comp[start] != -1:
            continue
        stack = [start]
        comp[start] = cid
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]).tolist():
                if v != u and comp[v] == -1:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    return comp, cid


def _solve_class_biclique_cover(
    class_groups: np.ndarray,
    required: np.ndarray,
    forbidden: np.ndarray,
    *,
    max_bits: int = 32,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Cover every ``required`` pair without touching any ``forbidden`` pair in <= ``max_bits`` MuJoCo mask bits."""
    k = int(class_groups.shape[0])
    uncovered = np.triu(required, 0).copy()
    if not np.any(uncovered):
        return np.zeros(k, dtype=np.uint32), np.zeros(k, dtype=np.uint32), 0

    allow = ~forbidden
    static_candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen_keys: set[tuple[bytes, bytes]] = set()

    def add_static(left: np.ndarray, right: np.ndarray) -> None:
        if not np.any(left) or not np.any(right):
            return
        if np.any(forbidden[np.ix_(left, right)]):
            return
        lk = np.packbits(left).tobytes()
        rk = np.packbits(right).tobytes()
        if rk < lk:
            left, right = right, left
            lk, rk = rk, lk
        key = (lk, rk)
        if key in seen_keys:
            return
        cov = np.triu((left[:, None] & right[None, :]) | (right[:, None] & left[None, :]), 0)
        if not np.any(cov & uncovered):
            return
        seen_keys.add(key)
        static_candidates.append((left.copy(), right.copy(), cov))

    # 1. Positive group cliques, clean cores, and intra-group forbidden-component binary codes.
    pos_groups = np.unique(class_groups[class_groups > 0])
    for g in pos_groups.tolist():
        members = class_groups == g
        add_static(members, members)
        clean = members & ~np.any(forbidden[:, members], axis=1)
        add_static(clean, clean)
        m_idx = np.flatnonzero(members)
        if m_idx.shape[0] > 1:
            comp, ncomp = _connected_components(forbidden[np.ix_(m_idx, m_idx)])
            if ncomp >= 2:
                for b in range((ncomp - 1).bit_length()):
                    left = np.zeros(k, dtype=bool)
                    right = np.zeros(k, dtype=bool)
                    left[m_idx[(comp & (1 << b)) == 0]] = True
                    right[m_idx[(comp & (1 << b)) != 0]] = True
                    add_static(left, right)

    # 2. Positive-vs-negative bicliques (whole and clean).
    pos_mask = class_groups > 0
    neg_mask = class_groups < 0
    if np.any(pos_mask) and np.any(neg_mask):
        add_static(pos_mask, neg_mask)
        pos_clean = pos_mask & ~np.any(forbidden[:, neg_mask], axis=1)
        neg_clean = neg_mask & ~np.any(forbidden[:, pos_mask], axis=1)
        add_static(pos_clean, neg_mask)
        add_static(pos_mask, neg_clean)
        add_static(pos_clean, neg_clean)

    # 3. Negative-group binary codes (covers M negative groups in ceil(log2(M)) bits).
    neg_groups, neg_inv = np.unique(class_groups[neg_mask], return_inverse=True)
    if neg_groups.shape[0] > 1:
        neg_indices = np.flatnonzero(neg_mask)
        for b in range((neg_groups.shape[0] - 1).bit_length()):
            left = np.zeros(k, dtype=bool)
            right = np.zeros(k, dtype=bool)
            left[neg_indices[(neg_inv & (1 << b)) == 0]] = True
            right[neg_indices[(neg_inv & (1 << b)) != 0]] = True
            add_static(left, right)
            add_static(left & ~np.any(forbidden[:, right], axis=1), right)
            add_static(left, right & ~np.any(forbidden[:, left], axis=1))

    # 4. Global forbidden-component binary codes (covers cross-component pairs in ceil(log2(C)) bits).
    g_comp, g_ncomp = _connected_components(forbidden)
    if g_ncomp >= 2:
        for b in range((g_ncomp - 1).bit_length()):
            left = (g_comp & (1 << b)) == 0
            right = (g_comp & (1 << b)) != 0
            add_static(left, right)

    # 5. Per-group-pair bicliques.
    all_groups = np.unique(class_groups)
    for i, ga in enumerate(all_groups.tolist()):
        ma = class_groups == ga
        for gb in all_groups[i + 1 :].tolist():
            if _group_pair_allowed(ga, gb):
                mb = class_groups == gb
                add_static(ma, mb)

    selected: list[tuple[np.ndarray, np.ndarray]] = []
    while np.any(uncovered) and len(selected) < max_bits:
        best_score = 0
        best_choice: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for left, right, cov in static_candidates:
            score = int(np.count_nonzero(uncovered & cov))
            if score > best_score:
                best_score = score
                best_choice = (left, right, cov)

        uncovered_sym = uncovered | uncovered.T
        active_nodes = np.flatnonzero(np.any(uncovered_sym, axis=1))
        for u in active_nodes.tolist():
            # Maximal biclique seeded by u's uncovered required neighborhood.
            r0 = uncovered_sym[u]
            left = np.all(allow[:, r0], axis=1)
            right = np.all(allow[left, :], axis=0)
            cov = np.triu((left[:, None] & right[None, :]) | (right[:, None] & left[None, :]), 0)
            score = int(np.count_nonzero(uncovered & cov))
            if score > best_score:
                best_score = score
                best_choice = (left, right, cov)

            # Maximal biclique seeded by u's full allowed neighborhood.
            right2 = allow[u]
            left2 = np.all(allow[:, right2], axis=1)
            cov2 = np.triu((left2[:, None] & right2[None, :]) | (right2[:, None] & left2[None, :]), 0)
            score2 = int(np.count_nonzero(uncovered & cov2))
            if score2 > best_score:
                best_score = score2
                best_choice = (left2, right2, cov2)

        if best_choice is None:
            break
        left, right, cov = best_choice
        selected.append((left, right))
        uncovered[cov] = False

    if np.any(uncovered):
        return None

    class_type = np.zeros(k, dtype=np.uint32)
    class_affinity = np.zeros(k, dtype=np.uint32)
    for bit_index, (left, right) in enumerate(selected):
        bit = np.uint32(1) << np.uint32(bit_index)
        class_type[left] |= bit
        class_affinity[right] |= bit

    actual = ((class_type[:, None] & class_affinity[None, :]) != 0) | (
        (class_type[None, :] & class_affinity[:, None]) != 0
    )
    if not np.all(actual[required]) or np.any(actual[forbidden]):
        raise RuntimeError("Internal error: compiled MuJoCo collision masks violated graph constraints")
    return class_type, class_affinity, len(selected)


def compile_residual_collision_masks(
    model,
    selected_shapes: np.ndarray,
    body_filters: Iterable[tuple[int, int]],
    *,
    max_bits: int = 32,
):
    """Compile Newton groups + partial-body shape filters into exact MuJoCo masks via twin compression."""
    from newton._src.solvers.mujoco.collision_masks import CollisionGraphCompileResult

    selected_shapes = np.asarray(selected_shapes, dtype=np.int64)
    n = int(selected_shapes.shape[0])
    groups = model.shape_collision_group.numpy()[selected_shapes].astype(np.int64, copy=False)
    bodies = model.shape_body.numpy()[selected_shapes].astype(np.int64, copy=False)
    body_filter_set = {
        (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
        for a, b in body_filters
    }

    residual_neighbors = _extract_residual_neighbors(model, selected_shapes, groups, bodies, body_filter_set)

    # Lossless twin-class compression: shapes with identical (group, residual_neighbors) share exact masks.
    sig_to_members: dict[tuple[int, frozenset[int]], list[int]] = defaultdict(list)
    for idx in np.flatnonzero(groups != 0).tolist():
        sig = (int(groups[idx]), frozenset(residual_neighbors.get(idx, ())))
        sig_to_members[sig].append(idx)

    if not sig_to_members:
        zeros = np.zeros(n, dtype=np.uint32)
        return CollisionGraphCompileResult(
            collision_type=zeros,
            collision_affinity=zeros.copy(),
            bit_count=0,
            exact=True,
            uncovered_pair_count=0,
            skipped=False,
        )

    class_members: list[np.ndarray] = []
    class_groups_list: list[int] = []
    class_bodies: list[np.ndarray] = []
    class_rep: list[int] = []
    for (g, _), members in sig_to_members.items():
        m_arr = np.asarray(members, dtype=np.int32)
        class_members.append(m_arr)
        class_groups_list.append(g)
        class_bodies.append(np.unique(bodies[m_arr]))
        class_rep.append(members[0])

    k = len(class_members)
    class_groups = np.asarray(class_groups_list, dtype=np.int64)
    required = np.zeros((k, k), dtype=bool)
    forbidden = np.zeros((k, k), dtype=bool)

    for c1 in range(k):
        g1 = class_groups_list[c1]
        rep1 = class_rep[c1]
        nbrs1 = residual_neighbors.get(rep1)
        for c2 in range(c1, k):
            if not _has_real_pair(class_bodies[c1], class_bodies[c2], c1 == c2, body_filter_set):
                continue
            g2 = class_groups_list[c2]
            is_allowed = _group_pair_allowed(g1, g2)
            if is_allowed and c1 != c2 and nbrs1 and class_rep[c2] in nbrs1:
                is_allowed = False
            if is_allowed:
                required[c1, c2] = required[c2, c1] = True
            else:
                forbidden[c1, c2] = forbidden[c2, c1] = True

    solved = _solve_class_biclique_cover(class_groups, required, forbidden, max_bits=max_bits)
    if solved is None:
        return None
    class_type, class_affinity, bit_count = solved

    collision_type = np.zeros(n, dtype=np.uint32)
    collision_affinity = np.zeros(n, dtype=np.uint32)
    for c, members in enumerate(class_members):
        collision_type[members] = class_type[c]
        collision_affinity[members] = class_affinity[c]

    return CollisionGraphCompileResult(
        collision_type=collision_type,
        collision_affinity=collision_affinity,
        bit_count=bit_count,
        exact=True,
        uncovered_pair_count=0,
        skipped=False,
    )


def installed() -> bool:
    from newton.solvers import SolverMuJoCo

    return getattr(SolverMuJoCo, "_ars_collision_masks_patch", None) == PATCH_ID


def _matches_newton_fingerprint(solver_cls) -> bool:
    compile_group = getattr(solver_cls, "_compile_group_collision_masks", None)
    color_masks = getattr(solver_cls, "_collision_color_masks", None)
    if compile_group is None or color_masks is None:
        return False
    try:
        if color_masks(32) != (1, 1):
            return False
        group_sha = hashlib.sha256(inspect.getsource(compile_group).encode()).hexdigest()
        color_sha = hashlib.sha256(inspect.getsource(color_masks).encode()).hexdigest()
    except Exception:
        return False
    return group_sha == COMPILE_GROUP_SHA256 and color_sha == COLOR_MASKS_SHA256


def install() -> bool:
    """Install the residual collision-mask compiler on Newton SolverMuJoCo (process-wide, self-disabling)."""
    from newton.solvers import SolverMuJoCo

    with _lock:
        if installed():
            return True
        if not _matches_newton_fingerprint(SolverMuJoCo):
            return False
        original = SolverMuJoCo._compile_group_collision_masks

        def _compile_group_collision_masks_with_residuals(
            model,
            selected_shapes: np.ndarray,
            body_filters: Iterable[tuple[int, int]],
        ):
            body_filters_list = list(body_filters)
            result = original(model, selected_shapes, body_filters_list)
            if result is not None:
                return result
            result = compile_residual_collision_masks(model, selected_shapes, body_filters_list)
            if result is None:
                raise ValueError(f"Cannot encode collision filters for {len(selected_shapes)} shapes in 32 MuJoCo bits")
            return result

        SolverMuJoCo._ars_orig_compile_group_collision_masks = staticmethod(original)
        SolverMuJoCo._compile_group_collision_masks = staticmethod(_compile_group_collision_masks_with_residuals)
        SolverMuJoCo._ars_collision_masks_patch = PATCH_ID
        return True

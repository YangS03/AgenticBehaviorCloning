"""Collision fidelity: how far convex collision pieces stray from the visual surface, and the automatic fit loop that
keeps refining them until they follow it while preserving openings, containment, and piece budgets.

``deviation`` is the COL-02 measure (checks/mj.py, ars.world.assets.mjcf.surface) on plain trimesh meshes: the visual
surface and the exposed collider surface (collider samples pushed ``probe`` outwards that land inside no other piece),
compared by the two-way maximum nearest distance from points every 2 mm to a 0.5 mm reference sampling (two
independent 2 mm samplings, as COL-02 takes them, read 3-4 mm on a perfect fit; this reads about 1 mm). ``fit`` runs
the strategies of ``STRATEGIES`` in order, cheapest first, until one reaches ``target`` (max(2 mm, 1 % of the
bounding-box diagonal)) without sealing detected cavities; when none does it keeps the closest opening-preserving fit,
never worse than the stand-in hull or an optional ``baseline_pieces`` fit (checked after final piece sealing; when both
fits meet ``target`` without sealing, fewer pieces is intentionally preferred for faster simulation). A
refinement fit is then sealed (``seal``: the ``convex.merge`` step CoACD's pieces get in ``convex.decompose``), keeping
every merge strictly within ``goal`` (or pre-seal deviation when over target) and outside open-cavity witness probes.
Fits that converge before their wall-clock deadline are deterministic for a fixed seed; deadline-limited fits can vary
slightly in round/piece count with host speed. Its record is internal bookkeeping (the pack's
``<name>.collision-fidelity.json``, the library's catalogue): agents never see the numbers.

Strategies, cheapest first: ``hulls`` (one convex hull per loose part, joined down to the piece budget);
``shell grid`` (hollow cavities/vessels: thin flat floor kept intact as one solid piece, walls clipped into angular
sectors around the vessel axis and refined); ``spatial refinement`` (planar cuts at midpoints and flat face levels,
loose parts first); CoACD with the requested options (overlapped with spatial refinement on the default ladder);
CoACD with finer concavity threshold and more pieces. Heavy imports happen on call.
"""
import math
import os
import time

from ars.world.assets.collision.fidelity_geom import (
    HULLS_TIME_FRACTION,
    LADDER_ROOM,
    MAX_SAMPLES,
    MEDIUM_PROP_DIAG_M,
    MIN_PIECE_VOLUME_M3,
    OPENING_SEAL_THRESHOLD,
    PROBE_M,
    REFERENCE_DIVISOR,
    SAGITTA,
    SCHEMA,
    SMALL_PROP_DIAG_M,
    SPACING_M,
    STRATEGIES,
    TARGET_DIAGONAL_FRACTION,
    TARGET_MIN_M,
    TIME_CAP_S,
    _KD_WORKERS,
    _kd_workers,
    _is_better_result,
    _is_worse_than_reference,
    VisualReference,
    _planes,
    _ray_grid_hits_axis,
    _sample,
    build_opening_probes,
    check_openings,
    deviation,
    seal,
    shell_hull,
    target,
)
from ars.world.assets.collision.fidelity_refine import (
    _best_split,
    _cartesian_candidates,
    _clip,
    _cylinder_candidates,
    _excess,
    _fast_loose_groups,
    _groups,
    _halves,
    _is_vessel_candidate,
    _levels,
    _merge_cells,
    refine,
    shell_grid,
    spatial,
    vessel_axis,
)


def coacd_ladder(coacd, budget):
    """The CoACD options tried after the requested ones: finer threshold and preprocess grid, more pieces."""
    finer = dict(coacd, threshold=min(coacd['threshold'], .02), preprocess_resolution=max(coacd['preprocess_resolution'], 60),
                 max_pieces=min(budget, max(coacd['max_pieces'], 32)))
    finest = dict(coacd, threshold=.01, preprocess_resolution=max(coacd['preprocess_resolution'], 60), max_pieces=budget)
    return [('coacd finer', finer), ('coacd finest', finest)]


def _joint(a, b):
    """(volume the joint hull of pieces a and b adds, that hull)."""
    import numpy as np
    import trimesh
    joint = trimesh.convex.convex_hull(np.vstack((a.vertices, b.vertices)))
    return joint.volume - a.volume - b.volume, joint


def hulls(mesh, budget, deadline=None, parts=None):
    """One convex hull per loose part (`parts`, else convex.components), joined down to `budget`.
    Exact O(N^2) heap for N <= 64; spatial KNN candidate pairs for huge N > 64."""
    import heapq
    import numpy as np
    from ars.world.assets.collision.convex import components
    pieces = dict(enumerate(part.convex_hull for part in (components(mesh) if parts is None else parts)))
    cap = max(1, budget)
    if len(pieces) <= cap:
        return list(pieces.values())

    def priced(i, j):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f'hulls: {len(pieces)} parts left at the time budget')
        return (_joint(pieces[i], pieces[j])[0], i, j)

    keys = sorted(pieces)
    if len(keys) <= 64:
        heap = [priced(i, j) for n, i in enumerate(keys) for j in keys[n + 1:]]
    else:
        from scipy.spatial import cKDTree
        bounds = {k: pieces[k].bounds for k in keys}
        bvols = {k: float(np.prod(np.maximum(bounds[k][1] - bounds[k][0], 1e-6))) for k in keys}

        def fast_priced(i, j):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f'hulls: {len(pieces)} parts left at the time budget')
            lo = np.minimum(bounds[i][0], bounds[j][0])
            hi = np.maximum(bounds[i][1], bounds[j][1])
            return (float(np.prod(np.maximum(hi - lo, 1e-6))) - bvols[i] - bvols[j], i, j)

        centres = np.array([0.5 * (bounds[k][0] + bounds[k][1]) for k in keys])
        k_nn = min(12, len(keys))
        _, nbrs = cKDTree(centres).query(centres, k=k_nn, workers=_kd_workers())
        seen = set()
        heap = []
        for idx_a, row in enumerate(nbrs):
            i = keys[idx_a]
            for idx_b in np.atleast_1d(row):
                j = keys[int(idx_b)]
                if i == j:
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair not in seen:
                    seen.add(pair)
                    heap.append(fast_priced(pair[0], pair[1]))
        heapq.heapify(heap)
        new = len(keys)
        while len(pieces) > cap:
            while heap:
                _, i, j = heapq.heappop(heap)
                if i in pieces and j in pieces:
                    break
            else:
                alive = sorted(pieces)
                c_arr = np.array([0.5 * (bounds[k][0] + bounds[k][1]) for k in alive])
                d, nb = cKDTree(c_arr).query(c_arr, k=2)
                best_idx = int(np.argmin(d[:, 1]))
                i, j = alive[best_idx], alive[int(nb[best_idx, 1])]
            pieces[new] = _joint(pieces.pop(i), pieces.pop(j))[1]
            bounds[new] = pieces[new].bounds
            bvols[new] = float(np.prod(np.maximum(bounds[new][1] - bounds[new][0], 1e-6)))
            alive = [k for k in pieces if k != new]
            new_c = 0.5 * (bounds[new][0] + bounds[new][1])
            dists = [float(np.linalg.norm(0.5 * (bounds[k][0] + bounds[k][1]) - new_c)) for k in alive]
            for idx_k in np.argsort(dists)[:12]:
                heapq.heappush(heap, fast_priced(alive[int(idx_k)], new))
            new += 1
        return list(pieces.values())
    heapq.heapify(heap)
    new = len(keys)
    while len(pieces) > cap:
        _, i, j = heapq.heappop(heap)
        if i not in pieces or j not in pieces:
            continue
        pieces[new] = _joint(pieces.pop(i), pieces.pop(j))[1]
        for other in [k for k in pieces if k != new]:
            heapq.heappush(heap, priced(other, new))
        new += 1
    return list(pieces.values())


def _child(send, decompose, options):
    """The child of `_bounded`: ([(vertices, faces)], elapsed_s) or the error, through the pipe."""
    t0 = time.monotonic()
    try:
        send.send(([(p.vertices, p.faces) for p in decompose(options)], time.monotonic() - t0))
    except BaseException as exc:
        send.send(exc if isinstance(exc, Exception) else RuntimeError(repr(exc)))
    finally:
        send.close()


class _AsyncChild:
    """Async handle for a bounded child decompose() process so CoACD can overlap with spatial refinement."""

    def __init__(self, decompose, options):
        import multiprocessing
        context = multiprocessing.get_context('fork' if hasattr(os, 'fork') else 'spawn')
        self.receive, send = context.Pipe(duplex=False)
        self.process = context.Process(target=_child, args=(send, decompose, options), daemon=True)
        self.began = time.monotonic()
        self.elapsed_s = None
        self.process.start()
        send.close()

    def wait(self, deadline):
        import trimesh
        try:
            if not self.receive.poll(max(0.0, deadline - time.monotonic())):
                raise TimeoutError('time cap')
            result = self.receive.recv()
        finally:
            self.cancel()
        if isinstance(result, Exception):
            raise result
        raw_pieces, self.elapsed_s = result
        return [trimesh.Trimesh(vertices, faces, process=False) for vertices, faces in raw_pieces]

    def cancel(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.process = None
        if self.receive is not None:
            self.receive.close()
            self.receive = None


def _bounded(decompose, options, deadline):
    """decompose(options) in a child process killed at `deadline` (TimeoutError)."""
    return _AsyncChild(decompose, options).wait(deadline)


def _smart_budget(mesh, requested_budget, hull_dev_m, explicit_budget, *, has_cavity=False, n_parts=1):
    """Piece & contact budget: respects caller's explicit `max_pieces` and preserves full budget for hollow/cavity
    dishes (e.g. weighing boats), while capping solid tiny clutter props (e.g. 6 cm mushrooms) so fitting never
    explodes piece count and contact pairs."""
    if explicit_budget or has_cavity:
        return int(requested_budget)
    import numpy as np
    diag = float(np.linalg.norm(mesh.extents))
    if diag < SMALL_PROP_DIAG_M:
        cap = 12 if (hull_dev_m > 0.012 or int(n_parts) >= 4) else 6
        return min(int(requested_budget), cap)
    if diag < MEDIUM_PROP_DIAG_M and hull_dev_m <= 0.010:
        return min(int(requested_budget), 12)
    return int(requested_budget)


def effective_budget(mesh, requested_budget, explicit_budget, *, hull_dev_m=None, has_cavity=None, parts=None):
    """Compute the effective piece budget for `mesh` matching `fit()` (used by cache validation and refit backfill)."""
    if explicit_budget:
        return int(requested_budget)
    import numpy as np
    diag = float(np.linalg.norm(mesh.extents))
    if diag >= MEDIUM_PROP_DIAG_M:
        return int(requested_budget)
    goal = target(mesh)
    if hull_dev_m is None:
        hull_dev_m = deviation(mesh, [mesh.convex_hull])['max_m']
    if has_cavity is None:
        if hull_dev_m > max(2.0 * goal, 0.008):
            probes = build_opening_probes(mesh, goal)
            has_cavity = len(probes) >= 4
        else:
            has_cavity = False
    n_parts = 1
    if diag < SMALL_PROP_DIAG_M and not has_cavity and hull_dev_m <= 0.012:
        if parts is not None:
            n_parts = len(parts)
        else:
            from ars.world.assets.collision.convex import components
            n_parts = len(components(mesh))
    return _smart_budget(mesh, requested_budget, hull_dev_m, explicit_budget, has_cavity=has_cavity, n_parts=n_parts)


def _total_cpu_time():
    """Process + waited child CPU seconds (so child CoACD CPU is counted when detecting host starvation)."""
    try:
        t = os.times()
        return float(t.user + t.system + t.children_user + t.children_system)
    except Exception:
        return time.process_time()


def fit(mesh, decompose, coacd, budget, *, goal=None, time_cap=TIME_CAP_S, strategies=None, parts=None,
        baseline_pieces=None, explicit_budget=True):
    """The fit loop: runs `STRATEGIES` cheapest first until one reaches `goal` without sealing openings; load-aware
    deadline prevents starvation when no open fit exists yet while respecting `time_cap` once an open fit is in hand;
    never returns a final post-seal fit worse than the stand-in hull or optional `baseline_pieces`.
    Returns (pieces, record)."""
    start_wall = time.monotonic()
    start_cpu = _total_cpu_time()
    goal = target(mesh) if goal is None else goal
    vref = VisualReference(mesh)

    stand_in = [mesh.convex_hull]
    hull_measured = deviation(mesh, stand_in, visual_ref=vref)
    if hull_measured['max_m'] > max(2.0 * goal, 0.008):
        opening_probes = build_opening_probes(mesh, goal, visual_ref=vref)
        probe_reason = 'no_witnesses' if len(opening_probes) < 4 else None
    else:
        opening_probes = None
        probe_reason = 'near_convex'
    has_cavity = opening_probes is not None and len(opening_probes) >= 4
    hull_open = check_openings(stand_in, opening_probes, reason=probe_reason)
    n_parts_hint = len(parts) if parts is not None else 1
    if (not explicit_budget and not has_cavity and hull_measured['max_m'] <= 0.012
            and parts is None and float(mesh.extents @ mesh.extents) < SMALL_PROP_DIAG_M ** 2):
        from ars.world.assets.collision.convex import components
        n_parts_hint = len(components(mesh))
    eff_budget = _smart_budget(mesh, budget, hull_measured['max_m'], explicit_budget,
                               has_cavity=has_cavity, n_parts=n_parts_hint)
    eff_coacd = dict(coacd, max_pieces=min(coacd['max_pieces'], eff_budget))

    chosen = tuple(strategies or STRATEGIES)
    # Default pack._collision passes either STRATEGIES (<= max_pieces parts) or STRATEGIES[:4] (> max_pieces parts):
    # both are standard ladder invocations and receive all adaptive speedups (async CoACD overlap, vessel gating,
    # small-prop skips). Custom subsets (e.g. strategies=('coacd',)) run verbatim.
    adaptive = (strategies is None or chosen == STRATEGIES or chosen == STRATEGIES[:4])

    attempts, best, best_open = [], None, None
    first_coacd_s, first_coacd_dev = None, None

    def effective_deadline():
        if time_cap <= 0:
            return start_wall + time_cap
        # Once we already have a valid open fit, strictly honour time_cap so fits never run past 90 s.
        if best is not None and not best_open['sealed']:
            return start_wall + time_cap
        wall_el = time.monotonic() - start_wall
        cpu_el = max(0.0, _total_cpu_time() - start_cpu)
        if wall_el > 5.0 and cpu_el < 0.5 * time_cap and wall_el > 2.0 * max(cpu_el, 0.1):
            factor = min(1.5, wall_el / max(cpu_el, 0.1) * 0.40)
            ext = min(time_cap * max(1.0, factor), time_cap + 45.0)
            return start_wall + ext
        return start_wall + time_cap

    def stage_deadline(fraction, floor_s=2.0):
        dl = effective_deadline()
        if time_cap <= 0:
            return dl
        # Reserve a small sealing margin on normal caps so shell_grid + spatial + coacd + seal stays within time_cap.
        reserve = 3.5 if (time_cap >= 30.0 and best is not None and not best_open['sealed']) else 0.0
        usable_dl = max(time.monotonic(), dl - reserve)
        cap = max(floor_s, fraction * time_cap)
        if eff_budget <= 12:
            cap = min(cap, 10.0)
        return min(usable_dl, time.monotonic() + cap)

    def coacd_run(options, cap_s=None):
        def _exec(history):
            if best is None:
                return decompose(options), None
            dl = effective_deadline()
            if cap_s is not None and not best_open['sealed'] and time_cap > 0:
                dl = min(dl, time.monotonic() + cap_s)
            return _bounded(decompose, options, dl), None
        return _exec

    def _run_hulls(history):
        if parts is not None and len(parts) <= 1:
            return stand_in, hull_measured
        res = hulls(mesh, eff_budget, start_wall + HULLS_TIME_FRACTION * time_cap, parts)
        if len(res) == 1 and abs(res[0].volume - stand_in[0].volume) <= 1e-12:
            return stand_in, hull_measured
        return res, None

    runs = dict([('hulls', _run_hulls),
                 ('coacd', coacd_run(eff_coacd)),
                 ('shell grid', lambda history: shell_grid(mesh, eff_budget, goal, stage_deadline(0.45), history,
                                                           visual_ref=vref, opening_probes=opening_probes)),
                 ('spatial refinement', lambda history: spatial(mesh, eff_budget, goal, stage_deadline(0.55), history,
                                                                visual_ref=vref, opening_probes=opening_probes)),
                 *((name, coacd_run(options, cap_s=15.0)) for name, options in coacd_ladder(eff_coacd, eff_budget))])

    # Overlap `coacd` in a child process while `spatial refinement` runs on the default ladder (deterministic order).
    overlap_coacd = (adaptive and time_cap > 0 and 'spatial refinement' in chosen and 'coacd' in chosen
                     and chosen.index('coacd') == chosen.index('spatial refinement') + 1)
    async_coacd = None
    try:
        for name in chosen:
            run = runs[name]
            dl = effective_deadline()
            if best is not None and time.monotonic() > dl:
                attempts.append(dict(strategy=name, skipped='time cap'))
                continue
            if adaptive and name == 'shell grid' and not _is_vessel_candidate(mesh, opening_probes):
                attempts.append(dict(strategy=name, skipped='not a vessel'))
                continue
            late_coacd = best is not None and name != 'coacd' and name.startswith('coacd')
            if late_coacd and adaptive:
                best_ok_close = (not best_open['sealed']) and (best[1]['max_m'] <= 1.5 * goal)
                coacd_far = (not best_open['sealed'] and first_coacd_dev is not None
                             and first_coacd_dev > 1.5 * best[1]['max_m'])
                if (eff_budget <= 12 or best_ok_close or coacd_far or first_coacd_s is None
                        or first_coacd_s > 12.0 or dl - time.monotonic() < LADDER_ROOM * first_coacd_s):
                    attempts.append(dict(strategy=name, skipped='time cap'))
                    continue
            elif late_coacd and first_coacd_s is not None and dl - time.monotonic() < LADDER_ROOM * first_coacd_s:
                attempts.append(dict(strategy=name, skipped='time cap'))
                continue
            if overlap_coacd and name == 'spatial refinement' and best is not None and async_coacd is None:
                try:
                    async_coacd = _AsyncChild(decompose, eff_coacd)
                except Exception:
                    async_coacd = None
            history, began, measured_child_s = [], time.monotonic(), None
            try:
                if name == 'coacd' and async_coacd is not None:
                    began = async_coacd.began
                    coacd_dl = effective_deadline()
                    if best is not None and not best_open['sealed'] and time_cap > 0:
                        reserve = 3.5 if time_cap >= 30.0 else 0.0
                        c_cap = min(32.0, 0.40 * time_cap)
                        coacd_dl = min(max(time.monotonic(), coacd_dl - reserve), began + c_cap)
                    pieces, measured = async_coacd.wait(coacd_dl), None
                    measured_child_s = async_coacd.elapsed_s
                    async_coacd = None
                else:
                    pieces, measured = run(history)
                solid = [p for p in pieces or [] if len(p.faces) >= 4 and abs(p.volume) >= MIN_PIECE_VOLUME_M3]
                if solid and len(solid) < len(pieces):
                    pieces, measured = solid, None
                if not pieces or len(pieces) > eff_budget:
                    attempts.append(dict(strategy=name, error=f'{len(pieces or [])} pieces (budget {eff_budget})'))
                    continue
                measured = measured or deviation(mesh, pieces, visual_ref=vref)
                op = check_openings(pieces, opening_probes, reason=probe_reason)
            except Exception as exc:
                if name == 'coacd':
                    async_coacd = None
                attempts.append(dict(strategy=name, error=f'{type(exc).__name__}: {exc}'[:300]))
                continue
            row = dict(strategy=name, pieces=len(pieces), deviation_m=measured['max_m'], mean_m=measured['mean_m'],
                       seconds=round(measured_child_s if measured_child_s is not None else (time.monotonic() - began), 2))
            if op['tested']:
                row['openings_blocked'] = op['blocked_fraction']
                if op['sealed']:
                    row['seals_opening'] = True
            if name == 'coacd':
                first_coacd_s = row['seconds']
                first_coacd_dev = measured['max_m']
            if history:
                row['rounds'] = len(history)
            attempts.append(row)
            if best is None or _is_better_result(len(pieces), measured['max_m'], op['sealed'],
                                                 len(best[0]), best[1]['max_m'], best_open['sealed'], goal):
                best = (pieces, measured, name)
                best_open = op
            if measured['max_m'] <= goal and not op['sealed']:
                break
            if adaptive and name == 'shell grid' and not op['sealed'] and measured['max_m'] <= goal * 1.05:
                break
    finally:
        if async_coacd is not None:
            async_coacd.cancel()

    if best is None:
        raise ValueError('no collision strategy produced pieces: ' + '; '.join(a.get('error', '') for a in attempts))

    pieces, measured, name = best
    fit_m, unsealed = measured['max_m'], len(pieces)
    # Seal touching pieces while strictly preserving target/pre-seal deviation and open cavities.
    seal_rem = max(1.5, effective_deadline() - time.monotonic()) if time_cap > 0 else 2.0
    seal_dl = time.monotonic() + min(4.0, seal_rem)
    seal_cap = goal if fit_m <= goal else fit_m
    sealed = (pieces if name.startswith('coacd') or len(pieces) < 2
              else seal(mesh, pieces, seal_cap, visual_ref=vref, opening_probes=opening_probes, deadline=seal_dl))
    if len(sealed) < unsealed:
        cand_m = deviation(mesh, sealed, visual_ref=vref)
        cand_op = check_openings(sealed, opening_probes, reason=probe_reason)
        if not (cand_op['sealed'] and not best_open['sealed']) and cand_m['max_m'] <= seal_cap:
            pieces, measured, best_open = sealed, cand_m, cand_op

    # Final post-seal never-worse check against the stand-in hull (when hulls are in the strategy set).
    if ('hulls' in chosen
            and _is_worse_than_reference(len(pieces), measured['max_m'], best_open['sealed'],
                                         1, hull_measured['max_m'], hull_open['sealed'], goal)):
        pieces, measured, best_open, name = stand_in, hull_measured, hull_open, 'hulls'
        fit_m, unsealed = hull_measured['max_m'], 1

    # Final post-seal never-worse check against optional supplied `baseline_pieces`.
    kept_previous = False
    kept_previous_reason = None
    if baseline_pieces:
        base_solid = [p for p in baseline_pieces if abs(p.volume) >= MIN_PIECE_VOLUME_M3]
        if base_solid and len(base_solid) <= budget:
            base_m = deviation(mesh, base_solid, visual_ref=vref)
            base_op = check_openings(base_solid, opening_probes, reason=probe_reason)
            if _is_worse_than_reference(len(pieces), measured['max_m'], best_open['sealed'],
                                        len(base_solid), base_m['max_m'], base_op['sealed'], goal):
                kept_previous = True
                kept_previous_reason = ('new fit sealed opening' if best_open['sealed'] and not base_op['sealed']
                                        else 'previous fit closer or fewer pieces')
                pieces, measured, best_open = base_solid, base_m, base_op
                fit_m, unsealed, name = base_m['max_m'], len(base_solid), 'previous'

    rec = dict(schema=SCHEMA, target_m=goal, deviation_m=measured['max_m'], mean_m=measured['mean_m'],
               within_target=bool(measured['max_m'] <= goal and not best_open['sealed']),
               fit_deviation_m=fit_m, strategy=name, pieces=len(pieces), budget=eff_budget,
               sealed_from=unsealed, openings=best_open, attempts=attempts,
               seconds=round(time.monotonic() - start_wall, 2),
               cpu_seconds=round(max(0.0, _total_cpu_time() - start_cpu), 2))
    if kept_previous:
        rec['kept_previous'] = True
        rec['kept_previous_reason'] = kept_previous_reason
    return pieces, rec

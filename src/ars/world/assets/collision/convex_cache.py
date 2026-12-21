"""Two-level convex collision cache (immutable fits + pinned file references) and core-aware host fit slots."""
import asyncio
from contextlib import asynccontextmanager, contextmanager
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import uuid
import warnings

from ars.world.assets.limits import MAX_COLLIDERS
from ars.world.assets.sources import digest

CACHE_SCHEMA = 9  # bump when the fit algorithm or cache format changes
WATERTIGHT = {"preprocess_mode": "off"}
_LOG = logging.getLogger(__name__)
_WARNED_LOCK_DIRS = set()


def available_cores():
    """Number of CPU cores available to this process (respecting Linux CPU affinity masks)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return n
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def fit_concurrency():
    """Bounded concurrent collision fit limit scaled to available cores (or ARS_FIT_CONCURRENCY override).
    Leaves headroom for child CoACD processes and native threads on shared hosts."""
    raw = os.environ.get("ARS_FIT_CONCURRENCY")
    if raw and raw.isdigit() and int(raw) > 0:
        return int(raw)
    return max(1, min(4, (available_cores() + 2) // 3))


def _warn_lock_fallback(lock_dir, exc):
    key = (str(lock_dir), getattr(exc, "errno", None))
    msg = (f"collision fit slot directory {lock_dir} is not writable/lockable ({exc}); "
           "falling back to local-only unlocked fitting")
    if key not in _WARNED_LOCK_DIRS:
        _WARNED_LOCK_DIRS.add(key)
        _LOG.warning("%s", msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _try_lock_fd(fd):
    """Try non-blocking exclusive lock on `fd`. Returns True if acquired, False if held by another process,
    or raises OSError on permanent lock errors (e.g. unsupported filesystem)."""
    if os.name == "nt":
        import msvcrt
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
            return False
        raise


def _unlock_fd(fd):
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _fit_lock_dir():
    from ars.base.records.artifacts import checked_root
    override = os.environ.get("ARS_FIT_LOCK_DIR")
    if override:
        return checked_root(override)
    primary, _ = convex_cache_dirs()
    return primary / ".fit-slots"


def _acquire_host_slot_once(lock_dir, limit):
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _warn_lock_fallback(lock_dir, exc)
        return -1  # unwritable/read-only path: fall back to local-only fitting
    occupied = 0
    last_perm_err = None
    for idx in range(max(1, int(limit))):
        path = lock_dir / f"slot-{idx}.lock"
        fd = None
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o666)
        except OSError as exc:
            last_perm_err = exc
            continue
        try:
            if _try_lock_fd(fd):
                return fd
            occupied += 1
        except OSError as exc:
            last_perm_err = exc
        try:
            os.close(fd)
        except OSError:
            pass
    if occupied == 0 and last_perm_err is not None:
        _warn_lock_fallback(lock_dir, last_perm_err)
        return -1
    return None


@contextmanager
def host_fit_slot(limit=None, *, poll_s=0.05):
    """Cross-session process-safe fit slot backed by OS advisory file locks (auto-released on crash)."""
    cap = fit_concurrency() if limit is None else max(1, int(limit))
    lock_dir = _fit_lock_dir()
    fd = None
    while fd is None:
        fd = _acquire_host_slot_once(lock_dir, cap)
        if fd is None:
            time.sleep(poll_s)
    try:
        yield
    finally:
        if fd is not None and fd >= 0:
            _unlock_fd(fd)


@asynccontextmanager
async def async_host_fit_slot(limit=None, *, poll_s=0.05):
    """Async cross-session fit slot coordinating concurrent ARS sessions on a shared host."""
    cap = fit_concurrency() if limit is None else max(1, int(limit))
    lock_dir = _fit_lock_dir()
    fd = None
    while fd is None:
        fd = _acquire_host_slot_once(lock_dir, cap)
        if fd is None:
            await asyncio.sleep(poll_s)
    try:
        yield
    finally:
        if fd is not None and fd >= 0:
            _unlock_fd(fd)


def convex_cache_dirs():
    """(primary_dir, [read_dirs]): ARS_ASSET_CACHE_ROOT (shared across runs) or ARS_CACHE_ROOT or artifact_home/cache;
    optional ARS_SHARED_ASSET_CACHE_ROOT (os.pathsep-separated) adds read-through shared caches."""
    from ars.base.records.artifacts import artifact_home, checked_root
    primary_root = os.environ.get("ARS_ASSET_CACHE_ROOT") or (
        os.environ["ARS_CACHE_ROOT"] if "ARS_CACHE_ROOT" in os.environ else artifact_home()["path"] / "cache")
    primary = checked_root(primary_root) / "assets" / "convex"
    reads = [primary]
    shared = os.environ.get("ARS_SHARED_ASSET_CACHE_ROOT")
    if shared:
        for entry in shared.split(os.pathsep):
            entry = entry.strip()
            if not entry:
                continue
            sdir = checked_root(entry) / "assets" / "convex"
            if sdir not in reads:
                reads.append(sdir)
    return primary, reads


def cache_identity_base(coacd, seed, budget, explicit_budget, *, strategies=None, time_cap=None, goal=None):
    from importlib.metadata import version
    import trimesh
    from ars.world.assets.collision import fidelity
    from ars.world.assets.collision.convex import CONVEX_TOLERANCE, DECIMATE_MAX_FACES, MERGE_SAMPLES, MERGE_TOLERANCE
    chosen_strategies = list(fidelity.STRATEGIES if strategies is None else strategies)
    cap_val = float(fidelity.TIME_CAP_S if time_cap is None else time_cap)
    return dict(
        schema=CACHE_SCHEMA, options=coacd, seed=int(seed), budget=int(budget), explicit_budget=bool(explicit_budget),
        strategies=chosen_strategies, time_cap=round(cap_val, 6),
        goal_override=(None if goal is None else round(float(goal), 9)),
        convex_tolerance=CONVEX_TOLERANCE, decimate_max_faces=DECIMATE_MAX_FACES,
        ladder="none above max_pieces parts", watertight=WATERTIGHT,
        hulls_time=fidelity.HULLS_TIME_FRACTION,
        merge=[MERGE_TOLERANCE, MERGE_SAMPLES], coacd=version("coacd"), trimesh=trimesh.__version__,
        fidelity=[fidelity.SCHEMA, fidelity.TARGET_MIN_M, fidelity.TARGET_DIAGONAL_FRACTION, fidelity.TIME_CAP_S,
                  fidelity.LADDER_ROOM, fidelity.SAGITTA, fidelity.MAX_SAMPLES, fidelity.REFERENCE_DIVISOR,
                  fidelity.MIN_PIECE_VOLUME_M3, fidelity.OPENING_SEAL_THRESHOLD,
                  fidelity.SMALL_PROP_DIAG_M, fidelity.MEDIUM_PROP_DIAG_M],
    )


def fit_identity_hash(identity_base):
    return hashlib.sha256(json.dumps(identity_base, sort_keys=True).encode()).hexdigest()


def _fit_record_id(canon_key, identity_hash, diag, eff_budget, target_m, *, norm_pieces=None, info=None, record=None):
    """Content-addressed fit record ID covering lookup parameters and returned fit content so distinct fits
    (e.g. concurrent writers or deadline-limited variations) never collide or overwrite each other."""
    payload = dict(canon_key=canon_key, identity_hash=identity_hash, diag=round(float(diag), 8),
                   eff_budget=int(eff_budget), target_m=round(float(target_m), 8))
    if norm_pieces is not None:
        payload["pieces"] = norm_pieces
    if info is not None:
        payload["info"] = info
    if record is not None:
        payload["fidelity"] = record
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]


def canonical_geometry_key(welded, identity_base):
    """Translation-, uniform-scale-, and vertex-order-invariant content digest of `welded`, plus (center, diag)."""
    import numpy as np
    verts = np.asarray(welded.vertices, dtype=np.float64)
    faces = np.asarray(welded.faces, dtype=np.int64)
    lo, hi = welded.bounds
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    scale = diag if diag > 1e-9 else 1.0
    q_verts = np.rint(((verts - center) / scale) * 1e4).astype(np.int64)
    v_order = np.lexsort((q_verts[:, 2], q_verts[:, 1], q_verts[:, 0]))
    inv = np.empty(len(v_order), dtype=np.int64)
    inv[v_order] = np.arange(len(v_order), dtype=np.int64)
    q_sorted = q_verts[v_order]
    f_mapped = inv[faces]
    mins = np.argmin(f_mapped, axis=1)
    f_rot = np.where(mins[:, None] == 0, f_mapped,
                     np.where(mins[:, None] == 1, f_mapped[:, [1, 2, 0]], f_mapped[:, [2, 0, 1]]))
    f_order = np.lexsort((f_rot[:, 2], f_rot[:, 1], f_rot[:, 0]))
    f_sorted = f_rot[f_order]
    h = hashlib.sha256(json.dumps({**identity_base, "vertices": len(verts), "faces": len(faces)}, sort_keys=True).encode())
    h.update(q_sorted.tobytes())
    h.update(f_sorted.tobytes())
    return h.hexdigest(), center, diag


def _validate_fit_record(data, *, canon_key, identity_hash, expected_diag=None, expected_budget=None,
                         expected_target=None, expected_fit_id=None):
    if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA:
        return False
    if data.get("canon_key") != canon_key or data.get("identity_hash") != identity_hash:
        return False
    if expected_fit_id is not None and data.get("fit_id") != expected_fit_id:
        return False
    pieces = data.get("pieces")
    info = data.get("info")
    rec = data.get("fidelity")
    if not isinstance(pieces, list) or not pieces or not isinstance(info, dict) or not isinstance(rec, dict):
        return False
    try:
        c_diag = float(data["diag"])
        c_budget = int(data["eff_budget"])
        c_target = float(data["target_m"])
        rec_budget = int(rec.get("budget", c_budget))
        rec_target = float(rec.get("target_m", c_target))
    except (KeyError, TypeError, ValueError):
        return False
    if c_diag <= 0 or c_budget < 1 or c_target <= 0:
        return False
    if len(pieces) > c_budget or rec_budget != c_budget or abs(rec_target - c_target) > 1e-9:
        return False
    if expected_diag is not None and abs(c_diag - float(expected_diag)) > 1e-5 * max(float(expected_diag), 1e-9):
        return False
    if expected_budget is not None and c_budget != int(expected_budget):
        return False
    if expected_target is not None and abs(c_target - float(expected_target)) > 1e-6 * max(float(expected_target), 1e-9):
        return False
    recomputed = _fit_record_id(canon_key, identity_hash, c_diag, c_budget, c_target,
                                norm_pieces=pieces, info=info, record=rec)
    if data.get("fit_id") != recomputed:
        return False
    return True


def _reconstruct_pieces(raw_pieces, center, diag):
    import numpy as np
    import trimesh
    s = float(diag) if float(diag) > 1e-9 else 1.0
    c = np.asarray(center, dtype=np.float64)
    return [trimesh.Trimesh(vertices=np.asarray(p["vertices"], dtype=np.float64) * s + c,
                            faces=p["faces"], process=False) for p in raw_pieces]


def _publish_immutable_json(target, payload):
    """Atomically publish `payload` to `target` without ever replacing an existing file."""
    from ars.base.records.artifacts import atomic_json
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        atomic_json(tmp, payload, compact=True)
        try:
            os.link(tmp, target)
            return
        except FileExistsError:
            return
        except OSError:
            pass
        # Fallback for filesystems without hardlink support: atomic exclusive creation.
        raw = tmp.read_bytes()
        try:
            fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            return
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def convex_cache_store(canon_key, center, diag, pieces, info, record, *, identity_base=None, identity_hash=None):
    """Store a content-addressed immutable canonical normalized fit under `by-canon/<canon_key>/<fit_id>.json`.
    Publishes atomically without replacing existing records. Returns `fit_id`."""
    import numpy as np
    ih = identity_hash if identity_hash is not None else (fit_identity_hash(identity_base) if identity_base is not None else "")
    eff_budget = int(record.get("budget") or len(pieces) or 1)
    target_m = float(record.get("target_m") or 0.002)
    s = float(diag) if float(diag) > 1e-9 else 1.0
    norm_pieces = [dict(vertices=((np.asarray(p.vertices, dtype=np.float64) - center) / s).tolist(),
                        faces=p.faces.tolist()) for p in pieces]
    fit_id = _fit_record_id(canon_key, ih, diag, eff_budget, target_m,
                            norm_pieces=norm_pieces, info=info, record=record)
    primary, _ = convex_cache_dirs()
    cached = primary / "by-canon" / canon_key / f"{fit_id}.json"
    if cached.is_file():
        return fit_id  # immutable: never overwrite an existing fit record
    payload = dict(schema=CACHE_SCHEMA, fit_id=fit_id, canon_key=canon_key, identity_hash=ih,
                   diag=float(diag), target_m=target_m, eff_budget=eff_budget,
                   info=info, fidelity=record, pieces=norm_pieces)
    if identity_base is not None:
        payload["identity"] = identity_base
    try:
        _publish_immutable_json(cached, payload)
    except OSError:
        pass
    return fit_id


def convex_cache_lookup(welded, coacd, seed=0, budget=MAX_COLLIDERS, explicit_budget=False, *,
                        strategies=None, time_cap=None, goal=None):
    """Look up a validated canonical collision fit for `welded` across primary and shared read-through caches.
    Validates identity/refit settings, scale/target, and effective budget; scaled reuse creates a separate
    immutable record so the original scale's record is never overwritten.
    Returns `(pieces, info_dict, canon_key, fit_id, center, diag)` on hit, or `(None, None, canon_key, None, center, diag)`."""
    from ars.world.assets.collision import fidelity
    identity_base = cache_identity_base(coacd, seed, budget, explicit_budget,
                                         strategies=strategies, time_cap=time_cap, goal=goal)
    ih = fit_identity_hash(identity_base)
    canon_key, center, diag = canonical_geometry_key(welded, identity_base)
    new_goal = float(goal) if goal is not None else fidelity.target(welded)
    _, read_dirs = convex_cache_dirs()

    exact_candidates = []
    scaled_candidates = []
    for cdir in read_dirs:
        slot_dir = cdir / "by-canon" / canon_key
        if not slot_dir.is_dir():
            continue
        for cached in sorted(slot_dir.glob("*.json")):
            try:
                data = json.loads(cached.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not _validate_fit_record(data, canon_key=canon_key, identity_hash=ih):
                continue
            c_diag = float(data["diag"])
            if abs(diag - c_diag) <= 1e-4 * max(c_diag, 1e-9):
                exact_candidates.append(data)
            else:
                scaled_candidates.append(data)

    matching_exact = []
    for data in exact_candidates:
        c_budget = int(data["eff_budget"])
        c_target = float(data["target_m"])
        if abs(new_goal - c_target) > 1e-6 * max(new_goal, 1e-9):
            continue
        if explicit_budget and c_budget != int(budget):
            continue
        if c_budget > int(budget) or len(data["pieces"]) > c_budget:
            continue
        matching_exact.append(data)
    if matching_exact:
        def _rank_exact(d):
            rec = d["fidelity"]
            sealed = bool((rec.get("openings") or {}).get("sealed", False))
            dev = float(rec.get("deviation_m", float("inf")))
            ok = dev <= new_goal and not sealed
            return (1 if sealed else 0, 0 if ok else 1, len(d["pieces"]) if ok else dev, dev, d["fit_id"])
        data = min(matching_exact, key=_rank_exact)
        pieces = _reconstruct_pieces(data["pieces"], center, diag)
        info_out = {**data["info"], "fidelity": {**data["fidelity"], "cache_hit": True}, "cache_hit": True}
        return pieces, info_out, canon_key, data["fit_id"], center, diag

    if scaled_candidates:
        eff_budget = fidelity.effective_budget(welded, budget, explicit_budget)
        for data in scaled_candidates:
            c_diag = float(data["diag"])
            rec = data["fidelity"]
            if len(data["pieces"]) > eff_budget:
                continue
            if (rec.get("openings") or {}).get("sealed", False):
                continue
            dev_m = rec.get("deviation_m")
            if dev_m is None:
                continue
            ratio = diag / max(c_diag, 1e-9)
            scaled_dev = float(dev_m) * ratio
            if scaled_dev > new_goal:
                continue
            fit_dev = float(rec.get("fit_deviation_m", dev_m)) * ratio
            mean_m = float(rec.get("mean_m", 0.0)) * ratio
            adj_rec = {
                **rec,
                "target_m": new_goal,
                "deviation_m": scaled_dev,
                "fit_deviation_m": fit_dev,
                "mean_m": mean_m,
                "budget": eff_budget,
                "within_target": True,
                "scaled_from_diag": c_diag,
            }
            pieces = _reconstruct_pieces(data["pieces"], center, diag)
            new_fit_id = convex_cache_store(canon_key, center, diag, pieces, data["info"], adj_rec,
                                            identity_base=identity_base, identity_hash=ih)
            info_out = {**data["info"], "fidelity": {**adj_rec, "cache_hit": True}, "cache_hit": True}
            return pieces, info_out, canon_key, new_fit_id, center, diag

    return None, None, canon_key, None, center, diag


def file_cache_key(mesh_paths, scale, identity_base):
    """Digest of raw mesh file bytes + scale + fit options (skips trimesh.load on Level-1 hit)."""
    fh = hashlib.sha256(json.dumps({**identity_base, "scale": float(scale)}, sort_keys=True).encode())
    for path in mesh_paths:
        fh.update(digest(path).encode("ascii"))
    return fh.hexdigest()


def file_cache_lookup(file_ref_key, *, identity_base=None, scale=None):
    """Return validated cached `(pieces, info)` from the Level-1 pinned file-digest index, or `(None, None)`."""
    expected_ih = fit_identity_hash(identity_base) if identity_base is not None else None
    _, read_dirs = convex_cache_dirs()
    for cdir in read_dirs:
        ref_path = cdir / "by-file" / (file_ref_key + ".json")
        if not ref_path.is_file():
            continue
        try:
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            if not isinstance(ref, dict) or ref.get("schema") != CACHE_SCHEMA:
                continue
            canon_key = ref["canon_key"]
            fit_id = ref["fit_id"]
            ref_ih = ref["identity_hash"]
            ref_scale = float(ref["scale"])
            ref_diag = float(ref["diag"])
            ref_budget = int(ref["eff_budget"])
            ref_target = float(ref["target_m"])
            if expected_ih is not None and ref_ih != expected_ih:
                continue
            if scale is not None and abs(ref_scale - float(scale)) > 1e-9:
                continue
            # Resolve immutable fit record in same cache dir first, then any read-through dir.
            data = None
            for search_dir in [cdir, *(d for d in read_dirs if d != cdir)]:
                cached = search_dir / "by-canon" / canon_key / f"{fit_id}.json"
                if cached.is_file():
                    cand = json.loads(cached.read_text(encoding="utf-8"))
                    if _validate_fit_record(cand, canon_key=canon_key, identity_hash=ref_ih,
                                            expected_diag=ref_diag, expected_budget=ref_budget,
                                            expected_target=ref_target, expected_fit_id=fit_id):
                        data = cand
                        break
            if data is None:
                continue
            pieces = _reconstruct_pieces(data["pieces"], ref["center"], ref_diag)
            return pieces, {**data["info"], "fidelity": {**data["fidelity"], "cache_hit": True}, "cache_hit": True}
        except Exception:
            continue
    return None, None


def file_cache_store(file_ref_key, canon_key, fit_id, center, diag, *, scale=1.0, identity_hash="",
                     target_m=0.002, eff_budget=MAX_COLLIDERS):
    """Record a Level-1 file-digest pointer pinned to an immutable `(canon_key, fit_id)` record."""
    primary_dir, _ = convex_cache_dirs()
    try:
        ref_path = primary_dir / "by-file" / (file_ref_key + ".json")
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        from ars.base.records.artifacts import atomic_json
        atomic_json(ref_path, dict(schema=CACHE_SCHEMA, canon_key=canon_key, fit_id=fit_id,
                                   center=list(center) if not hasattr(center, "tolist") else center.tolist(),
                                   diag=float(diag), scale=float(scale), identity_hash=identity_hash,
                                   target_m=float(target_m), eff_budget=int(eff_budget)), compact=True)
    except OSError:
        pass

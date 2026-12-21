"""Collision refresh of processed library records: re-fit each record's collision with the fidelity loop
(ars.world.assets.collision.fidelity) into a new library version, in resumable rounds.

The source catalogue and its packs stay untouched. Every record gets ``<out>/records/<source>/<conversion>/`` with
``asset/`` (visual meshes and textures hard-linked from the source pack, model.xml and collision OBJs copied),
``evidence/``, ``packs/`` and ``refit.json`` (internal: per-body deviation before and after, strategy, attempts, time).
A body keeps its stored pieces when they already reach the fidelity target or the new fit is not closer; each body
keeps its mass (densities rescaled to the new piece volumes). Articulated records get process.py's rest-contact trim
and validation; a record that fails them keeps its stored collision. ``<out>/index.json`` is the catalogue index with
``outputs.mjcf``, ``worst_col02_mm`` and the status (COL-02 against process.col02_limit, the qualification rule)
updated; switching the live catalogue to it is a separate decision.

Round 1 runs the default fit; round 2 retries round-1 failures by reason (timeout: 3x the time cap; any other error:
refinement strategies only); still failing = ``rejected`` with its reason (the record keeps its stored collision).
Every round ends with a table (improved / unchanged / qualified / deviation / rejected by reason, time).

Run: taskset -c 16-23 python -I -B tools/asset_library/run.py refit --catalogue DIR --out DIR --workers 8
"""
import argparse
from collections import Counter
import functools
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import xml.etree.ElementTree as ET

from harvest import atomic

DEFAULT_TIME_CAP = 60.  # fit seconds per record, shared by its bodies
MIN_BODY_CAP = 8.
HARD_TIMEOUT = 4.  # x the time cap: a worker past it is killed (reason REFIT-TIMEOUT)
# CoACD finer/finest cost minutes single-threaded on a mug (157 s) without beating the refinements: left out here.
FIRST = ('shell grid', 'spatial refinement', 'coacd')
REFINE_ONLY = ('shell grid', 'spatial refinement')


def save(path, value):
    atomic(path, json.dumps(value, indent=1) + '\n')


def conversion_dir(row):
    return Path(row['outputs']['mjcf']).parent.parent


def stage(src, dst, entry):
    """dst: a copy of the conversion's pack files; visual meshes and textures hard-linked, model.xml, collision OBJs,
    evidence/ and packs/ copied (they are rewritten here; a written hard link would change the source)."""
    xml = ET.parse(entry)
    collision = {m.get('file') for m in xml.findall('./asset/mesh')
                 if any(g.get('mesh') == m.get('name') and g.get('group') == '3' for g in xml.iter('geom'))}
    for path in sorted((src / 'asset').rglob('*')):
        target = dst / 'asset' / path.relative_to(src / 'asset')
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        relative = path.relative_to(src / 'asset').as_posix()
        if path.suffix.lower() == '.xml' or relative in collision:
            shutil.copy2(path, target)
        else:
            try:
                os.link(path, target)
            except OSError:  # another file system (a scratch pilot): a copy
                shutil.copy2(path, target)
    for sub in ('evidence', 'packs'):
        if (src / sub).is_dir():
            shutil.copytree(src / sub, dst / sub)


def body_surfaces(model, data):
    """{body name: (visual mesh in body frame, [collision geom ids], [visual geom ids])} for bodies with both."""
    import numpy as np
    import trimesh
    from ars.world.assets.mjcf.surface import geom_world_mesh, is_collision, is_visual
    out = {}
    for b in range(1, model.nbody):
        geoms = np.flatnonzero(model.geom_bodyid == b)
        visual = [g for g in geoms if is_visual(model, g) and not is_collision(model, g)]
        collision = [g for g in geoms if is_collision(model, g)]
        if not visual or not collision:
            continue
        rotation, origin = data.xmat[b].reshape(3, 3), data.xpos[b]
        parts = []
        for g in visual:
            world = geom_world_mesh(model, data, g)
            if world is not None:
                parts.append(trimesh.Trimesh((world[0] - origin) @ rotation, world[1], process=False))
        if parts:
            out[model.body(b).name] = (trimesh.util.concatenate(parts), collision, visual)
    return out


def geom_hull(model, data, g):
    import trimesh
    from ars.world.assets.mjcf.surface import geom_world_mesh
    b = model.geom_bodyid[g]
    world = geom_world_mesh(model, data, g)
    return trimesh.Trimesh((world[0] - data.xpos[b]) @ data.xmat[b].reshape(3, 3), world[1], process=False).convex_hull


def refit_record(row, dst, time_cap, strategies):
    """Re-fit one record into dst; returns the record's refit result (also dst/refit.json)."""
    import mujoco
    import numpy as np
    import process
    from ars.world.assets.collision import fidelity
    from ars.world.assets.limits import MAX_COLLIDERS
    from ars.world.assets.mjcf.surface import is_collision
    from ars.world.assets.build.pack import COACD, _coacd, write_sidecar
    began = time.monotonic()
    src = conversion_dir(row)
    entry = dst / 'asset' / 'model.xml'
    stage(src, dst, src / 'asset' / 'model.xml')
    model = mujoco.MjModel.from_xml_path(str(entry))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    masses = {model.body(b).name: float(model.body_mass[b]) for b in range(1, model.nbody)}
    surfaces = body_surfaces(model, data)
    whole = np.vstack([geom_hull(model, data, g).bounds for b in surfaces.values() for g in b[1]] +
                      [s.bounds for s, _, _ in surfaces.values()])
    goal = max(fidelity.TARGET_MIN_M, fidelity.TARGET_DIAGONAL_FRACTION * float(np.linalg.norm(np.ptp(whole, axis=0))))
    limit = process.col02_limit(whole)
    before, bodies = {}, {}
    timing = dict(stage=round(time.monotonic() - began, 2))
    for name, (visual, collision, _) in surfaces.items():
        before[name] = fidelity.deviation(visual, [geom_hull(model, data, g) for g in collision])['max_m']
    failing = [n for n in surfaces if before[n] > goal]
    colliders = sum(1 for g in range(model.ngeom) if is_collision(model, g))
    free = MAX_COLLIDERS - colliders + sum(len(surfaces[n][1]) for n in failing)
    area = {n: surfaces[n][0].area for n in failing}
    xml = ET.parse(entry).getroot()
    changed = {}
    timing['before'] = round(time.monotonic() - began - timing['stage'], 2)
    fits_began = time.monotonic()
    for index, name in enumerate(sorted(failing, key=lambda n: -before[n])):
        # The record's fit time is shared: each body gets an equal part of what is left (at least MIN_BODY_CAP).
        share = max(MIN_BODY_CAP, (time_cap - (time.monotonic() - fits_began)) / (len(failing) - index))
        budget = max(len(surfaces[name][1]), int(free * area[name] / max(sum(area.values()), 1e-12)), 1)
        budget = min(budget, MAX_COLLIDERS)
        import trimesh
        from ars.world.assets.collision import convex as _convex
        from ars.world.assets.mjcf import surface as mj_surface
        from ars.world.assets.build import pack as _pack
        visual = _convex.weld(surfaces[name][0])
        stored_meshes = []
        b_id = model.body(name).id
        b_rot, b_pos = data.xmat[b_id].reshape(3, 3), data.xpos[b_id]
        for g in surfaces[name][1]:
            gv, gf = mj_surface.geom_world_mesh(model, data, g)
            stored_meshes.append(trimesh.Trimesh((gv - b_pos) @ b_rot, gf, process=False).convex_hull)
        try:
            pieces, record = fidelity.fit(visual, functools.partial(_coacd, visual, seed=0), dict(COACD), budget, goal=goal,
                                          time_cap=share, strategies=strategies, baseline_pieces=stored_meshes or None)
        except ValueError as exc:
            bodies[name] = dict(before_m=before[name], kept='stored', error=str(exc)[:300])
            continue
        bodies[name] = dict(before_m=before[name], after_m=record['deviation_m'], budget=budget, fit=record)
        if not record.get('kept_previous') and record['deviation_m'] < before[name]:
            changed[name] = pieces
            fit_info = {"mode": "fitted", "strategy": record["strategy"], **COACD, "seed": 0}
            refit_id = _pack.cache_identity_base(dict(COACD), 0, budget, True,
                                                  strategies=strategies, time_cap=share, goal=goal)
            canon_key, center, diag = _pack.canonical_geometry_key(visual, refit_id)
            _pack.convex_cache_store(canon_key, center, diag, pieces, fit_info, record, identity_base=refit_id)
            # Also backfill the default pack._collision cache slot only when this fit fully satisfies default criteria.
            default_goal = fidelity.target(visual)
            default_budget = fidelity.effective_budget(visual, MAX_COLLIDERS, False)
            if (record.get('within_target') and record['deviation_m'] <= default_goal
                    and not (record.get('openings') or {}).get('sealed', False)
                    and len(pieces) <= default_budget):
                def_id = _pack.cache_identity_base(dict(COACD), 0, MAX_COLLIDERS, False)
                def_key, def_center, def_diag = _pack.canonical_geometry_key(visual, def_id)
                def_rec = {**record, 'target_m': default_goal, 'budget': default_budget}
                _pack.convex_cache_store(def_key, def_center, def_diag, pieces, fit_info, def_rec, identity_base=def_id)
        else:
            bodies[name]['kept'] = 'stored'
    repairs = []
    timing['fits'] = round(time.monotonic() - fits_began, 2)
    written = time.monotonic()
    if changed:
        for name, pieces in changed.items():
            body = xml.find(f".//body[@name='{name}']")
            density = next((g.get('density') for g in body.findall('geom') if g.get('group') == '3'), '600')
            process.replace_pieces(xml, entry, body, pieces, density)
        # Each body keeps its mass: the collision geoms' density follows the new piece volume.
        model = mujoco.MjModel.from_xml_path(str(entry))
        for name in changed:
            b = model.body(name).id
            scale = masses[name] / float(model.body_mass[b]) if model.body_mass[b] > 0 else 1.
            for geom in xml.find(f".//body[@name='{name}']").findall('geom'):
                if geom.get('group') == '3':
                    geom.set('density', format(float(geom.get('density')) * scale, '.9g'))
        ET.ElementTree(xml).write(entry, encoding='utf-8')
        mujoco.mj_clearCache(mujoco.mj_getCache())
        if any(j.get('type') != 'free' for j in xml.iter('joint')) or len(xml.findall('.//body')) > 1:
            process.trim_rest_contacts(entry, repairs)
        process.validate(entry)
        (dst / 'evidence' / 'asset.json').unlink(missing_ok=True)
        write_sidecar(dst, 'asset', 'asset/model.xml', 'Offline asset library conversion; collision re-fitted (refit.py)')
    timing['write'] = round(time.monotonic() - written, 2)
    measured = time.monotonic()
    coverage = process.measure_coverage(entry, limit)
    timing['coverage'] = round(time.monotonic() - measured, 2)
    worst = max((m['deviation_m'] for m in coverage.values() if m['deviation_m'] is not None), default=None)
    result = dict(asset_id=row['asset_id'], goal_m=goal, col02_limit_m=limit, bodies=bodies, changed=sorted(changed),
                  contact_repairs=repairs, coverage=coverage, worst_col02_mm=None if worst is None else worst * 1000,
                  col02_passed=all(m['passed'] for m in coverage.values()),
                  worst_before_mm=max(before.values(), default=0.) * 1000, timing=timing, seconds=round(time.monotonic() - began, 2))
    save(dst / 'refit.json', result)
    return result


def _worker(row, dst, time_cap, strategies, out):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    try:
        result = refit_record(row, dst, time_cap, strategies)
        save(out, dict(ok=True, result=result))
    except Exception as exc:
        save(out, dict(ok=False, error=f'{type(exc).__name__}: {exc}'[:500], trace=traceback.format_exc()[-2000:]))


def reason(message):
    lowered = message.lower()
    for phrase, code in (('rest penetration', 'REST-PENETRATION'), ('timeout', 'REFIT-TIMEOUT'),
                         ('no collision strategy', 'NO-STRATEGY'), ('qhull', 'QHULL'), ('memory', 'MEMORY'),
                         ('xml', 'MJCF-LOAD'), ('no such file', 'MISSING-FILE')):
        if phrase in lowered:
            return code
    return 'REFIT-ERROR'


def run_round(rows, state, path, args, number):
    """Dispatch the rows of this round over `args.workers` processes (each killed past its hard timeout)."""
    ctx = multiprocessing.get_context('fork')
    pending = list(rows)
    running = {}
    began = time.monotonic()
    cap = args.time_cap * (3 if number == 2 else 1)
    done_count, last_save = 0, 0.
    while pending or running:
        while pending and len(running) < args.workers:
            row = pending.pop(0)
            entry = state['records'][row['asset_id']]
            strategies = FIRST if number == 1 or entry.get('reason') == 'REFIT-TIMEOUT' else REFINE_ONLY
            dst = args.out / 'records' / row['source'] / row['asset_id'].replace('/', '_')
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            result = args.out / 'results' / f"{dst.name}.json"
            result.unlink(missing_ok=True)
            proc = ctx.Process(target=_worker, args=(row, dst, cap, strategies, result))
            proc.start()
            running[proc] = (row, dst, result, time.monotonic())
        time.sleep(.2)
        for proc in list(running):
            row, dst, result, start = running[proc]
            overdue = time.monotonic() - start > cap * HARD_TIMEOUT + 120
            if proc.is_alive() and not overdue:
                continue
            if proc.is_alive():
                proc.kill()
            proc.join()
            del running[proc]
            entry = state['records'][row['asset_id']]
            if 'outcome' in entry:
                entry.setdefault('history', []).append({k: v for k, v in entry.items() if k != 'history'})
            entry.update(round=number, seconds=round(time.monotonic() - start, 2), dir=str(dst))
            data = json.loads(result.read_text()) if result.is_file() else None
            if data and data['ok']:
                r = data['result']
                entry.update(outcome='refit', reason=None, changed=bool(r['changed']), worst_before_mm=r['worst_before_mm'],
                             worst_col02_mm=r['worst_col02_mm'], col02_passed=r['col02_passed'],
                             within_goal=all((b.get('after_m', b['before_m']) if 'kept' not in b else b['before_m']) <= r['goal_m']
                                             for b in r['bodies'].values()))
            else:
                message = data['error'] if data else ('timeout' if overdue else f'worker exit {proc.exitcode}')
                entry.update(outcome='failed', reason=reason(message), error=message)
            done_count += 1
        if time.monotonic() - last_save > 30 or not (pending or running):
            state.setdefault('round_seconds', {})[str(number)] = round(time.monotonic() - began)
            save(path, state)
            progress(args.out, number, len(rows), done_count, time.monotonic() - began)
            last_save = time.monotonic()


def progress(out, number, total, done, seconds):
    rate = done / seconds if seconds else 0
    save(out / 'progress.json', dict(round=number, done=done, total=total, seconds=round(seconds),
                                     per_hour=round(rate * 3600, 1), eta_hours=round((total - done) / rate / 3600, 2) if rate else None,
                                     updated=time.strftime('%Y-%m-%d %H:%M:%S %Z')))


def summarize(state, out, catalogue_rows):
    """Round table + the new index (outputs.mjcf, worst_col02_mm, status for refit records)."""
    rows = []
    by_id = state['records']
    index = []
    for row in catalogue_rows:
        entry = by_id.get(row['asset_id'])
        new = dict(row)
        if entry and entry.get('outcome') == 'refit':
            new['outputs'] = dict(row['outputs'], mjcf=str(Path(entry['dir']) / 'asset' / 'model.xml'))
            new['worst_col02_mm'] = entry['worst_col02_mm']
            others = [r for r in (row.get('reasons') or []) if r != 'COL-02']
            if entry['col02_passed'] and not others and row['status'] in ('qualified', 'deviation'):
                new.update(status='qualified', qualification='qualified', reasons=None)
            elif not entry['col02_passed'] and row['status'] == 'qualified':
                new.update(status='deviation', qualification='deviation', reasons=sorted({*others, 'COL-02'}))
            new['collision_refit'] = dict(dir=entry['dir'], changed=entry['changed'], within_goal=entry['within_goal'])
        elif entry and entry.get('outcome') in ('failed', 'rejected'):
            new['collision_refit'] = dict(rejected=entry.get('reason'))
        index.append(new)
    for number in (1, 2):
        done = [e for e in by_id.values() for x in [*e.get('history', []), e] if x.get('round') == number and 'outcome' in x]
        if not done:
            continue
        counts = Counter()
        for x in [x for e in by_id.values() for x in [*e.get('history', []), e] if x.get('round') == number and 'outcome' in x]:
            if x['outcome'] == 'refit':
                counts['improved' if x['changed'] else 'unchanged'] += 1
                counts['qualified (COL-02 limit)' if x['col02_passed'] else 'deviation'] += 1
                counts['within fidelity goal'] += bool(x.get('within_goal'))
            else:
                counts[f"failed: {x['reason']}"] += 1
        seconds = [x['seconds'] for e in by_id.values() for x in [*e.get('history', []), e] if x.get('round') == number and 'seconds' in x]
        rows.append(dict(round=number, records=len(done), counts=dict(counts), worker_seconds=round(sum(seconds)),
                         p50_s=sorted(seconds)[len(seconds) // 2] if seconds else None))
    rejected = Counter(e['reason'] for e in by_id.values() if e.get('outcome') in ('failed', 'rejected'))
    before = [e['worst_before_mm'] for e in by_id.values() if e.get('outcome') == 'refit']
    after = [e['worst_col02_mm'] for e in by_id.values() if e.get('outcome') == 'refit' and e['worst_col02_mm'] is not None]
    median = lambda v: sorted(v)[len(v) // 2] if v else None
    summary = dict(rounds=rows, rejected=dict(rejected), median_worst_before_mm=median(before), median_worst_after_mm=median(after),
                   round_seconds=state.get('round_seconds', {}), index=str(out / 'index.json'),
                   status_counts=dict(Counter(r['status'] for r in index)))
    save(out / 'summary.json', summary)
    save(out / 'index.json', index)
    lines = ['| round | records | ' + ' | '.join(sorted({k for r in rows for k in r['counts']})) + ' | worker s | p50 s |']
    keys = sorted({k for r in rows for k in r['counts']})
    lines.append('|' + '---|' * (len(keys) + 4))
    for r in rows:
        lines.append(f"| {r['round']} | {r['records']} | " + ' | '.join(str(r['counts'].get(k, 0)) for k in keys) +
                     f" | {r['worker_seconds']} | {r['p50_s']} |")
    print('\n'.join(lines), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--catalogue', type=Path, required=True, help='catalogue directory holding index.json')
    p.add_argument('--out', type=Path, required=True, help='new library version root (state, records, index)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--time-cap', type=float, default=DEFAULT_TIME_CAP, help='fit seconds per record, shared by its bodies')
    p.add_argument('--ids', type=Path, help='JSON list of asset ids (a pilot); default every usable record')
    p.add_argument('--rounds', type=int, choices=(1, 2), default=2)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'results').mkdir(exist_ok=True)
    catalogue_rows = json.loads((a.catalogue / 'index.json').read_text(encoding='utf-8-sig'))
    usable = [r for r in catalogue_rows if r.get('status') in ('qualified', 'deviation') and (r.get('outputs') or {}).get('mjcf')]
    if a.ids:
        wanted = set(json.loads(a.ids.read_text()))
        usable = [r for r in usable if r['asset_id'] in wanted]
    # Rigid records first (they import as GLB with their stored collision), then the articulated ones.
    usable.sort(key=lambda r: bool(r.get('articulated')))
    path = a.out / 'state.json'
    state = json.loads(path.read_text()) if path.is_file() else dict(schema='ars.asset-refit-state.v1', records={},
                                                                      catalogue=str(a.catalogue))
    for r in usable:
        state['records'].setdefault(r['asset_id'], {})
    save(path, state)
    first = [r for r in usable if 'outcome' not in state['records'][r['asset_id']]]
    run_round(first, state, path, a, 1)
    summarize(state, a.out, catalogue_rows)
    if a.rounds == 2:
        retry = [r for r in usable if state['records'][r['asset_id']].get('outcome') == 'failed'
                 and state['records'][r['asset_id']].get('round') == 1]
        run_round(retry, state, path, a, 2)
        for entry in state['records'].values():
            if entry.get('outcome') == 'failed' and entry.get('round') == 2:
                entry['outcome'] = 'rejected'
        save(path, state)
    summarize(state, a.out, catalogue_rows)


if __name__ == '__main__':
    main()

"""Verified physics step of a robot part: `part.json` `properties.verified_timestep_s`.

A part's MJCF `<option timestep>` is not a requirement. The step a part may run at is the coarsest candidate at which
its pack checklist passes, with every finer candidate passing too; `verify` measures it and keeps the evidence in `<pack>/timestep_checks.json`.

The checklist is the part's own one, with unchanged thresholds:
- a support with a base: the flat-ground drive rows (`verification.drive_rows`), as in a composition's verification;
  one walking on a locomotion policy (`controllers.locomotion`): stand, walk and turn on the policy (`locomotion`);
- any other part, on a fixed mount with the composition's solver options: `actuation`, each actuator to both ends of
  its range and back, judged by the playtest health and rest bounds; and, unless it is an end effector without an
  arm (no TCP of its own to drive), the `sweep` and `hold` playtests and `grasp` when the pack declares grasp objects
  (`playtest.json` or `grasp_fixture.json`).

A step passes when every check that passes at the finest candidate passes there too; a check that already fails at
the finest candidate is reported, never counted for or against a step, and a part with no check passing at the
finest candidate has no verified step. Each check runs the part as every composition runs it (`as_composed`): with
its declared `controller.gravity_compensation`. The verified step is the coarsest candidate that passes with every finer one;
a candidate coarser than a failing one that passes again is recorded (`non_monotonic`) and not used. A composed robot is verified again, as a whole, at its step.
"""
import json
import math
from pathlib import Path
from ars.world.robots.library.catalog import pack_source_root

from ars.world.robots.adapters.verified import PROPERTY

EVIDENCE = 'timestep_checks.json'
SCHEMA = 'ars.robot-timestep-checks.v1'
CANDIDATE_SUBSTEPS = (20, 10, 8, 6, 4, 2)  # even counts per control period; at 100 Hz 0.5, 1, 1.25, 1.67, 2.5, 5 ms


def candidates(control_hz=100.):
    """The candidate steps, finest first: the control period split into each even substep count."""
    return [1. / (control_hz * n) for n in CANDIDATE_SUBSTEPS]


def _clean(value):
    """JSON-safe rows: numpy scalars and arrays as Python numbers, a non-finite value as None."""
    import numpy as np
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _manifest(pack):
    pack = Path(pack).resolve()
    return pack / 'manifest.json' if pack.is_dir() else pack


def _grasp_config(pack):
    from ars.base.contracts.robots.playtest_config import read_config
    if (pack / 'playtest.json').is_file():
        return read_config(pack / 'playtest.json')
    if (pack / 'grasp_fixture.json').is_file():
        return json.loads((pack / 'grasp_fixture.json').read_bytes())
    return {}


def _support_rows(pack, part, timestep, source_root, cache, control_hz):
    from ars.base.contracts.robots.parts import value
    from ars.world.robots.parts.compose import prepare_pack
    from ars.world.robots.parts.verification import drive_rows
    kind = part['base']['kind']
    prepared = prepare_pack(pack, source_root=source_root, cache_root=cache, reference_assets=True,
                            base_mode='dynamic_planar' if kind == 'fixed' else None)
    support = {'class': value(part.get('tags', {}).get('ars:class')), 'properties': part['properties']}
    return drive_rows(prepared, support, control_hz, timestep=timestep)


def _compact(scenario, metrics):
    from ars.base.contracts.robots.acceptance import health_failures
    row = dict(check=scenario, passed=bool(metrics.get('passed')))
    failed = list(metrics.get('failed') or [])
    if {'finite', 'fault', 'overflow', 'penetration_m', 'self_collision'} <= metrics.keys():
        failed += health_failures(metrics)
    for key in ('home', 'stretched'):
        if key in metrics:
            row[key] = {k: metrics[key][k] for k in ('displacement_m', 'rotation_deg')}
    if 'objects' in metrics:
        row['objects'] = [dict(passed=o.get('passed'), failed=o.get('failed')) for o in metrics['objects']]
        failed += [f for o in metrics['objects'] for f in (o.get('failed') or [])]
    if metrics.get('pose_search', {}).get('status'):
        failed.append(metrics['pose_search']['status'])
    if not row['passed'] and not failed:
        failed.append(f'{scenario} did not pass')
    row['failed'] = failed
    return row


def checklist_kind(pack):
    from ars.base.contracts.robots.parts import END_EFFECTOR_ROLES
    path = _manifest(pack).parent / 'part.json'
    part = json.loads(path.read_bytes()) if path.is_file() else {'roles': []}
    if 'support' in part['roles'] and part.get('base'):
        return 'locomotion' if 'locomotion' in part.get('controllers', {}) else 'drive'
    if END_EFFECTOR_ROLES.intersection(part['roles']) and 'arm' not in part['roles']:
        return 'actuation'
    return 'playtest'


def as_composed(pack, folder, *, source_root, cache):
    """(manifest, model source root) of the pack as every composition runs it. A part declaring
    `controller.gravity_compensation` gets its jointed links gravity compensated there (`compose.gravity_overrides`);
    for it, the pack's own files are copied under `folder` with those overrides (source references rebased), and its
    model is still read from the pack. Any other pack runs as it is."""
    import os
    import shutil
    from ars.base.records.artifacts import atomic_json
    from ars.world.robots.parts.compose import add_overrides, gravity_overrides, prepare_pack
    manifest = _manifest(pack)
    pack = manifest.parent
    root = pack_source_root(manifest, menagerie=source_root)
    part = json.loads((pack / 'part.json').read_bytes()) if (pack / 'part.json').is_file() else {}
    overrides = gravity_overrides(part, prepare_pack(manifest, source_root=source_root, cache_root=cache,
                                                     reference_assets=True).ir)
    if not overrides:
        return manifest, root
    copy = Path(folder)
    copy.mkdir(parents=True, exist_ok=True)
    for path in pack.iterdir():
        if path.is_file():
            shutil.copyfile(path, copy / path.name)
    if (copy / 'provenance.json').is_file():
        provenance = json.loads((copy / 'provenance.json').read_bytes())
        for row in provenance.get('references', []):
            row['path'] = Path(os.path.relpath((pack / row['path']).resolve(), copy.resolve())).as_posix()
        atomic_json(copy / 'provenance.json', provenance)
    add_overrides(copy, overrides)
    return copy / 'manifest.json', root


def checklist(pack, timestep, *, source_root, cache, control_hz=100., out=None, runners):
    """The part's checklist rows at one physics step. runners: (actuation, playtest, locomotion) row functions
    (ars.app.evaluation.robots.timestep), each (pack, timestep, source_root, cache, control_hz, out) -> rows."""
    import tempfile
    pack = _manifest(pack).parent
    kind = checklist_kind(pack)
    Path(cache).mkdir(parents=True, exist_ok=True)
    try:
        if kind == 'drive':
            return _clean(_support_rows(pack, json.loads((pack / 'part.json').read_bytes()), timestep, source_root,
                                        cache, control_hz))
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            folder = Path(out if out is not None else tmp)
            if kind == 'locomotion':
                return _clean(runners[2](pack, timestep, source_root, cache, control_hz, folder))
            try:
                rows = runners[0](pack, timestep, source_root, cache, control_hz, folder / 'actuation')
            except Exception as error:  # a crash at a step is that step's failed row, with its reason
                rows = [dict(check='actuation', passed=False, failed=[f'{type(error).__name__}: {error}'])]
            if kind == 'playtest':
                rows += runners[1](pack, timestep, source_root, cache, control_hz, folder)
            return _clean(rows)
    except Exception as error:
        return [dict(check='checklist', passed=False, failed=[f'{type(error).__name__}: {error}'])]


def judge(results):
    """{timestep: rows} -> (verified step or None, per-step verdicts, checks failing at the finest step, non_monotonic)."""
    steps = sorted(results)
    finest = steps[0]
    reference = {r['check'] for r in results[finest] if r['passed']}
    preexisting = sorted(r['check'] for r in results[finest] if not r['passed'])
    verdicts = {}
    for dt in steps:
        passed = {r['check'] for r in results[dt] if r['passed']}
        verdicts[dt] = sorted(reference - passed)
    verified = None
    for dt in steps if reference else []:
        if verdicts[dt]:
            break
        verified = dt
    non_monotonic = verified is not None and any(not verdicts[dt] for dt in steps if dt > verified)
    return verified, verdicts, preexisting, non_monotonic


def evidence(pack, results, *, repo, control_hz=100.):
    """The `timestep_checks.json` record of one part's checklist at every candidate step."""
    from importlib.metadata import version
    from ars.world.robots.model import fingerprint
    from ars.world.robots.parts.verification import checklist_inputs
    pack = _manifest(pack).parent
    verified, verdicts, preexisting, non_monotonic = judge(results)
    return dict(schema=SCHEMA, pack=pack.relative_to(Path(repo).resolve()).as_posix(), control_hz=control_hz,
                checklist=checklist_kind(pack), checklist_inputs_sha256=fingerprint(checklist_inputs()),
                engines={k: version(k) for k in ('mujoco', 'newton', 'warp-lang')},
                rule='a step passes when every check passing at the finest candidate passes there; '
                     'verified = the coarsest candidate passing with every finer one',
                candidates_s=sorted(results), verified_timestep_s=verified, failing_at_finest=preexisting,
                non_monotonic=non_monotonic,
                results=[dict(timestep_s=dt, substeps=round(1 / (control_hz * dt)), passed=not verdicts[dt],
                              regressions=verdicts[dt], rows=results[dt]) for dt in sorted(results)],
                measured=dict(device='cpu'))


def write(pack, record):
    """Write the evidence and the part's verified step. A part with no passing step keeps only the evidence: it has
    no step, so composition and binding refuse it."""
    from ars.base.records.artifacts import atomic_json
    pack = _manifest(pack).parent
    atomic_json(pack / EVIDENCE, record)
    if record['verified_timestep_s'] is None:
        return None
    path = pack / 'part.json'
    part = json.loads(path.read_bytes())
    part.setdefault('properties', {})[PROPERTY] = dict(
        value=record['verified_timestep_s'], level='measured',
        source=f'{EVIDENCE}: coarsest of {", ".join(f"{s:g}" for s in record["candidates_s"])} s at which the '
               f'{record["checklist"]} checklist passes with every finer one')
    atomic_json(path, part)
    return part['properties'][PROPERTY]


def verify(pack, *, repo, source_root, cache, runners, control_hz=100., timesteps=None, results_dir=None,
           write_pack=False):
    """Run the checklist at each step (reusing `results_dir/<step>.json`), judge, and optionally write the pack."""
    pack = _manifest(pack).parent
    results = {}
    for dt in timesteps or candidates(control_hz):
        stored = Path(results_dir) / f'{dt:g}.json' if results_dir else None
        if stored is not None and stored.is_file():
            results[dt] = json.loads(stored.read_bytes())
            continue
        results[dt] = checklist(pack, dt, source_root=source_root, cache=cache, control_hz=control_hz, runners=runners)
        if stored is not None:
            stored.parent.mkdir(parents=True, exist_ok=True)
            stored.write_text(json.dumps(results[dt], allow_nan=False), encoding='utf-8')
    record = evidence(pack, results, repo=repo, control_hz=control_hz)
    if write_pack:
        write(pack, record)
    return record

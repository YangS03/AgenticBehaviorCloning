"""HUM-12/13: scene parameters evidence/params.json (`ars.h2s-params.v1`), and an optional sampled validation.

HUM-12/13 (`run`, `check`) read params.json and scene.json only: valid entries, each range holding its scene.json value
(the video instance), and which way is harder for a difficulty entry. The agent declares params.json; nothing asks it to
validate (no rubric item, guide or prompt names params-validation.json).

`validate` is an optional tool for a future consumer of the ranges, such as RL randomisation, which should validate them
before use (and check `stale` on the report). Both files are build records (records.py), never committed. `validate` samples K
instances (seeded), writes variant scene copies under --out (outside the committed scene), runs the static, load,
physics and IK pre-trial checks on each through checks.py (this rubric's thresholds), and shrinks the ranges toward what passes; thresholds
never loosen. Each copy is removed after its check (kept with ARS_KEEP_INTERMEDIATE=1, the pipeline's
--keep-intermediate): its verdicts stay in the scene's check-run directory (runs/<commit12>/) and the report keeps its
values and summary. It writes evidence/params-validation.json with the scene revision (commit scene.json first) and the
sha256 of the params.json it validated. Copy its `ranges` into params.json and validate again until nothing shrinks.
A later change to scene.json or params.json needs a new validation. The default instance (the video's values) is the
one the physical trial runs.

  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.params validate --scene <root> --out <dir> [--k 8] [--seed N] [--jobs 2]

A round draws its K instances first and checks them in --jobs parallel child processes (default 2); the drawn values,
the verdicts and the report do not depend on --jobs. Each checked variant prints a line on stderr (its fails, or the
check's error); the child checks end when validate ends.
  "$ARS_PYTHON" -m ars.agent_workflows_verified.flows.human2sim.checks.params check --scene <root>
"""
from ars.base.process.watched import PROGRESS_STALL_S, watched_run
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import stat
import subprocess
import sys
import time

from ars.base.contracts.scene.repo import git_command, git_executable

from . import records
from ....driver.base import CHECKS_CLI, checker_error

SCHEMA = 'ars.h2s-params.v1'
REPORT_SCHEMA = 'ars.h2s-params-validation.v1'
ROLES = ('diversity', 'difficulty')
HARDER = ('up', 'down')
# Pre-trial check modules a variant must pass: load (ars), physics (mj), robot reach and contacts (task), geometry.
MODULES = ('ars', 'mj', 'task', 'static')
JOBS = 2  # variant checks at a time: each runs one GPU `ars run` at a time (a 6 GB laptop GPU holds two besides the editor)
SRC = str(Path(__file__).resolve().parents[5])


def _row(item, verdict, target='scene', reason=None, measure=None):
    return dict(id=item, target=target, verdict=verdict, level='model', reason=reason, measure=measure)


DOC, REPORT = 'evidence/params.json', 'evidence/params-validation.json'  # build records (records.py)


def _git(root, *args, check=True):
    """git through the workspace's recorded executable (agent shells have no git on PATH)."""
    result = subprocess.run([*git_command(root), *args], capture_output=True, text=True,
                            encoding='utf-8', errors='replace')
    if check and result.returncode:
        raise RuntimeError(f'git {args[0]}: ' + result.stderr.strip()[-300:])
    return result.stdout.strip() if check else result.returncode


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision(root):
    """The scene repository's HEAD, provided scene.json is committed as it is."""
    if _git(root, 'status', '--porcelain', '--', 'scene.json'):
        raise ValueError('commit scene.json before validating')
    return _git(root, 'rev-parse', 'HEAD')


def stale(root, report):
    """Why a validation report no longer covers the committed scene.json and the current params.json, or None."""
    rev = report.get('scene_revision')
    if not isinstance(rev, str) or _git(root, 'merge-base', '--is-ancestor', rev, 'HEAD', check=False):
        return f'scene revision {rev} is not in the scene history'
    if _git(root, 'rev-list', f'{rev}..HEAD', '--', 'scene.json') or _git(root, 'status', '--porcelain', '--', 'scene.json'):
        return f'scene.json changed after the validation at {rev[:12]}: validate again'
    if report.get('params_sha256') != _sha256(records.path(root, DOC)):
        return 'params.json changed after the validation: validate again'
    return None


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def locate(doc, path):
    """(container, key) of a scene.json path such as `objects/box_a/position/0` (list items by name or index)."""
    parts, here = path.split('/'), doc
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(here, list):
            index = next((j for j, item in enumerate(here) if isinstance(item, dict) and item.get('name') == part), None)
            index = int(part) if index is None and part.lstrip('-').isdigit() else index
            if index is None or not -len(here) <= index < len(here):
                raise KeyError(path)
            if last:
                return here, index
            here = here[index]
        elif isinstance(here, dict) and part in here:
            if last:
                return here, part
            here = here[part]
        else:
            raise KeyError(path)
    raise KeyError(path)


def entry_problems(entry, scene):
    """(problems, supported) for one parameter entry against scene.json."""
    problems = []
    rng = entry.get('range')
    if not (isinstance(rng, list) and len(rng) == 2 and all(map(_number, rng)) and rng[0] < rng[1]):
        problems.append('range must be [low, high] with low < high')
    if not isinstance(entry.get('unit'), str) or entry.get('role') not in ROLES:
        problems.append(f'unit must be text and role one of {ROLES}')
    ev = entry.get('evidence') or {}
    if not (ev.get('level') and ev.get('cue')):
        problems.append('evidence needs level and cue')
    try:
        container, key = locate(scene, entry.get('path') or '')
    except (KeyError, ValueError):
        return problems, False
    default = container[key]
    if not _number(default):
        problems.append('the path must hold a number in scene.json')
    elif not problems and not rng[0] <= default <= rng[1]:
        problems.append(f'the default {default} (the video instance) lies outside the range')
    return problems, True


def _draw(rng, entry, low, high):
    return rng.randint(int(low), int(high)) if entry.get('integer') else rng.uniform(low, high)


def _remove_tree(path):
    """Remove a variant copy, including its read-only Git objects (Windows)."""
    def retry(function, target, _):
        os.chmod(target, stat.S_IWRITE)
        function(target)
    shutil.rmtree(path, onexc=retry)


def write_variant(scene_root, variant, scene, entries, values):
    """A committed copy of the scene with these values, outside the scene repository (no Git history, no build records)."""
    shutil.copytree(scene_root, variant, ignore=shutil.ignore_patterns('.git', '.agent'))
    doc = json.loads(json.dumps(scene))
    for entry in entries:
        container, key = locate(doc, entry['path'])
        container[key] = values[entry['path']]
    (variant / 'scene.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
    git = git_command(variant, '-c', 'user.name=h2s-params', '-c', 'user.email=h2s-params@localhost', executable=git_executable(scene_root))
    # The variant's name in the message keeps two variants with equal values apart (verdicts go to runs/<commit12>/).
    for args in (['init', '-q'], ['add', '-A'], ['commit', '-q', '-m', f'params variant {Path(variant).name}']):
        subprocess.run(git + args, check=True, capture_output=True)
    changes = subprocess.run(git + ['status', '--porcelain', '--untracked-files=all'], check=True, capture_output=True, text=True).stdout
    if changes:
        raise ValueError(f'params variant has uncommitted paths:\n{changes.rstrip()}')
    return subprocess.run(git + ['rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()


def check_runner(modules=MODULES, stall_s=PROGRESS_STALL_S):
    """runner(variant, commit) -> (passed, summary) through `checks.py --shared-only --phase pre-trial` in a child process.
    Only fails of warning items count (hint and report items are advice and numbers; rubric v2)."""
    from ....rubric.loader import Rubric
    info = {i['id'] for i in Rubric().items if i['level'] != 'warning'}

    def run(variant, commit):
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, [SRC, os.environ.get('PYTHONPATH')]))}
        proc = watched_run([sys.executable, '-m', CHECKS_CLI, '--shared-only', '--scene', str(variant),
                               '--only', ','.join(modules), '--phase', 'pre-trial', '--no-scorecard'],
                              stall_s=stall_s, env=env, relay=True).check_stall()
        from ....driver.base import read_verdicts
        rows = read_verdicts(variant, commit, modules, phase='pre-trial')
        fails = sorted({r['id'] for r in rows if r['verdict'] == 'fail' and r['id'] not in info})
        error = dict(error=f'checks exit {proc.returncode}: ' + (proc.stderr or proc.stdout)[-600:]) if proc.returncode else {}
        return bool(rows) and not fails, dict(rows=len(rows), fails=fails[:10], **error)
    return run


def _progress(line):
    print(f'params: {line}', file=sys.stderr, flush=True)


def shrink(ranges, defaults, instances):
    """Narrow each range toward what passed: failing values outside the passing hull cut that side; a failure no single
    parameter explains halves every range toward its default."""
    out = {p: list(r) for p, r in ranges.items()}
    passed = [i['values'] for i in instances if i['passed']]
    hull = {p: (min([v[p] for v in passed] + [defaults[p]]), max([v[p] for v in passed] + [defaults[p]])) for p in ranges}
    for inst in (i for i in instances if not i['passed']):
        explained = False
        for p, value in inst['values'].items():
            if value < hull[p][0]:
                out[p][0], explained = max(out[p][0], hull[p][0]), True
            elif value > hull[p][1]:
                out[p][1], explained = min(out[p][1], hull[p][1]), True
        if not explained:
            for p, (low, high) in out.items():
                out[p] = [defaults[p] - (defaults[p] - low) / 2, defaults[p] + (high - defaults[p]) / 2]
    return out


def validate(scene_root, out_dir, k, seed=None, runner=None, rounds=3, jobs=JOBS, keep=None):
    """Sample, check and shrink; writes and returns the validation report. A round's draws never depend on its results,
    so its K variants are drawn first and checked `jobs` at a time. `keep` (default ARS_KEEP_INTERMEDIATE) keeps the
    variant copies."""
    from ars.agent_workflows_verified.driver.run_cleanup import keep_intermediate
    root, out_dir = Path(scene_root), Path(out_dir)
    keep = keep_intermediate() if keep is None else keep
    scene = json.loads((root / 'scene.json').read_text(encoding='utf-8'))
    doc_path = records.path(root, DOC)
    doc = json.loads(doc_path.read_text(encoding='utf-8'))
    entries = doc.get('params') or []
    checked = [(e, *entry_problems(e, scene)) for e in entries]
    bad = [f"{e.get('path')}: {p[0]}" for e, p, _ in checked if p]
    if doc.get('schema') != SCHEMA or not entries or bad:
        raise ValueError('params.json is not valid: ' + ('; '.join(bad) or f'schema {SCHEMA} with nonempty params'))
    supported = [e for e, _, ok in checked if ok]
    scene_revision = revision(root)
    seed = secrets.randbelow(2 ** 32) if seed is None else int(seed)
    rng, runner = random.Random(seed), runner or check_runner()
    defaults = {e['path']: (lambda c, key: c[key])(*locate(scene, e['path'])) for e in supported}
    ranges = {e['path']: list(e['range']) for e in supported}
    history = []
    for r in range(rounds):
        drawn = [{e['path']: _draw(rng, e, *ranges[e['path']]) for e in supported} for _ in range(k)]

        def check(i, r=r):
            variant, started = out_dir / f'round{r}-{i}', time.monotonic()
            if variant.exists():
                _remove_tree(variant)
            try:
                passed, summary = runner(variant, write_variant(root, variant, scene, supported, drawn[i]))
                _progress(f"round {r + 1} variant {i + 1}/{k}: {'pass' if passed else 'fail'} {summary} "
                          f"({time.monotonic() - started:.0f} s)")
                return passed, summary
            finally:  # nothing reads the copy after its check (150-250 MB each: dependencies, .recon blobs, evidence)
                if not keep and variant.exists():
                    _remove_tree(variant)
        _progress(f'round {r + 1}: checking {k} variants, {max(1, min(int(jobs), k))} at a time (minutes each)')
        with ThreadPoolExecutor(max(1, min(int(jobs), k))) as pool:
            results = list(pool.map(check, range(k)))
        instances = [dict(values=values, passed=passed, summary=summary) for values, (passed, summary) in zip(drawn, results)]
        history.append(dict(round=r, ranges={p: list(v) for p, v in ranges.items()}, instances=instances))
        if all(i['passed'] for i in instances) or not supported:
            break
        ranges = shrink(ranges, defaults, instances)
    report = dict(schema=REPORT_SCHEMA, scene_revision=scene_revision, params_sha256=_sha256(doc_path), seed=seed, k=k,
                  modules=list(MODULES), rounds=history,
                  ranges=history[-1]['ranges'], validated=all(i['passed'] for i in history[-1]['instances']),
                  unsupported=[e.get('path') for e, _, ok in checked if not ok])
    records.path(root, REPORT).write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report


def run(scene_root, items, thresholds, context=None):
    """Verdict rows for the applicable HUM-12/13."""
    root, rows = Path(scene_root), []
    for item in items:
        try:
            doc_path = records.path(root, DOC)
            if not doc_path.is_file():
                rows.append(_row(item, 'fail' if item == 'HUM-12' else 'unknown', reason='no ' + records.label(DOC)))
                continue
            doc = json.loads(doc_path.read_text(encoding='utf-8'))
            scene = json.loads((root / 'scene.json').read_text(encoding='utf-8'))
            entries = [e for e in doc.get('params') or [] if isinstance(e, dict)]
            if item == 'HUM-13':
                for e in entries:
                    good = e.get('harder') in HARDER if e.get('role') == 'difficulty' else 'harder' not in e
                    rows.append(_row(item, 'pass' if good else 'fail', e.get('path'),
                                     None if good else 'a difficulty entry declares harder: up|down; diversity none'))
                rows += [] if entries else [_row(item, 'unknown', reason='params.json lists no entries')]
                continue
            checked = [(e, *entry_problems(e, scene)) for e in entries]
            if doc.get('schema') != SCHEMA or not entries:
                rows.append(_row(item, 'fail', reason=f'params.json needs schema {SCHEMA} and nonempty params'))
            elif any(p for _, p, _ in checked):
                rows += [_row(item, 'fail', e.get('path'), p[0]) for e, p, _ in checked if p]
            else:
                rows += [_row(item, 'pass', e['path']) if supported else
                         _row(item, 'unknown', e.get('path'), 'the path is not a scene.json number: its video value is unknown')
                         for e, _, supported in checked]
        except Exception as exc:  # a checker error stays visible as unknown, never pass
            rows.append(_row(item, 'unknown', reason=checker_error(exc)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog='params', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--scene', required=True)
    v.add_argument('--out', required=True, help='variant scene copies go here while they are checked (not inside the scene repository)')
    v.add_argument('--k', type=int, default=8)
    v.add_argument('--seed', type=int)
    v.add_argument('--rounds', type=int, default=3)
    v.add_argument('--jobs', type=int, default=JOBS, help=f'variant checks at a time (default {JOBS})')
    c = sub.add_parser('check')
    c.add_argument('--scene', required=True)
    c.add_argument('--profile', default='video-human-single')
    args = parser.parse_args(argv)
    if args.command == 'validate':
        if Path(args.out).resolve().is_relative_to(Path(args.scene).resolve()):
            parser.error('--out must be outside the scene repository')
        report = validate(args.scene, args.out, args.k, args.seed, rounds=args.rounds, jobs=args.jobs)
        print(json.dumps({k: report[k] for k in ('seed', 'k', 'validated', 'ranges', 'unsupported')}, indent=1))
        return 0
    from ....driver.session import Session
    for row in Session(args.profile).own_verdicts(args.scene).get('h2s.params', []):
        print(f"{row['id']} {row['target']}: {row['verdict']}" + (f": {row['reason']}" if row['reason'] else ''))
    return 0


if __name__ == '__main__':
    from ars.base.process.job import bind_children
    bind_children()
    sys.exit(main())

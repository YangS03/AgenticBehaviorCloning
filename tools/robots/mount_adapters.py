"""Reviewed mounting adapters (content/robots/adapters/<id>/): build, check, review and tabulate them.

  python tools/robots/mount_adapters.py build [ID ...]            run each build.py (all when no ID)
  python tools/robots/mount_adapters.py check ID [ID ...] --out D [--jobs N] [--set NAME=VALUE ...]
                                    range check: compose each pair with its adapter at the defaults and at every
                                    parameter's min and max (others at default; N in parallel), run mount_checks,
                                    on every check_parents arm of a standard adapter (variant <arm>/<name>),
                                    write D/<id>/<variant>/{pack,checks.json,stills.png} and a summary beside
                                    adapter.json (variants + default rows); --set checks the given values only
  python tools/robots/mount_adapters.py review ID accept|reject --reviewer NAME --reason TEXT
  python tools/robots/mount_adapters.py table                     rewrite the table section of content/robots/adapters/README.md
Run from the repo root with PYTHONPATH=src. `--models` defaults to third_party/mujoco_menagerie, `--cache` to D/cache."""
import argparse
import datetime
import json
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ars.world.robots.parts.mounts import ROOT, read  # noqa: E402


def folders(ids):
    root = REPO / ROOT
    return [root / i for i in ids] if ids else sorted(p.parent for p in root.glob('*/build.py'))


def build(args):
    for folder in folders(args.ids):
        runpy.run_path(str(folder / 'build.py'), run_name='__main__')
        print(f'built {folder.relative_to(REPO)}')


def variants(record, chosen=None):
    """[(name, values, parent)]: the defaults and every parameter at its min and max (others at default), or `chosen`
    only; a standard adapter runs them on each of its `check_parents` (name `<arm>/<variant>`, parent {pack, port})."""
    if chosen:
        out = [('set_' + '_'.join(f'{k}={v:g}' for k, v in sorted(chosen.items())), chosen)]
    else:
        out = [('default', {})]
        for name, row in record['params'].items():
            if row['max'] > row['min']:
                out += [(f'{name}=min', {name: row['min']}), (f'{name}=max', {name: row['max']})]
    parents = record.get('check_parents')
    if not parents:
        return [(name, values, None) for name, values in out]
    return [(f"{Path(p['pack']).name}/{name}", values, p) for p in parents for name, values in out]


def run_variant(job):
    from ars.world.robots.parts.mount_checks import check as run
    folder, out, values, models, cache, render, parent = job
    return run(folder, out, repo=REPO, source_root=models, cache_root=cache, render=render, values=values, parent=parent)


ROW_KEYS = ('check', 'value', 'unit', 'threshold', 'passed', 'severity', 'formula', 'reason', 'error', 'warnings', 'tilt_deg')
SUMMARY_KEYS = ('adapter', 'pair', 'values', 'passed', 'failed', 'warnings')


def check(args):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    chosen = dict((k, float(v)) for k, v in (item.split('=', 1) for item in args.set)) if args.set else None
    models = Path(args.models).resolve()
    cache = Path(args.cache).resolve() if args.cache else Path(args.out).resolve() / 'cache'
    failed = 0
    for folder in folders(args.ids):
        record = read(folder / 'adapter.json')
        runs = variants(record, chosen)
        jobs = [(folder, Path(args.out).resolve() / folder.name / name, values, models, cache, not args.no_render, parent)
                for name, values, parent in runs]
        reports = [run_variant(jobs[0])]  # the default first: it fills the shared prepare cache
        if jobs[1:]:
            # spawn, not fork: a forked worker inherits the parent's EGL context and its offscreen framebuffer fails
            with ProcessPoolExecutor(max(1, min(args.jobs, len(jobs) - 1)), mp_context=multiprocessing.get_context('spawn')) as pool:
                reports += list(pool.map(run_variant, jobs[1:]))
        rows = [{k: r.get(k) for k in ROW_KEYS if r.get(k) is not None} for r in reports[0]['rows']]
        table = [dict({k: rep[k] for k in SUMMARY_KEYS}, variant=name, stills=rep.get('stills')) for (name, _, _), rep in zip(runs, reports)]
        summary = {k: reports[0][k] for k in ('adapter', 'pair', 'task', 'mass_kg', 'com_m')}
        summary.update(passed=all(r['passed'] for r in reports), failed=sorted({f"{v['variant']}: {c}" for v in table for c in v['failed']}),
                       warnings=sorted({c for v in table for c in v['warnings']}))
        if chosen is None:  # the range check is what review accepts; a --set run is a one-off look
            (folder / 'checks.json').write_text(json.dumps({**summary, 'params': record['params'], 'variants': table, 'rows': rows},
                                                           indent=1, default=float) + '\n', encoding='utf-8')
        failed += not summary['passed']
        print(json.dumps({**{k: summary[k] for k in ('adapter', 'passed', 'failed', 'warnings')},
                          'variants': [(v['variant'], v['passed'], v['failed']) for v in table]}, default=float))
    return 1 if failed else 0


def review(args):
    path = REPO / ROOT / args.id / 'adapter.json'
    record = read(path)
    checks = REPO / ROOT / args.id / 'checks.json'
    report = json.loads(checks.read_text(encoding='utf-8')) if checks.exists() else {}
    if args.verdict == 'accept' and not (report.get('passed') and report.get('params') == record['params']
                                         and {v['variant'] for v in report.get('variants', [])} >= {n for n, _, _ in variants(record)}):
        raise SystemExit(f'{args.id}: accept needs a passing range check of the current params (run check first)')
    record.pop('build_path', None)
    record['review'] = dict(verdict=args.verdict, reviewer=args.reviewer, date=datetime.date.today().isoformat(), reason=args.reason)
    path.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')


TABLE_START, TABLE_END = '<!-- mount-adapters table: start -->', '<!-- mount-adapters table: end -->'


def table(args):
    lines = ['| adapter | parent / port | child / port | reference | mass kg | parameters (default [min, max]) | footprint (feet out / overhang m) | checks | review |',
             '|---|---|---|---|---|---|---|---|---|']
    for folder in folders([]):
        if not (folder / 'adapter.json').exists():
            continue
        record = read(folder / 'adapter.json')
        checks = json.loads((folder / 'checks.json').read_text(encoding='utf-8')) if (folder / 'checks.json').exists() else None
        rows = {r['check']: r for r in (checks or {}).get('rows', [])}
        foot = '/'.join(f"{rows[k]['value']:.3f}" if k in rows and rows[k].get('value') is not None else '-' for k in ('footprint.feet', 'footprint.overhang'))
        state = 'not run' if checks is None else 'pass' if checks['passed'] else 'fail: ' + ', '.join(checks['failed'])
        if checks and checks.get('warnings'):
            state += ' (warnings: ' + ', '.join(checks['warnings']) + ')'
        review_state = record['review']['verdict'] + (f" ({record['review']['reason']})" if record['review'].get('reason') else '')
        params = '; '.join(f"{n} {r['default']:g} [{r['min']:g}, {r['max']:g}] {r['unit']}" for n, r in record['params'].items())
        parent = (f"standard {record['parent']['standard']} (checked on " + ', '.join(Path(p['pack']).name for p in record['check_parents']) + ')'
                  if 'standard' in record['parent'] else f"{Path(record['parent']['pack']).name} / {record['parent']['port']}")
        lines.append(f"| {record['id']} | {parent} | {Path(record['child']['pack']).name} / "
                     f"{record['child']['port']} | {record['references'][0]['url']} | {record['mass_kg']:.2f} | {params} | {foot} | {state} | {review_state} |")
    readme = REPO / ROOT / 'README.md'  # code directories hold one README (test_docs_layout), so the table lives in it
    text = readme.read_text(encoding='utf-8')
    head, rest = text.split(TABLE_START, 1)
    readme.write_text(head + TABLE_START + '\n' + '\n'.join(lines) + '\n' + TABLE_END + rest.split(TABLE_END, 1)[1], encoding='utf-8')
    print(f'{len(lines) - 2} adapters')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build'); p.add_argument('ids', nargs='*'); p.set_defaults(run=build)
    p = sub.add_parser('check'); p.add_argument('ids', nargs='*'); p.add_argument('--out', required=True)
    p.add_argument('--models', default=str(REPO / 'third_party/mujoco_menagerie')); p.add_argument('--cache')
    p.add_argument('--no-render', action='store_true'); p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--set', action='append', metavar='NAME=VALUE', help='check these values only (not written beside adapter.json)')
    p.set_defaults(run=check)
    p = sub.add_parser('review'); p.add_argument('id'); p.add_argument('verdict', choices=('accept', 'reject'))
    p.add_argument('--reviewer', required=True); p.add_argument('--reason', required=True); p.set_defaults(run=review)
    p = sub.add_parser('table'); p.set_defaults(run=table)
    args = parser.parse_args()
    return args.run(args) or 0


if __name__ == '__main__':
    sys.exit(main())

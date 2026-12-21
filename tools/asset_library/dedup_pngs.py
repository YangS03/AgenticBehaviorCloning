"""Store each texture PNG once per asset pack in existing asset records (textures.share_plan, the plan textures.dedup_pack_textures applies).

Older imports wrote one PNG per material even when materials shared an image, and each part of an articulated asset
is imported on its own. For every record (a folder with asset/ and evidence/look/asset.json) byte-identical PNGs in
one folder merge into the copy the look names first, and PNGs in several part folders go to asset/textures/. The look
json slots and the MTL map_* lines are pointed at the kept file and the other copies are dropped.

New tree (sources are only read; unchanged files are hardlinked when on the same filesystem, else copied):
    python dedup_pngs.py --index library-v3/index.json --out library-v3-dedup
        -> <out>/records/<source>/<id>/, <out>/index.json (outputs.mjcf, collision_refit.dir moved), <out>/report.json
    python dedup_pngs.py --records ROOT... --out DIR       -> DIR/<record path relative to ROOT>/
In place, for records that are our own outputs (the old look/MTL files and the dropped PNGs are moved to --backup):
    python dedup_pngs.py --records ROOT... --in-place --backup DIR
--records finds every record under each ROOT. --dry-run counts only."""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from textures import repoint_look, repoint_mtl, share_plan

LOOK = Path('evidence/look/asset.json')
KEEP = ('asset', 'evidence', 'refit.json')  # record contents carried into the new tree


def slot_paths(look):
    """(material, slot, path) for every texture slot, in look order."""
    for name, material in look['materials'].items():
        for slot, value in material.items():
            if isinstance(value, dict) and 'path' in value:
                yield name, slot, value['path']


def place(src, dst, link):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def write_new(dst, text):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'x', encoding='ascii', newline='\n') as f:  # a new file, never into a hardlinked one
        f.write(text)


def migrate(root, dst, dry_run=False, backup=None):
    """Write the deduplicated copy of record ``root`` to ``dst`` (must not exist), or with ``dst=None`` rewrite it in
    place, moving every replaced or dropped file to ``backup`` first. Returns the record stats."""
    root = Path(root)
    look = json.loads((root / LOOK).read_text())
    moves, creates = share_plan(root / 'asset', look)
    size = lambda rel: (root / rel).stat().st_size
    before = sum(p.stat().st_size for p in (root / 'asset').rglob('*.png'))
    new_look, slots = repoint_look(look, moves)
    stats = dict(png_bytes_before=before, png_bytes_after=before - sum(map(size, moves)) + sum(map(size, creates.values())),
                 dropped=len(moves) - len(creates), shared=len(creates), look_slots=slots, mtl_lines=0)
    outputs = {}
    for mtl in sorted((root / 'asset').rglob('*.mtl')):
        rel = mtl.relative_to(root).as_posix()
        text, count = repoint_mtl(mtl.read_text(encoding='ascii'), rel, moves)
        if count:
            outputs[rel] = text
            stats['mtl_lines'] += count
    if slots:
        outputs[LOOK.as_posix()] = json.dumps(new_look, indent=1, ensure_ascii=True) + '\n'
    if dry_run:
        return stats
    if dst is None:
        if not (moves or outputs):
            return stats
        backup = Path(backup)
        if backup.exists():
            raise FileExistsError(backup)
        for new, old in creates.items():
            place(root / old, root / new, True)
        for rel in [*moves, *outputs]:  # move, never write through: other trees may hardlink these files
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(root / rel, backup / rel)
        for rel, text in outputs.items():
            write_new(root / rel, text)
        return stats
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    dst.mkdir(parents=True)
    link = os.stat(root).st_dev == os.stat(dst).st_dev
    for item in KEEP:
        src = root / item
        files = [src] if src.is_file() else sorted(p for p in src.rglob('*') if p.is_file()) if src.is_dir() else []
        for f in files:
            rel = f.relative_to(root).as_posix()
            if rel in outputs:
                write_new(dst / rel, outputs[rel])
            elif rel not in moves:
                place(f, dst / rel, link)
    for new, old in creates.items():
        place(root / old, dst / new, link)
    stats['hardlinked'] = link
    return stats


def check(root):
    """Problems in a record: look/MTL textures that do not resolve, look json that normalize_look refuses."""
    from ars.base.contracts.render.look import normalize_look
    root, problems = Path(root), []
    look = json.loads((root / LOOK).read_text())
    for _, _, path in slot_paths(look):
        if not (root / path).is_file():
            problems.append(f'look slot missing: {path}')
    for mtl in (root / 'asset').rglob('*.mtl'):
        for line in mtl.read_text(encoding='ascii').splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].startswith('map_') and not (mtl.parent / parts[1].strip()).is_file():
                problems.append(f'{mtl.relative_to(root)}: {line}')
    try:
        normalize_look(look, 'asset', scene_root=root)
    except Exception as exc:  # report every refusal, keep going
        problems.append(f'normalize_look: {exc}')
    return problems


def record_root(row):
    return Path(row['outputs']['mjcf']).parent.parent


def new_root(out, row):
    return Path(out) / 'records' / row['source'] / row['asset_id'].replace('/', '_')


def find_records(root):
    """Record folders under ``root`` (itself included): folders with asset/ and evidence/look/asset.json."""
    root = Path(root)
    return sorted(look.parents[2] for look in root.rglob(LOOK.as_posix()) if (look.parents[2] / 'asset').is_dir())


def _one(job):
    key, src, dst, backup, dry_run = job
    try:
        stats = migrate(src, dst, dry_run, backup)
        if not dry_run:
            stats['problems'] = check(dst or src)
        return key, stats
    except Exception as exc:
        return key, dict(error=f'{type(exc).__name__}: {exc}')


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    where = a.add_mutually_exclusive_group(required=True)
    where.add_argument('--index', type=Path, help='library index.json; records at outputs.mjcf/../..')
    where.add_argument('--records', type=Path, nargs='+', help='folders searched for records')
    a.add_argument('--out', type=Path, help='new tree (also where report.json goes)')
    a.add_argument('--in-place', action='store_true', help='with --records: rewrite the records themselves')
    a.add_argument('--backup', type=Path, help='with --in-place: new folder for the replaced and dropped files')
    a.add_argument('--report', type=Path, help='report path (default <out>/report.json or <backup>/report.json)')
    a.add_argument('--workers', type=int, default=4)
    a.add_argument('--limit', type=int, default=0, help='first N records only (trial runs)')
    a.add_argument('--dry-run', action='store_true', help='count only; write nothing but the report')
    args = a.parse_args(argv)
    args.out = args.out and args.out.resolve()  # index paths are absolute
    if args.in_place and (args.index or args.out or not args.backup):
        a.error('--in-place needs --records and --backup, and no --out')
    if not args.in_place and not args.out:
        a.error('give --out (new tree) or --in-place --backup')
    rows, skipped, jobs = None, [], []
    if args.index:
        rows = json.loads(args.index.read_text())
        skipped = [r['asset_id'] for r in rows if not (r.get('outputs') or {}).get('mjcf')]
        jobs = [(r['asset_id'], record_root(r), new_root(args.out, r), None) for r in rows if (r.get('outputs') or {}).get('mjcf')]
    else:
        for base in args.records:
            for record in find_records(base):
                rel = record.relative_to(base).as_posix()
                key = f'{base.as_posix()}::{rel}'
                if args.in_place:
                    jobs.append((key, record, None, args.backup / base.name / rel))
                else:
                    jobs.append((key, record, args.out / base.name / rel, None))
    if args.limit:
        jobs = jobs[:args.limit]
    report = args.report or (args.out or args.backup) / ('report-dry-run.json' if args.dry_run else 'report.json')
    report.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(_one, [(*j, args.dry_run) for j in jobs], chunksize=4))
    ok = {k: v for k, v in results.items() if 'error' not in v}
    totals = dict(records=len(jobs), skipped_no_mjcf=skipped, errors={k: v['error'] for k, v in results.items() if 'error' in v},
                  png_bytes_before=sum(v['png_bytes_before'] for v in ok.values()),
                  png_bytes_after=sum(v['png_bytes_after'] for v in ok.values()),
                  dropped_files=sum(v['dropped'] for v in ok.values()),
                  records_changed=sum(1 for v in ok.values() if v['dropped']),
                  problems={k: v['problems'] for k, v in ok.items() if v.get('problems')})
    report.write_text(json.dumps(dict(totals=totals, records=results), indent=1) + '\n')
    if rows is not None and not args.dry_run and not args.limit and not totals['errors']:
        new = []
        for row in rows:
            row = json.loads(json.dumps(row))
            if row['asset_id'] in ok:
                root, dst = str(record_root(row)), str(new_root(args.out, row))
                row['outputs']['mjcf'] = dst + row['outputs']['mjcf'][len(root):]
                if (row.get('collision_refit') or {}).get('dir') == root:
                    row['collision_refit']['dir'] = dst
            new.append(row)
        (args.out / 'index.json').write_text(json.dumps(new, indent=1) + '\n')
    print(json.dumps({k: v for k, v in totals.items() if k not in ('problems', 'errors', 'skipped_no_mjcf')} |
                     dict(skipped_no_mjcf=len(skipped), errors=len(totals['errors']), problems=len(totals['problems']))))
    return 1 if totals['errors'] or totals['problems'] else 0


if __name__ == '__main__':
    sys.exit(main())

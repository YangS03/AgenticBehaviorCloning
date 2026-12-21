"""Run-end cleanup of a pipeline run directory (on by default; --keep-intermediate or ARS_KEEP_INTERMEDIATE=1 keeps everything).

When a run ends (any outcome), Pipeline.run removes what nothing reads again and what is regenerated on demand. It
keeps the scene, the videos and the intermediate visualisations. All paths below are relative to the run directory
(`--run-dir`); nothing outside it is touched. Links (symlinks and Windows junctions, which ars_spot check runs make
towards the scene's dependencies) are never followed: a link in a removed place loses only the link itself.

Removed:
- caches: `cache/`, `robot-cache/`, `startup-cache/` (pipeline.run removes this one also with --keep-intermediate and
  after a crash: drop_startup_cache), `artifacts/kernel-cache/`, `recon/<h>/cache/`, `recon/<h>/workspace/pack-cache/`;
- check-run leftovers under `recon/<h>/workspace/checks/`: any subtree named .recon, dependencies, .git, cache,
  kernel-cache, native-cache, ars, ars_spot or pack-cache, and meshes or compiled binaries below its top level;
- scene copies inside the recon workspace other than the scene repository (`workspace/scene`) and the plan store: a
  directory holding scene.json plus `.recon/` or its own `.git` (params variants, an agent's own copies);
- simulation worker step data in `recon/<h>/data/runs/worker/<w>/`: frame, command, visual-page and state json,
  operations.sqlite, arrays and `tmp/`;
- episode arrays in `recon/<h>/data/runs/pipeline/<p>/` (`episode-<id>-*.npz`, samples included), except those of
  the episodes `keep_episodes` names (the trials a `--reseal` or a repeated seal stage binds).
Kept always: images and videos (any of MEDIA), `seal/`, the scene repository, the plan store, workspace json, check
verdicts, scorecards, scripts and reports, agent session logs and blobs, episode task/outcome/commands json and logs.

ARS_KEEP_INTERMEDIATE=1 (or `ars pipeline run --keep-intermediate`) turns this off, and `params validate` then keeps
its variant copies. A `checkpoints/` directory is never touched here: retain_checkpoints applies the separate
checkpoint retention (`--keep-checkpoints` / ARS_KEEP_CHECKPOINTS, base.records.checkpoint.store), also when
intermediate files are kept. `python -m ars.agent_workflows_verified.driver.run_cleanup RUN_DIR --dry-run` lists what a cleanup would remove.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys

KEEP_ENV = 'ARS_KEEP_INTERMEDIATE'
STARTUP_CACHE = 'startup-cache'  # the run's ARS_STARTUP_CACHE (world/robots/adapters/mesh_parse_cache.py)
SCHEMA = 'ars.run-cleanup.v1'
MEDIA = {'.mp4', '.webm', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.mkv', '.avi', '.mov', '.bmp', '.tif', '.tiff'}
CHECK_CACHE_PARTS = {'.recon', 'dependencies', '.git', 'cache', 'kernel-cache', 'native-cache', 'ars', 'ars_spot', 'pack-cache'}
CHECK_HEAVY = {'.obj', '.stl', '.glb', '.gltf', '.ply', '.cubin', '.lto', '.cu', '.o', '.cpp', '.bin', '.meta'}
WORKER_STEP = re.compile(r'(frame-\d+\.json|command-[0-9a-f]+\.json|visual-page-(?:[0-9a-f]{32}-)?\d+\.json|state\.json'
                         r'|operations\.sqlite(-wal|-shm|-journal)?|.*\.npz|.*\.npy)')
EPISODE_ARRAY = re.compile(r'episode-([0-9a-f]+)-.*\.(npz|npy)')
HEX = re.compile(r'[0-9a-f]{12,}')
KEPT_WORKSPACE = {'scene', 'plan-store'}  # the scene repository and the plan store are never scene copies


def keep_intermediate(environ=None):
    """True for ARS_KEEP_INTERMEDIATE=1; unset, empty or 0 is off (cleanup on); anything else is an error."""
    value = (os.environ if environ is None else environ).get(KEEP_ENV, '')
    if value not in ('', '0', '1'):
        raise ValueError(f'{KEEP_ENV} must be 1 (keep) or 0/unset (clean), got {value!r}')
    return value == '1'


def category(parts, keep_episodes=frozenset()):
    """The cleanup category of a run-relative file path (a tuple of parts), or None to keep it."""
    name = parts[-1]
    if os.path.splitext(name)[1].lower() in MEDIA or parts[0] == 'seal' or 'checkpoints' in parts[:-1]:
        return None
    if parts[0] in ('cache', 'robot-cache', STARTUP_CACHE) or parts[:2] == ('artifacts', 'kernel-cache'):
        return 'derived_cache' if parts[0] != 'artifacts' else 'kernel_cache'
    if parts[0] != 'recon' or len(parts) < 4 or not HEX.fullmatch(parts[1]):
        return None
    sub = parts[2:]
    if sub[0] == 'cache':
        return 'derived_cache'
    if sub[:2] == ('data', 'runs') and len(sub) >= 5:
        if sub[2] == 'worker':
            if len(sub) >= 6 and sub[4] == 'tmp':
                return 'worker_step_data'
            return 'worker_step_data' if len(sub) == 5 and WORKER_STEP.fullmatch(name) else None
        if sub[2] == 'pipeline' and len(sub) == 5 and (match := EPISODE_ARRAY.fullmatch(name)):
            return None if match.group(1) in keep_episodes else 'episode_arrays'
        return None
    if sub[0] == 'workspace' and len(sub) >= 3:
        if sub[1] == 'pack-cache':
            return 'derived_cache'
        if sub[1] == 'checks':
            inner = sub[2:-1]
            if CHECK_CACHE_PARTS & set(inner) or (inner and os.path.splitext(name)[1].lower() in CHECK_HEAVY):
                return 'check_run_cache'
    return None


def video_missing(record, summary):
    """Why the recon stage of `record` (stages/recon.json) sealed without a complete final video in its scene
    (final_video.missing_video), else None: Pipeline.reseal_episodes then keeps the successful trial samples as for an
    unsealed stage, and summary['samples_kept'] says why."""
    if record.get('state') != 'succeeded' or not record.get('log_dir'):
        return None
    from ars.agent_workflows_verified.scene_tools.final_video import missing_video
    why = missing_video(Path(record['log_dir']) / 'workspace' / 'scene')
    if why is not None:
        summary['samples_kept'] = f'final video missing ({why}): the successful trial samples stay'
    return why


def drop_startup_cache(root):
    """Remove the run's startup cache (STARTUP_CACHE, links not followed); a leftover goes with the next clean()."""
    shutil.rmtree(Path(root) / STARTUP_CACHE, ignore_errors=True)


def is_link(path):
    """True for a symlink or any other reparse point (a Windows junction), which a walk must not follow."""
    try:
        status = os.lstat(path)
    except OSError:
        return False
    return (stat.S_ISLNK(status.st_mode) or os.path.isjunction(path)
            or bool(getattr(status, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def _walk(top):
    """os.walk that never descends into a link; linked directories are returned with the files."""
    for folder, dirs, files in os.walk(top):
        links = [d for d in dirs if is_link(os.path.join(folder, d))]
        dirs[:] = [d for d in dirs if d not in links]
        yield folder, dirs, files + links


def scene_copies(root):
    """Scene copies inside each recon workspace of run directory `root`: directories other than workspace/scene and
    the plan store that hold scene.json plus .recon/ or their own .git."""
    found = []
    for workspace in sorted(Path(root).glob('recon/*/workspace')):
        if is_link(workspace):
            continue
        for folder, dirs, files in _walk(workspace):
            here = Path(folder)
            if here == workspace:
                dirs[:] = [d for d in dirs if d not in KEPT_WORKSPACE]
                continue
            if 'scene.json' in files and ((here / '.recon').is_dir() or (here / '.git').exists()):
                found.append(here)
                dirs[:] = []
    return found


def _remove(path):
    if is_link(path):  # the link only, never its target (no chmod either: it follows links)
        try:
            os.unlink(path)
        except OSError:
            os.rmdir(path)  # a directory symlink or junction that unlink refuses
        return
    try:
        path.unlink()
    except PermissionError:  # read-only Git objects on Windows
        os.chmod(path, stat.S_IWRITE)
        path.unlink()


def clean(root, keep_episodes=frozenset(), dry_run=False):
    """Remove the run's regenerable intermediate files (module docstring); return the ars.run-cleanup.v1 report.
    dry_run removes nothing and adds `paths`, the run-relative paths a cleanup would remove."""
    root = Path(root).resolve()
    report = dict(schema=SCHEMA, removed_files=0, removed_bytes=0, removed_links=0, categories={}, scene_copies=[],
                  kept_episodes=sorted(keep_episodes), errors=[])
    if dry_run:
        report.update(dry_run=True, paths=[])
    copies = scene_copies(root)
    report['scene_copies'] = [c.relative_to(root).as_posix() for c in copies]
    touched = set()

    def drop(path, kind):
        try:
            size = path.lstat().st_size
            link = is_link(path)
            if dry_run:
                report['paths'].append(path.relative_to(root).as_posix())
            else:
                _remove(path)
        except OSError as error:
            report['errors'].append(f'{path.relative_to(root).as_posix()}: {error}')
            return
        row = report['categories'].setdefault(kind, dict(files=0, bytes=0))
        row['files'] += 1
        row['bytes'] += size
        report['removed_files'] += 1
        report['removed_bytes'] += size
        report['removed_links'] += link
        touched.add(path.parent)

    for folder, dirs, files in _walk(root):
        here = Path(folder)
        copy = next((c for c in copies if here == c or c in here.parents), None)
        for name in files:
            path = here / name
            if copy is not None:
                if os.path.splitext(name)[1].lower() not in MEDIA:
                    drop(path, 'scene_copy')
                continue
            parts = path.relative_to(root).parts
            # a linked directory is judged like a file inside it (its own name is no file name)
            kind = category(parts + ('_',) if path.is_dir() and is_link(path) else parts, keep_episodes)
            if kind:
                drop(path, kind)
    for folder in [] if dry_run else sorted(touched, key=lambda p: len(p.parts), reverse=True):
        while folder != root and root in folder.parents:
            try:
                folder.rmdir()  # only directories this cleanup emptied
            except OSError:
                break
            folder = folder.parent
    report['errors'] = report['errors'][:20]
    return report


def retain_checkpoints(root, keep, *, dry_run=False):
    """Checkpoint retention of every checkpoints/ root under the run (store.retain). With keep 'none' the episode outcome
    records that named removed checkpoints get {"pruned": true, "count": n} instead, so nothing points at a missing blob."""
    from ars.base.records.checkpoint.store import retain
    reports = retain(root, keep, dry_run=dry_run)
    if keep == 'none' and not dry_run:
        for path in Path(root).rglob('episode-*-outcome.json'):
            record = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(record.get('checkpoints'), list):
                record['checkpoints'] = dict(pruned=True, count=len(record['checkpoints']))
                path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m ars.agent_workflows_verified.driver.run_cleanup',
                                     description='Run-end cleanup of a pipeline run directory (prints the report).')
    parser.add_argument('run_dir')
    parser.add_argument('--dry-run', action='store_true', help='remove nothing; list the paths a cleanup would remove')
    parser.add_argument('--keep-episode', action='append', default=[], help='episode id whose arrays stay (repeatable)')
    args = parser.parse_args(argv)
    json.dump(clean(args.run_dir, frozenset(args.keep_episode), dry_run=args.dry_run), sys.stdout, indent=1)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()

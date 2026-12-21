"""Scene-version coordination and journal for the rigid stability worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid

from filelock import FileLock


_active = {}
_active_lock = threading.Lock()


def coupled_scene(scene):
    return any(scene.get(key) for key in ('softs', 'cloths', 'cloth_uipc', 'particles', 'rods'))


def outcome(result):
    """(verdict, reason) of a stability record: `unknown` when the wall budget ended before the fixed horizon."""
    if result.get('failure'):
        return 'fail', result['failure']
    if result.get('incomplete'):
        return 'unknown', result['incomplete']
    return 'pass', None


def finding(name, action, *measures):
    """One rest finding: the object, what it does, and each measured (quantity, value, limit, unit) past its limit."""
    rows = [dict(quantity=q, value=float(f'{value:.4g}'), limit=float(f'{limit:.4g}'), unit=unit)
            for q, value, limit, unit in measures if value >= limit]
    return dict(object=name, action=action, measures=rows)


def measured_text(row):
    return ', '.join(f"{m['quantity']} {m['value']:g} {m['unit']} (limit {m['limit']:g} {m['unit']})" for m in row['measures'])


def rest_answer(row):
    """What the seal says about the rest check, from a stability record or a coupled rest row: {verdict, reason,
    findings, horizon_s}. `pass` and `fail` cover the whole horizon; `incomplete`: the check did not get there;
    `invalid`: the physics diverged, which no seal accepts."""
    measure = row.get('measure') or {}
    if reason := row.get('invalid') or measure.get('invalid'):
        verdict = 'invalid'
    elif reason := row.get('failure') or row.get('reason'):
        verdict = 'fail'
    elif reason := row.get('incomplete'):
        verdict = 'incomplete'
    elif row.get('verdict') == 'n/a' or (row.get('coupled') and not row.get('initial_checkpoint')):
        verdict, reason = 'incomplete', 'the coupled rest check did not finish'
    else:
        verdict, reason = 'pass', None
    return dict(verdict=verdict, reason=reason, findings=row.get('findings') or measure.get('findings') or [],
                horizon_s=row.get('horizon', measure.get('horizon_s')))


def tail_step(steps, hz):
    return max(0, steps - max(1, round(.1*hz)))


def stop_all():
    """Session close: retires every check this process started. Each supervisor sees its generation change, ends its
    worker and scratch clone, and has exited when this returns; the next start of that tree checks it afresh."""
    with _active_lock:
        running = list(_active.items())
    for directory, (_, proc) in running:
        with FileLock(directory / 'watch.lock'):
            (directory / 'generation').write_text(uuid.uuid4().hex)
        proc.wait()


class StabilityWatch:
    version = 'stability-v8'

    def __init__(self, scene, git):
        self.scene, self.git = Path(scene).resolve(), git
        self.directory = Path(self._revision('--absolute-git-dir')) / 'checks' / self.version
        self.directory.mkdir(parents=True, exist_ok=True)
        self.current = self.directory / 'current'
        self.generation = self.directory / 'generation'
        self.delivered = self.directory / 'delivered'
        self.lock = FileLock(self.directory / 'watch.lock')

    @classmethod
    def for_repo(cls, repo):
        return cls(repo.scene_json, repo.git)

    def _revision(self, ref):
        return self.git('rev-parse', ref)

    def record(self, tree):
        return self.directory / (tree + '.json')

    def start(self):
        with self.lock, _active_lock:
            tree = self._revision('HEAD^{tree}')
            if not self.current.exists() or self.current.read_text() != tree:
                if self.current.exists():
                    previous_record = self.record(self.current.read_text())
                    if not previous_record.exists() or (self.delivered.exists() and
                            self.delivered.read_text() != json.loads(previous_record.read_text())['physical_identity']):
                        self.delivered.unlink(missing_ok=True)
                self.generation.write_text(uuid.uuid4().hex)
                temp = self.current.with_suffix('.tmp')
                temp.write_text(tree)
                os.replace(temp, self.current)
            previous = _active.get(self.directory)
            if previous and previous[0] == tree and previous[1].poll() is None:
                return previous

            if self.record(tree).exists():
                return tree, None
            with (self.directory / (tree + '.log')).open('ab') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'ars', 'stability-watch',
                                         str(self.scene), tree, self.generation.read_text()], stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=log, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
            _active[self.directory] = (tree, proc)
            threading.Thread(target=self._reap, args=(proc,), daemon=True).start()
        return tree, proc

    def _reap(self, proc):
        proc.wait()
        with _active_lock:
            if _active.get(self.directory, (None, None))[1] is proc:
                del _active[self.directory]

    def defer(self, tree):
        """Caller holds the journal lock. The worker's stderr is in the tree log."""
        record = self.record(tree)
        temp = record.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(tree=tree, physical_identity=tree, failure=None, coupled=True)))
        os.replace(temp, record)

    def changed(self):
        self.start()

    def wait(self):
        """The record of the current tree; one whose check ran out of wall time is checked again."""
        retry = None
        with self.lock:
            record = self.record(self._revision('HEAD^{tree}'))
            if record.exists() and json.loads(record.read_text()).get('incomplete'):
                record.unlink()
        while True:
            tree, proc = self.start()
            if proc and proc.wait() and self._revision('HEAD^{tree}') == tree:
                if retry == tree:
                    with self.lock:
                        if self._revision('HEAD^{tree}') == tree and not self.record(tree).exists():
                            self.defer(tree)
                retry = tree
            with self.lock:
                if self._revision('HEAD^{tree}') == tree and self.record(tree).exists():
                    return json.loads(self.record(tree).read_text())

    def event(self):
        with self.lock:
            tree = self._revision('HEAD^{tree}')
            path = self.record(tree)
            if not path.exists():
                return None
            result = json.loads(path.read_text())
            identity = result['physical_identity']
            message = outcome(result)[1]
            if message and (not self.delivered.exists() or self.delivered.read_text() != identity):
                self.delivered.write_text(identity)
                return message
            return None

"""Read-only access to the knowledge tree for human2sim's checkers and helpers, through the knowledge CLI only.

Every read is an `ars knowledge --json get` command on the index the CLI keeps; human2sim neither imports the
knowledge package nor reads its shard files. One child process runs a batch of commands, so a checker resolves all the
ids a record names in one call (`Tree.prefetch`). Ids are dotted paths: the level is the number of parts, and an
ancestor's id is a prefix.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

SRC = str(Path(__file__).resolve().parents[5])
_BATCH = r'''
import contextlib, io, json, runpy, sys, traceback
sys.path.insert(0, sys.argv[1])
results = []
for argv in json.loads(sys.stdin.read()):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        sys.argv = ['ars', *argv]
        try:
            runpy.run_module('ars', run_name='__main__')  # `python -m ars <argv>`; it always exits
        except SystemExit as exc:
            rc = exc.code if exc.code is None or isinstance(exc.code, int) else 2
        except Exception:
            rc = 1
            traceback.print_exc()
    results.append([rc or 0, out.getvalue(), err.getvalue()])
sys.stdout.reconfigure(encoding='utf-8')
sys.stdout.write(json.dumps(results, ensure_ascii=False))
'''


def level(node_id):
    return len(node_id.split('.'))


def is_id(value):
    return isinstance(value, str) and bool(value) and all(p.isdigit() for p in value.split('.'))


def knowledge(commands, root=None, index=None, timeout=120):
    """Run `ars knowledge --json [--root] [--index] <command...>` for each command in one child process.
    Returns [(returncode, parsed JSON or None, stderr)] in order."""
    if not commands:
        return []
    prefix = ['knowledge', '--json', *(['--root', str(root)] if root else []), *(['--index', str(index)] if index else [])]
    result = subprocess.run([sys.executable, '-I', '-B', '-c', _BATCH, SRC], input=json.dumps([prefix + c for c in commands]),
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout,
                            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    if result.returncode:
        raise RuntimeError('knowledge CLI failed: ' + (result.stderr or result.stdout).strip()[-500:])
    return [(rc, json.loads(out) if rc == 0 and out.strip() else None, err) for rc, out, err in json.loads(result.stdout)]


def _unknown(rc, err):
    if rc and 'unknown node' not in err:
        raise RuntimeError('knowledge CLI: ' + err.strip()[-500:])
    return bool(rc)


class Tree:
    """Nodes (`get`) by id, fetched through the CLI and cached for this object."""

    def __init__(self, root=None, index=None):
        self.root = root or os.environ.get('ARS_KNOWLEDGE_ROOT') or None
        self.index = index
        self._nodes = {}

    def prefetch(self, ids):
        """Fetch every uncached node in `ids`, batched."""
        ids = [i for i in dict.fromkeys(ids) if is_id(i) and i not in self._nodes]
        if not ids:
            return
        for i, (rc, doc, err) in zip(ids, knowledge([['get', i] for i in ids], root=self.root, index=self.index)):
            self._nodes[i] = None if _unknown(rc, err) else doc

    def node(self, node_id):
        """The stored node with `children` (count) and `path` (ancestor ids and titles), or None."""
        if not is_id(node_id):
            return None
        self.prefetch([node_id])
        return self._nodes[node_id]

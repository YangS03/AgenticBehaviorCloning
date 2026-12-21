"""Trace hook loaded by every Python process an agent starts (directory put first on PYTHONPATH).

Reports each file open (path, read or write, pid, command line, wall time) as one JSON line to
$RECON_TRACE_SPOOL/<pid>.jsonl. It only observes: no call is changed or blocked. Files inside the
interpreter's own installation are ignored. Any other sitecustomize on the path is still imported.
It acts only when Python imports it as `sitecustomize` (this directory on PYTHONPATH, set by trace/files.py),
never when the installed package module is imported by its dotted name.
"""
import os
import sys


def _install():
    spool = os.environ.get("RECON_TRACE_SPOOL")
    if not spool:
        return
    import json
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    ignored = tuple(os.path.normcase(os.path.abspath(p)) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, here, spool})
    log_path = os.path.join(spool, f"{os.getpid()}.jsonl")
    process = " ".join(sys.argv[:3])[:300] if sys.argv else sys.executable
    seen = set()
    state = {"busy": False, "stream": None}
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def hook(event, args):
        if event != "open" or state["busy"]:
            return
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, int) or path is None:
            return
        try:
            full = os.path.abspath(os.fsdecode(path))
        except (TypeError, ValueError):
            return
        if os.path.normcase(full).startswith(ignored):
            return
        if isinstance(mode, str):
            op = "write" if any(c in mode for c in "wax+") else "read"
        else:
            op = "write" if isinstance(flags, int) and flags & write_flags else "read"
        key = (op, full)
        if op == "read" and key in seen:
            return
        seen.add(key)
        state["busy"] = True
        try:
            if state["stream"] is None:
                state["stream"] = open(log_path, "a", encoding="utf-8")
            state["stream"].write(json.dumps({"op": op, "path": full, "pid": os.getpid(), "process": process,
                                              "time": time.time()}) + "\n")
            state["stream"].flush()
        except OSError:
            pass
        finally:
            state["busy"] = False

    add = getattr(sys, "addaudithook", None)  # some embedded or sandboxed interpreters remove it
    if add is not None:
        add(hook)


def _chain():
    """Import the next sitecustomize on sys.path, if any, so environments keep their own customization."""
    here = os.path.dirname(os.path.abspath(__file__))
    saved = sys.modules.pop("sitecustomize", None)
    path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    import importlib.machinery
    import importlib.util
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is not None and spec.loader is not None:
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            pass
    if saved is not None:
        sys.modules["sitecustomize"] = saved


if __name__ == "sitecustomize":
    _install()
    _chain()

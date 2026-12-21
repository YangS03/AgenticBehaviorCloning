"""The dependency environment of this interpreter: the host-file layout of a launch overlay (runtime.json) or dev
venv (ars-dev-venv.json) in sys.prefix, where ars-env.json sits."""
import json
from pathlib import Path
import sys


def dependency_environment():
    prefix, via = Path(sys.prefix), None
    env = prefix
    try:
        if (prefix / "runtime.json").is_file():
            env, via = Path(json.loads((prefix / "runtime.json").read_text(encoding="utf-8"))["dependency_python"]).parents[1], "launch overlay"
        elif (prefix / "ars-dev-venv.json").is_file():
            env, via = Path(json.loads((prefix / "ars-dev-venv.json").read_text(encoding="utf-8"))["env"]), "dev-venv"
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return env, via

"""Where ARS keeps persistent artifacts: environments, runs, launch snapshots and caches (stdlib only).

Resolution order (tools/scripts_win/ArtifactRoot.ps1 is the PowerShell twin and must stay identical):

1. an explicit path (launcher -ArtifactRoot, tool --artifact-root)          source "flag"
2. ARS_ARTIFACT_ROOT in this process's environment (never set it machine- or user-wide)
                                                                          source "env:ARS_ARTIFACT_ROOT"
3. tools/launch/artifact-root.local.json {"artifact_root": ...}, untracked, this machine only
                                                                          source "local-file"
4. "default" of the tracked tools/launch/artifact-root.json, when that directory exists
                                                                          source "repo-default"
5. its "legacy" root (if configured), when that exists, with a warning
                                                                          source "legacy-fallback"

Otherwise resolution fails with an actionable message. %NAME% in the JSON values expands from the environment.

ars.base.records.artifacts.artifact_home and tools/launch/ars_runtime.py load this file by path for the default data, cache and
kernel-cache roots (<root>/data, /cache, /kernel-cache); launched children, whose source snapshot has no tools/,
receive the resolved root as ARS_ARTIFACT_ROOT from the launchers.
"""
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CONFIG = HERE/'artifact-root.json'
LOCAL = HERE/'artifact-root.local.json'
ENV = 'ARS_ARTIFACT_ROOT'


def _expand(value, environ):
    if not value:
        return None
    return re.sub(r'%([^%]+)%', lambda m: environ.get(m.group(1), m.group(0)), str(value))


def resolve(explicit=None, *, environ=None, config=CONFIG, local=LOCAL, require_existing=True):
    """{'path', 'source', 'legacy', 'warning'} for the artifact root; LookupError when none resolves.

    require_existing=False returns the repository default even when it does not exist yet (provision_env.py
    build creates it) instead of falling back to the legacy root."""
    environ = os.environ if environ is None else environ
    data = json.loads(Path(config).read_text(encoding='utf-8'))
    default, legacy = _expand(data.get('default'), environ), _expand(data.get('legacy'), environ)

    def found(path, source, warning=None):
        return {'path': str(Path(path)), 'source': source, 'legacy': legacy, 'warning': warning}

    if explicit:
        return found(explicit, 'flag')
    if environ.get(ENV):
        return found(environ[ENV], 'env:' + ENV)
    if Path(local).is_file():
        value = _expand(json.loads(Path(local).read_text(encoding='utf-8')).get('artifact_root'), environ)
        if not value:
            raise LookupError(f'{local} has no "artifact_root"')
        return found(value, 'local-file')
    # A configured root that is not absolute on this OS (a Windows root on Linux) never resolves.
    if default and Path(default).is_absolute() and (not require_existing or Path(default).is_dir()):
        return found(default, 'repo-default')
    if legacy and Path(legacy).is_absolute() and Path(legacy).is_dir():
        return found(legacy, 'legacy-fallback', f'the default artifact root {default} does not exist; using the legacy '
                     f'root {legacy}. Build the main environment there (python tools/env/provision_env.py build) or '
                     f'choose a root explicitly')
    raise LookupError(f'no ARS artifact root: the default {default} and the legacy {legacy} do not exist. Set {ENV} '
                      f'(e.g. export {ENV}="$HOME/ars-artifacts"), pass -ArtifactRoot / --artifact-root, or write '
                      f'{{"artifact_root": "/path/to/artifacts"}} to {LOCAL} before running '
                      f'"python tools/env/provision_env.py build"')

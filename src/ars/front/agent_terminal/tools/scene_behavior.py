"""The behaviour sidecar of ars_scene_set_rules: check it, install a sidecar staged in .agent/ with its script into
behaviors/, and name the committed files (receipt, object removal). The layout agents follow is the SCENE_RULES line
"Behaviour scripts" (agent_workflows_verified/refs/scene.md#collision-joints-and-deformables)."""
import hashlib
import json
from pathlib import Path

from ..session.common import ToolError

BEHAVIOR_DIR = 'behaviors'


class Install:
    """The behaviour part of one ars_scene_set_rules call; `given` is {} (behaviour unchanged) or {'behavior': value}.
    A sidecar in .agent/ is checked and installed with its script into behaviors/ (same relative layout, so the sidecar
    bytes stay as staged); a repository path is checked and stored as named; None removes the behaviour.
    fields: what scene.json gets; resolved: what the candidate check uses; files: {repo-relative path: bytes}."""

    def __init__(self, repo, inside_agent, given):
        from ars.base.project.scene_repo import AGENT_DIR
        self.root, self.fields, self.files, self.resolved = repo.root, dict(given), {}, None
        value = given.get('behavior')
        parts = Path(value.replace('\\', '/')).parts if isinstance(value, str) else ()
        sidecar = inside_agent(repo, '/'.join(parts[1:])) if parts[:1] == (AGENT_DIR,) else None
        if parts:
            self.resolved = resolve(value, repo.scene_json)
        if sidecar is None:
            return
        self.fields['behavior'] = f'{BEHAVIOR_DIR}/{sidecar.name}'
        self.files[self.fields['behavior']] = sidecar.read_bytes()
        script = self.resolved.get('script')
        if isinstance(script, dict) and script.get('path'):
            path = Path(script['path'])
            if not path.is_relative_to(sidecar.parent):
                named = json.loads(self.files[self.fields['behavior']])['script']['path']
                raise ToolError(f'behavior: script {named!r} must lie in the sidecar\'s folder '
                                f'({Path(*parts[:-1]).as_posix()}) or below it: it is installed beside the sidecar '
                                f'into {BEHAVIOR_DIR}/', 'structure')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != script['sha256']:
                raise ToolError('behavior: the script changed while it was being checked; call again', 'structure')
            self.files[f'{BEHAVIOR_DIR}/{path.relative_to(sidecar.parent).as_posix()}'] = raw

    def apply(self, repo):
        """Before scene.json is written: delete the committed behaviour's files in behaviors/ that this write no longer
        uses, then copy the new files."""
        if not self.fields:
            return
        old, stored = repo.scene().get('behavior'), self.fields['behavior']
        keep = set(self.files) or {stored, *script_files(repo.root, stored)}
        for relative in (old, *script_files(repo.root, old)) if isinstance(old, str) else ():
            if relative.startswith(BEHAVIOR_DIR + '/') and relative not in keep:
                (repo.root / relative).unlink(missing_ok=True)
        for relative, data in self.files.items():
            path = repo.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def receipt(self):
        """{'behavior': committed sidecar, script and the script's SHA256 (what a trial pins)} or {} (unchanged)."""
        if not self.fields:
            return {}
        stored = self.fields['behavior']
        script = script_files(self.root, stored)
        return {'behavior': None if stored is None else dict(
            sidecar=stored, script=script[0] if script else None,
            script_sha256=hashlib.sha256((self.root / script[0]).read_bytes()).hexdigest() if script else None)}


def resolve(value, scene_json):
    """The behaviour a candidate check uses (script pinned by SHA256); errors say what to change."""
    from ars.base.project.loading import resolve_behavior
    try:
        return resolve_behavior(value, scene_json)
    except (ValueError, OSError) as exc:  # the agent's sidecar (missing: OSError names it): say what to change
        raise ToolError(f'behavior: {exc}', 'structure') from None


def script_files(root, stored):
    """Repo-relative script path the committed sidecar `stored` names, as a tuple (empty: none or unreadable)."""
    from ars.base.contracts.scene.repo import behavior_script
    if not isinstance(stored, str):
        return ()
    root = Path(root).resolve()
    script = behavior_script(root, {'behavior': stored})
    return (script[2].relative_to(root).as_posix(),) if script and script[2].is_relative_to(root) else ()


def check_removal(root, stored, owned, name):
    """`owned`, the files removing object `name` deletes; refused when the scene behaviour's sidecar or script is one."""
    used = [p for p in (stored, *script_files(root, stored)) if isinstance(p, str)]
    inside = [p for p in used if any(p == o or p.startswith(o.rstrip('/') + '/') for o in owned)]
    if inside:
        raise ToolError(f'the scene behaviour uses {inside} among the files of {name}, which this removal deletes. '
                        f'First install the sidecar and its script with ars_scene_set_rules as the rule "Behaviour scripts" '
                        f'says (they move to {BEHAVIOR_DIR}/), or set behavior null', 'structure')
    return owned

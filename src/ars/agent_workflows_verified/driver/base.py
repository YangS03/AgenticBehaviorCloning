"""The session's view of the checks: the route profile a profile runs on, the checker a rubric record names, and
the verdict files of a check run. Checker modules load lazily (MuJoCo, trimesh and NumPy only when a checker runs).
"""
from ars.agent_workflows_verified import profiles as _profiles

# The module to run with `"$ARS_PYTHON" -m` for checks (`<C>`: the shared checks plus the HUM rows).
CHECKS_CLI = 'ars.agent_workflows_verified.driver.checks'


def base_profile(profile_id):
    """The recon profile a human2sim profile runs on (ars.recon-profile.v1)."""
    return _profiles.load(profile_id)


def checker(name):
    """The callable a rubric record's `checker` names: `checks.<module>:run`, `scorecard:build` or `h2s.<module>:run`."""
    module, _, function = name.partition(':')
    if module.startswith('checks.'):
        from ars.agent_workflows_verified.checks.run import checker_module
        target = checker_module(module.removeprefix('checks.'))
    elif module == 'scorecard':
        from ars.agent_workflows_verified.scene_tools import scorecard as target
    elif module == 'h2s.worksites':  # human2sim's own checkers; the shared checks have no such items
        from ..flows.human2sim.checks import worksites as target
    elif module == 'h2s.bt':
        from ..flows.human2sim.checks import bt as target
    elif module == 'h2s.params':
        from ..flows.human2sim.checks import params as target
    elif module == 'h2s.card':
        from ..flows.human2sim.checks import card as target
    elif module == 'h2s.robot_draw':
        from ..flows.human2sim.checks import robot_draw as target
    else:
        raise ValueError(f'unknown checker module {module!r}')
    return getattr(target, function)


def checker_error(exc):
    """The shared unknown-verdict reason for a checker crash (checks.common.checker_error)."""
    from ars.agent_workflows_verified.checks.common import checker_error as reason
    return reason(exc)


def framework_error(row):
    """Whether a verdict row is a framework error, never a blocker (checks.common.framework_error)."""
    from ars.agent_workflows_verified.checks.common import framework_error as check
    return check(row)


def checker_modules():
    """Shared checker module names (checks.MODULES) that rubric records may name as `checks.<module>`."""
    from ars.agent_workflows_verified.checks import MODULES
    return frozenset(MODULES)


def verdict_files(scene, commit, modules, phase='all'):
    """{module: verdict rows} of the last `phase` check run of `commit`, for the modules that wrote a verdicts file.

    A pre-trial run writes `<module>.pre-trial.json` beside the full run's `<module>.json` (checks/common.py write_module).
    """
    import json
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace
    directory = Workspace(scene).run_dir(commit) / 'verdicts'
    suffix = '.pre-trial' if phase == 'pre-trial' else ''
    paths = {name: directory / f'{name}{suffix}.json' for name in modules}
    return {name: json.loads(path.read_text(encoding='utf-8'))['verdicts'] for name, path in paths.items() if path.is_file()}


def read_verdicts(scene, commit, modules, phase='all'):
    """Verdict rows the last `phase` check run of `commit` wrote for these checker modules (none when a module did not run)."""
    return [v for rows in verdict_files(scene, commit, modules, phase).values() for v in rows]


def run_checks(argv, scene=None, rubric=None):
    """The shared `checks.run` CLI on `argv` (it prints its summary and scorecard and exits 2 on a workspace error), judged
    with `rubric` (Session.for_checks: human2sim's thresholds, items and applicability), then (scene root, commit)."""
    from ars.agent_workflows_verified.checks import run as checks_run
    from ars.agent_workflows_verified.checks.common import head
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace
    checks_run.main(argv, rubric=rubric)
    root = Workspace.find(scene).root
    return root, head(root)

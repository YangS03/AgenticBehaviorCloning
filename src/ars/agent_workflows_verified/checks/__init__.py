"""Fixed rubric checkers. Agents never write verdicts for rubric items."""
from functools import lru_cache

# The shared checker modules (checks/<module>.py `run`), in run order.
MODULES = ("static", "mj", "scan", "ars", "overlay", "video", "task", "final")
# Items whose evidence is the trial or replay itself (or a rollout the seal runs: RBS); everything else is in the
# profile's pre_trial. GEN-07 (per-trial log entries) and VIS-09 (the seal stage's final video of the successful trial):
# checks/final.py; its VIS-10 (look comparison) is in pre_trial.
TRIAL_EVIDENCE = frozenset({"PHY-09", "RUL-01", "TSK-01", "TSK-03", "TRC-01", "TRC-02", "TRC-03", "ROB-05", "TSK-06",
                            "GEN-07", "VIS-09", "EFF-01", "EFF-02", "EFF-03", "EFF-04", "EFF-05", "EFF-06a", "EFF-06b",
                            "EFF-07", "EFF-08", "EFF-09", "EFF-11", "RBS-01", "RBS-02", "RBS-03", "RBS-04", "RBS-05a",
                            "RBS-05b"})


@lru_cache(maxsize=1)
def module_items():
    """{module: items it writes}, read from the rubric records' `checker` (`checks.<module>:run`): the records are the
    single source of which module judges which item (rubric v2). A module no record names writes nothing (overlay)."""
    from ars.agent_workflows_verified.rubric.loader import Rubric
    out = {name: set() for name in MODULES}
    for item in Rubric().items:
        for name in [item["checker"]] if isinstance(item["checker"], str) else item["checker"]:
            if name.startswith("checks.") and name.endswith(":run"):
                out.setdefault(name.removeprefix("checks.").removesuffix(":run"), set()).add(item["id"])
    return {name: frozenset(ids) for name, ids in out.items()}


def __getattr__(name):
    if name == "MODULE_ITEMS":  # derived on first use: importing the package loads no rubric
        return module_items()
    raise AttributeError(name)


def pre_trial(profile):
    """Items the agent runs with --phase pre-trial before handoff: the profile's `pre_trial` (none without a trial)."""
    from ars.agent_workflows_verified import profiles
    return frozenset(profiles.load(profile)["pre_trial"] or ())

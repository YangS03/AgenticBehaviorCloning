"""The run profile switch shared by the pipeline (agent_workflows_verified.driver.run_profile) and the editor worker (app.runtime.session.worker).

A pipeline run writes `profile.json` (ars.run-profile.v1) and `profile.md` into its run directory when it ends. The
worker adds its counters (steps, command times, Warp compiles, peak memory) to its manifest.json. ARS_RUN_PROFILE=0
turns both off (the A/B baseline); unset or 1 is on. The profile is for developers, never shown to agents."""
import os

ENV = 'ARS_RUN_PROFILE'
SCHEMA = 'ars.run-profile.v1'


def enabled(environ=None):
    """True unless ARS_RUN_PROFILE=0; any value other than '', 0 or 1 is an error."""
    value = (os.environ if environ is None else environ).get(ENV, '')
    if value not in ('', '0', '1'):
        raise ValueError(f'{ENV} must be 1 (on) or 0 (off), got {value!r}')
    return value != '0'

"""Agent terminal switches (see SETUP.md); read once when the editor app is created."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Optional

from ars.base.contracts.agent.codex_backend import ACCOUNT, FALLBACK_S, check as check_backend

from ..backend.tags import CLASSES, TIER_IDS

SWITCH = 'ARS_AGENT_TERMINAL'
# ARS tools for the agent (MCP endpoint /agent/mcp); only read when the panel is on, where it defaults on.
TOOLS_SWITCH = 'ARS_AGENT_MCP'
# The ARS worker interpreter in the agent's environment (ARS_PYTHON) plus one rule line: default on with the panel for
# the current single-tier sessions; the tier enforcement must turn it off for tier 3.
ARS_CLI_SWITCH = 'ARS_AGENT_ARS_CLI'
SANDBOXES = ('read-only', 'workspace-write', 'danger-full-access')
APPROVALS = ('untrusted', 'on-request', 'never')
# Reasoning effort for every turn of a session (Codex `turn/start.effort`); unset inherits the user's Codex config.
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max', 'ultra')
# Reasoning summary mode (Codex `turn/start.summary`); 'none' turns summaries off.
SUMMARIES = ('auto', 'concise', 'detailed', 'none')
# Default Codex model of a session started without one (`thread/start.model` and `turn/start.model`); unset inherits the
# user's Codex config. The panel picks a model per session from the installed Codex's `model/list`.
MODEL_SWITCH = 'ARS_AGENT_TERMINAL_MODEL'
MODEL_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}')
# Default tier of a session started without one (docs/specs/agent-tiers.md); unset is tier 1, the full tool set.
TIER_SWITCH = 'ARS_AGENT_TERMINAL_TIER'
# Default policy file (ars.agent-policy.v1) of a tier 3 session started without one; read when such a session starts.
POLICY_SWITCH = 'ARS_AGENT_TERMINAL_POLICY'
# Capability classes (tags.CLASSES) no session of this editor gets, comma-separated (human2sim: Session.editor_env).
WITHOUT_SWITCH = 'ARS_AGENT_TERMINAL_WITHOUT'
# Absolute paths (os.pathsep-separated) the agent's sandbox may not read (human2sim: Session.editor_env).
DENY_READ_SWITCH = 'ARS_AGENT_TERMINAL_DENY_READ'
# Absolute paths (os.pathsep-separated) a workspace-write sandbox may write besides its cwd (pipeline: the run's cache root).
WRITABLE_SWITCH = 'ARS_AGENT_TERMINAL_WRITABLE_ROOTS'
# Codex backend of every session (base/contracts/agent/codex_backend.py): unset is the user's Codex account, 'api' the host's api;
# api failures lasting the fallback window (seconds, default 300) switch the session to the account.
CODEX_BACKEND_SWITCH = 'ARS_AGENT_TERMINAL_CODEX_BACKEND'
CODEX_FALLBACK_SWITCH = 'ARS_AGENT_TERMINAL_CODEX_API_FALLBACK_S'


@dataclass(frozen=True)
class AgentTerminalConfig:
    cwd: Path
    sandbox: str
    approval: str
    tools: bool = False
    effort: Optional[str] = None
    summary: str = 'auto'
    tier: int = 1
    policy: Optional[str] = None
    ars_cli: bool = True
    model: Optional[str] = None
    without: frozenset = frozenset()
    deny_read: tuple = ()
    writable_roots: tuple = ()
    codex_backend: str = ACCOUNT
    codex_api_fallback_s: float = FALLBACK_S


def switch_enabled(environ):
    """Default off. Only '1' turns the panel on; unset, empty or '0' is off, anything else is a startup error."""
    value = (environ.get(SWITCH) or '').strip()
    if value in {'', '0'}:
        return False
    if value == '1':
        return True
    raise ValueError(f'{SWITCH} must be 0 or 1, got {value!r}')


def tools_enabled(environ):
    """Default on (with the panel). Unset, empty or '1' is on, '0' is off, anything else is a startup error."""
    value = (environ.get(TOOLS_SWITCH) or '').strip()
    if value in {'', '1'}:
        return True
    if value == '0':
        return False
    raise ValueError(f'{TOOLS_SWITCH} must be 0 or 1, got {value!r}')


def ars_cli_enabled(environ):
    """Default on. Unset, empty or '1' is on, '0' is off, anything else is a startup error."""
    value = (environ.get(ARS_CLI_SWITCH) or '').strip()
    if value in {'', '1'}:
        return True
    if value == '0':
        return False
    raise ValueError(f'{ARS_CLI_SWITCH} must be 0 or 1, got {value!r}')


def check_model(value, source='model'):
    """None (inherit the Codex config) or a model id: 1-128 characters of letters, digits and . _ : / -."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'{source} must be a model id string')
    value = value.strip()
    if not value:
        return None
    if MODEL_ID.fullmatch(value) is None:
        raise ValueError(f'{source} must be a Codex model id (letters, digits and . _ : / -, at most 128 characters)')
    return value


def read_config(environ):
    """None when the switch is off; otherwise the validated session policy shared by every backend."""
    if not switch_enabled(environ):
        return None
    cwd = Path(environ.get('ARS_AGENT_TERMINAL_CWD') or os.getcwd())
    if not cwd.is_absolute() or not cwd.is_dir():
        raise ValueError('ARS_AGENT_TERMINAL_CWD must be an existing absolute directory')
    sandbox = environ.get('ARS_AGENT_TERMINAL_SANDBOX') or 'workspace-write'
    if sandbox not in SANDBOXES:
        raise ValueError('ARS_AGENT_TERMINAL_SANDBOX must be one of ' + ', '.join(SANDBOXES))
    approval = environ.get('ARS_AGENT_TERMINAL_APPROVAL') or 'untrusted'
    if approval not in APPROVALS:
        raise ValueError('ARS_AGENT_TERMINAL_APPROVAL must be one of ' + ', '.join(APPROVALS))
    effort = (environ.get('ARS_AGENT_TERMINAL_EFFORT') or '').strip() or None
    if effort is not None and effort not in EFFORTS:
        raise ValueError('ARS_AGENT_TERMINAL_EFFORT must be unset (inherit the Codex config) or one of ' + ', '.join(EFFORTS))
    summary = (environ.get('ARS_AGENT_TERMINAL_REASONING_SUMMARY') or '').strip() or 'auto'
    if summary not in SUMMARIES:
        raise ValueError('ARS_AGENT_TERMINAL_REASONING_SUMMARY must be one of ' + ', '.join(SUMMARIES))
    model = check_model(environ.get(MODEL_SWITCH), MODEL_SWITCH)
    tier = (environ.get(TIER_SWITCH) or '').strip() or '1'
    tier = str(TIER_IDS.get(tier, tier))
    if tier not in {'1', '2', '3'}:
        raise ValueError(f'{TIER_SWITCH} must be unset, build, privileged or policy (wire ids: 1, 2, 3)')
    without = frozenset(c.strip() for c in (environ.get(WITHOUT_SWITCH) or '').split(',') if c.strip())
    if without - CLASSES.keys():
        raise ValueError(f'{WITHOUT_SWITCH} names unknown capability classes {sorted(without - CLASSES.keys())}')
    deny_read = tuple(Path(p) for p in (environ.get(DENY_READ_SWITCH) or '').split(os.pathsep) if p.strip())
    if not all(p.is_absolute() for p in deny_read) or deny_read and sandbox == 'danger-full-access':
        raise ValueError(f'{DENY_READ_SWITCH} takes absolute paths and needs a read-only or workspace-write sandbox')
    writable = tuple(Path(p) for p in (environ.get(WRITABLE_SWITCH) or '').split(os.pathsep) if p.strip())
    if not all(p.is_absolute() for p in writable) or writable and sandbox != 'workspace-write':
        raise ValueError(f'{WRITABLE_SWITCH} takes absolute paths and needs the workspace-write sandbox')
    backend = check_backend(environ.get(CODEX_BACKEND_SWITCH))
    try:
        fallback_s = float((environ.get(CODEX_FALLBACK_SWITCH) or '').strip() or FALLBACK_S)
    except ValueError:
        fallback_s = -1
    if not fallback_s >= 0:
        raise ValueError(f'{CODEX_FALLBACK_SWITCH} must be unset or a number of seconds')
    return AgentTerminalConfig(cwd=cwd.resolve(), sandbox=sandbox, approval=approval, tools=tools_enabled(environ),
                               effort=effort, summary=summary, ars_cli=ars_cli_enabled(environ), tier=int(tier),
                               policy=(environ.get(POLICY_SWITCH) or '').strip() or None, model=model,
                               without=without, deny_read=deny_read, writable_roots=writable, codex_backend=backend,
                               codex_api_fallback_s=fallback_s)

"""ars_run_command: a shell command of the evaluated agent on its private workspace, in the bubblewrap sandbox of
app/runtime/control/controller_sandbox.py (Shell). Physics does not
advance during it (an evaluation may simulate its time afterwards, front/cli/eval_thinking.py), and nothing but files survives the call."""
import sys

from ars.app.runtime.control import controller_sandbox as sandbox
from ars.app.runtime.control.controller import CHILD
from .common import ArgumentError, obj
from .workspace import Workspace

TIMEOUT_S = 30


def tool(clock_runs=False):
    names = ', '.join(name for name in sandbox.packages() if name in sandbox.PACKAGES)
    return dict(
        name='ars_run_command',
        description=(f'Compute and handle files: runs a bash command in /workspace, your private folder, with Python '
                     f'{sys.version_info.major}.{sys.version_info.minor} ({names}) and the usual text and file utilities. Files in '
                     '/workspace stay between calls, and the other tools read and save files there. No network, no access to the '
                     'robot or the simulator; ' + ('simulated time passes while it runs, and nothing' if clock_runs else
                                                    'no simulated time passes and nothing') + ' keeps running after the call. Limits: '
                     f'{sandbox.CPUS} CPU cores, {sandbox.MEMORY_BYTES >> 30} GiB of memory including files, '
                     f'{sandbox.FILE_BYTES >> 20} MiB and {sandbox.FILES} files in /workspace, {sandbox.OUTPUT_CHARS} characters '
                     'of output (the middle is left out).'),
        inputSchema=obj({'command': {'type': 'string', 'minLength': 1, 'maxLength': 60000,
                                     'description': 'e.g. "python fit.py", or a heredoc that writes a file'},
                         'timeout_s': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': sandbox.WALL_S,
                                       'default': TIMEOUT_S, 'description': 'wall time, s'}}, ('command',)),
        annotations=dict(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))


async def start():
    """The session's shell, or None on a host that cannot isolate and limit it (reported to the operator)."""
    if sys.platform != 'linux':
        return None
    shell = sandbox.Shell(CHILD)
    try:
        report, *_ = await shell.run('python -c "import numpy, scipy.optimize, PIL.Image"', 60, {})
        if report['exit_code'] == 0:
            return shell
        reason = report['output'][-500:]
    except (ValueError, OSError) as exc:
        reason = str(exc)
    print(f'ars_run_command is not offered: {reason}', file=sys.stderr, flush=True)
    return None


async def run(shell, root, command, timeout_s=TIMEOUT_S):
    if '\0' in command:
        raise ArgumentError('`command` must not contain a NUL character')
    workspace = Workspace(root)
    files, folders, ignored = workspace.contents(sandbox.FILES, sandbox.FILE_BYTES)
    try:
        report, changed, removed, kept = await shell.run(command, timeout_s, files, folders)
    except ValueError as exc:   # the sandbox's own words: which limit stopped the command
        raise ArgumentError(str(exc)) from None
    workspace.update(changed, [path for path in removed if path in files], kept, set(folders) - set(kept))
    out = dict(exit_code=report['exit_code'], wall_s=report['wall_s'], output=report['output'],
               changed=sorted(changed)[:50], removed=removed[:50])
    if len(changed) > 50:
        out['changed_count'] = len(changed)
    if report['timed_out']:
        out['timed_out'] = f'stopped after {timeout_s:g} s; files written until then are kept'
    skipped = sorted({*report['skipped'], *ignored})
    if skipped:
        out['not_kept'] = dict(files=skipped[:50], why='only regular files are kept')
    return out

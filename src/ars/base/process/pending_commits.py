"""Background work of the agent terminal that still writes to a scene repository or reads one commit of it: an added
object's fitted collision (kind 'commit', tools/collision_jobs.py), checks and proof renders that run on after their
call answered (kinds 'checks' and 'render', tools/calls.py). Whoever judges or runs the committed scene (driver trials,
replays, the seal gate) waits for the kinds it needs first, so no check, trial or seal runs on a stand-in, no commit
lands during a trial, and no check run or video it reads is still being written."""
import asyncio
from pathlib import Path

KINDS = ('commit', 'checks', 'render')
PENDING = {}  # resolved scene repository root -> {task: kind}


def _key(root):
    return str(Path(root).resolve())


def track(root, task, kind='commit'):
    """Register `task` (an asyncio task of `kind` on the repository at `root`) until it ends."""
    if kind not in KINDS:
        raise ValueError(f'kind {kind!r} is not one of {KINDS}')
    tasks = PENDING.setdefault(_key(root), {})
    tasks[task] = kind
    task.add_done_callback(lambda done: tasks.pop(done, None))


def pending(root, kinds=None):
    """The running tracked tasks of `root` on this event loop (`kinds`: only those; None: all)."""
    loop = asyncio.get_running_loop()
    return [t for t, kind in list(PENDING.get(_key(root), {}).items())
            if not t.done() and t.get_loop() is loop and (kinds is None or kind in kinds)]


async def settled(root, kinds=None):
    """Wait until no tracked task of `root` (of `kinds`) runs (a task may start another, which is waited for as well)."""
    while tasks := pending(root, kinds):
        await asyncio.gather(*(asyncio.shield(t) for t in tasks), return_exceptions=True)

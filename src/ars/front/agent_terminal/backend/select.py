"""Backend contract shared by every agent CLI; routes and the panel only see ars.agent-event.v1."""
import asyncio
import contextlib
from ars.base.process.watched import kill_tree


class AgentBackend:
    """One agent session in one CLI process.

    A subclass sets `name`/`label`, implements `locate` and the five coroutines, and emits only the
    unified events through `emit(kind, **fields)`. Adding a CLI means one subclass plus one entry in
    `service.BACKENDS`; nothing in the editor page changes."""
    name = ''
    label = ''
    # Whether `send` accepts an image (the editor's current view as a data URL) next to the text.
    images = False

    @classmethod
    def locate(cls, environ):
        """(argv prefix, None) when the CLI is usable, else (None, reason)."""
        raise NotImplementedError

    def __init__(self, config, argv, emit, ars=None):
        self.config = config
        self.argv = list(argv)
        self.emit = emit
        # ARS tools for this session, or None: {url, token_env, token, instructions, preapprove} (see service.start).
        # The backend wires the MCP endpoint into its CLI; the token only travels in the CLI's environment.
        self.ars = ars

    async def start(self):
        raise NotImplementedError

    async def send(self, text, image=None):
        """Start one turn; `image` is a validated data:image/(png|jpeg) URL or None."""
        raise NotImplementedError

    async def steer(self, text, images=None, *, client_id):
        """Append input to the active turn; return state accepted, queued or unknown, and turn/reason."""
        raise NotImplementedError

    async def interrupt(self):
        raise NotImplementedError

    async def respond(self, approval, decision):
        raise NotImplementedError

    async def close(self):
        raise NotImplementedError

    async def new_thread(self, instructions):
        """Between turns: continue this session on a fresh CLI thread with `instructions` (its tool list read anew); a
        tier 3 policy that changes the session's tools needs it (service.AgentTerminalService.send)."""
        raise NotImplementedError

    # Model choice (interactive choice: the panel's WS requests, never an agent tool). A CLI without it leaves these out.
    @classmethod
    async def list_models(cls, config, argv):
        """{'models': [{id, label, description, default, default_effort, efforts}], 'config_model'} as the installed CLI
        reports them, read without a session."""
        raise NotImplementedError

    async def models(self):
        """The same, read on this session's CLI process."""
        raise NotImplementedError

    async def set_model(self, model):
        """Use model id `model` from this session's next turn on."""
        raise NotImplementedError


async def stop_process(proc, grace=5.):
    """Close stdin, wait `grace` seconds for a clean exit, then kill the whole tree."""
    if proc is None or proc.returncode is not None:
        return
    with contextlib.suppress(Exception):
        proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), grace)
    except asyncio.TimeoutError:
        await asyncio.to_thread(kill_tree, proc.pid)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), grace)

"""Names shared by the ARS tool modules (tools, scene_tools): argument schemas, the tool error and refusal texts, the
call context."""
import contextvars
import math

LEASE_TEXT = 'Take control in the editor first'
VEC3 = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
QUAT = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4, 'description': 'xyzw'}


# Raw arguments of the tool call being executed: the approval is keyed by them (see service.preapprove).
CALL_ARGUMENTS = contextvars.ContextVar('ars_call_arguments', default=None)
# The calling session's tags.Access during a call (the agent service reads it to ask that session's user).
CALL_ACCESS = contextvars.ContextVar('ars_call_access', default=None)
# The run record of the tool call being executed (tools/calls.py), or None outside one. A tool may set its 'progress'
# entry to a function returning the fields its RUNNING answers add (tagged in the tool's result fields).
CALL_RUN = contextvars.ContextVar('ars_call_run', default=None)


EVAL_CALL_RECORD = contextvars.ContextVar('eval_call_record', default=None)
# A timed eval call (eval_actions): the tool reads `within_s` and leaves what the result needs (dict), or None elsewhere.
EVAL_CALL = contextvars.ContextVar('eval_call', default=None)


class ToolError(ValueError):
    """A refusal the agent should read (bad argument, no control lease, scene not ready). `tag` is the detail level of
    the text (tags.TAGS): 'structure' when it lists scene names, else 'meta'."""
    def __init__(self, text, tag='meta'):
        super().__init__(text)
        self.tag = tag


class ArgumentError(ToolError):
    """A wrong argument, in words that name only the argument, its limits and the agent's own robot: an evaluated agent
    reads it too, where every other tool error is reported without detail."""


def unexpected_error(name, exc, access):
    """The tool-error text for an exception a tool raised that is not a ToolError or an argument/OS error (a ReloadError,
    a bug): the agent reads it and the run goes on. The traceback goes to stderr (the editor log) and the call record."""
    import sys
    import traceback
    from .session_log import CALL_RECORD
    code = getattr(exc, 'code', None)
    text = f"{name}: {type(exc).__name__}{f' {code}' if isinstance(code, str) else ''}: {exc}"
    row = EVAL_CALL_RECORD.get()
    if row is not None:
        row['diagnostic'] = text
    if not access.evaluation:
        print(f'ARS tool {name} raised:\n' + ''.join(traceback.format_exception(exc)), file=sys.stderr, flush=True)
    record = CALL_RECORD.get()
    if record is not None:
        record['result'] = text
    if access.evaluation:
        return str(exc) if isinstance(exc, ArgumentError) else "Tool failed (tool_error)"
    return text


# Why an approved-write call did not run, by the answer `ask` gave (False counts as declined). Only `declined` is the
# user's refusal of the action; the others must not read as one (see tools.RULES).
REFUSED = {
    'declined': 'the user declined this ARS action in the editor',
    'interrupted': 'not run: the user interrupted the turn in the editor while this ARS action waited for approval; '
                   'this is not a refusal of the action, wait for the user\'s next message',
    'withdrawn': 'not run: the turn or session ended before the user answered this ARS action; this is not a refusal',
    'timeout': 'not run: nobody answered this ARS action in the editor in time; this is not a refusal',
}


def obj(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {}, 'required': list(required), 'additionalProperties': False}


from ars.base.contracts.world_frame import normalized


def rounded(values, digits=5):
    return [round(float(v), digits) for v in values]
